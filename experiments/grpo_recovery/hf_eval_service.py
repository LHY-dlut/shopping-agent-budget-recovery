"""Local serialized HF/PEFT evaluation endpoint; base+adapter tensors are verified at load."""
import argparse
import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
from uuid import uuid4

from model_receipts import read, sha, verify_files, validate_loaded_identity, fingerprint


def generation_eos_ids(tokenizer, model):
    """Honor the chat tokenizer EOS as well as the model's native end-of-text.

    The measured SFT artifact uses native EOS248044 but its chat tokenizer emits
    im_end248046. Ignoring the latter generates a fictitious next user/tool turn.
    """
    native = model.generation_config.eos_token_id
    values = list(native) if isinstance(native, (list, tuple)) else ([] if native is None else [native])
    values.append(tokenizer.eos_token_id)
    if not values or any(type(value) is not int or value < 0 for value in values):
        raise ValueError('invalid or missing EOS token identity')
    return sorted(set(values))


def template_messages(messages):
    """Use the existing SFT normalizer; preserve public OpenAI wire history."""
    from shopping_grpo.training.sft.dataset import normalize_messages_for_chat_template
    normalized = normalize_messages_for_chat_template(messages)
    if normalized is None:
        raise ValueError('tool arguments in history are not a valid JSON object')
    return normalized


def assert_adapter_loaded(model, path):
    """This is also used by the real smoke reload, with no missing-key allowance."""
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    saved = load_file(str(Path(path) / "adapter_model.safetensors"), device="cpu")
    loaded = get_peft_model_state_dict(model)
    if not saved or set(saved) != set(loaded):
        raise ValueError("actually loaded adapter keys differ from the receipt artifact")
    for key, expected in saved.items():
        if not torch.equal(loaded[key].detach().cpu().to(expected.dtype), expected):
            raise ValueError("actually loaded adapter differs: " + key)
    return len(saved)


class HfPeftBackend:
    def __init__(self, receipt):
        self.receipt = verify_files(receipt)
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer
        from peft import PeftModel
        from importlib.metadata import version
        if not torch.cuda.is_available():
            raise ValueError("real HF evaluation requires the authorized GPU instance")
        if version("verl") != "0.8.0":
            raise ValueError("evaluation parser must use verl==0.8.0")
        self.torch = torch
        torch.manual_seed(42)
        self.tokenizer = AutoTokenizer.from_pretrained(receipt["base"]["path"], local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForImageTextToText.from_pretrained(receipt["base"]["path"], dtype=torch.bfloat16,
                          device_map={"": "cuda:0"}, attn_implementation="sdpa", local_files_only=True, trust_remote_code=False)
        verified = 0
        if receipt.get("adapter"):
            self.model = PeftModel.from_pretrained(self.model, receipt["adapter"]["path"], is_trainable=False, local_files_only=True)
            verified = assert_adapter_loaded(self.model, receipt["adapter"]["path"])
        self.model.eval()
        self.eos_ids = generation_eos_ids(self.tokenizer, self.model)
        from verl.experimental.agent_loop.tool_parser import ToolParser
        self.parser = ToolParser.get_tool_parser("qwen3_coder", self.tokenizer)
        self.identity = {"id": receipt["alias"], "root": receipt["base"]["path"], "backend": "hf-peft",
                         "receipt_sha256": fingerprint(receipt), "max_model_len": 12288,
                         "base_weight_sha256": receipt["base"]["weight_sha256"],
                         "adapter_weight_sha256": receipt["adapter"]["weight_sha256"] if receipt.get("adapter") else None,
                         "service_source_sha256": sha(Path(__file__)),
                         "adapter_applied": bool(receipt.get("adapter")), "verified_adapter_tensors": verified}
        self.identity['generation_eos_token_ids'] = self.eos_ids
        validate_loaded_identity(receipt, self.identity)

    def complete(self, payload):
        if payload.get("model") != self.receipt["alias"]:
            raise ValueError("completion requests must select the loaded receipt alias")
        expected = {"temperature": 0.0, "top_p": 1.0, "seed": 42, "max_tokens": 256,
                    "parallel_tool_calls": False, "stream": False, "tool_choice": "auto",
                    "chat_template_kwargs": {"enable_thinking": False}}
        if any(payload.get(key) != value for key, value in expected.items()):
            raise ValueError("decode settings differ from frozen deterministic evaluation")
        messages, tools = payload.get("messages"), payload.get("tools")
        if not isinstance(messages, list) or not isinstance(tools, list):
            raise ValueError("messages and tools are required")
        text = self.tokenizer.apply_chat_template(template_messages(messages), tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = self.tokenizer(text, return_tensors="pt").to("cuda:0")
        prompt_length = inputs["input_ids"].shape[-1]
        if prompt_length + 256 + 512 > 12288:
            raise ValueError("context length exceeds frozen 12K window; no truncation allowed")
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=256, do_sample=False,
                                         eos_token_id=self.eos_ids, pad_token_id=self.tokenizer.eos_token_id)
        ids = output[0, prompt_length:].tolist()
        from verl.tools.schemas import OpenAIFunctionToolSchema
        schemas = [OpenAIFunctionToolSchema.model_validate(t) for t in tools]
        content, functions = asyncio.run(self.parser.extract_tool_calls(ids, schemas))
        calls = [{"id": "call_" + uuid4().hex, "type": "function", "function": {"name": f.name, "arguments": f.arguments}} for f in functions]
        return {"model": self.receipt["alias"], "choices": [{"finish_reason": "length" if len(ids) >= 256 else "tool_calls" if calls else "stop",
                "message": {"role": "assistant", "content": content, "tool_calls": calls}}],
                "usage": {"prompt_tokens": prompt_length, "completion_tokens": len(ids), "total_tokens": prompt_length + len(ids)}}


def handler_for(backend):
    lock = threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, value):
            data = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        def do_GET(self):
            if self.path == "/health":
                self.reply(200, {"status": "READY"})
            elif self.path == "/v1/models":
                self.reply(200, {"data": [backend.identity]})
            else:
                self.reply(404, {"error": "unsupported endpoint"})
        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self.reply(404, {"error": "unsupported endpoint"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4 * 1024 * 1024:
                    raise ValueError("invalid request size")
                payload = json.loads(self.rfile.read(length))
                with lock:
                    result = backend.complete(payload)
                self.reply(200, result)
            except ValueError as exc:
                self.reply(400, {"error": str(exc)})
            except Exception as exc:
                self.reply(500, {"error": f"{type(exc).__name__}: {exc}"})
    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--receipt", type=Path, required=True)
    p.add_argument("--port", type=int, default=18122)
    p.add_argument("--load-receipt", type=Path)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if not a.execute:
        print(json.dumps({"status": "PLANNED", "receipt": str(a.receipt), "backend": "hf-peft", "model_load": "NOT_RUN"}))
        return
    if not 0 < a.port < 65536 or not a.load_receipt or a.load_receipt.exists():
        p.error("valid port and a new --load-receipt file are required")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", NO_PROXY="localhost,127.0.0.1", no_proxy="localhost,127.0.0.1")
    # Reserve the port before paying the model-loading cost. A load receipt is
    # written only after both the bind and strict adapter verification succeed.
    server = ThreadingHTTPServer(("127.0.0.1", a.port), BaseHTTPRequestHandler)
    try:
        backend = HfPeftBackend(read(a.receipt))
        server.RequestHandlerClass = handler_for(backend)
        a.load_receipt.parent.mkdir(parents=True, exist_ok=True)
        with a.load_receipt.open('x', encoding='utf-8') as stream:
            json.dump(backend.identity, stream, ensure_ascii=False, indent=2)
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
