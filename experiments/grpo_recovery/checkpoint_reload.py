"""Reload the exported smoke base+adapter and run a bounded generation, without optimization."""
import argparse
import hashlib
import json
from pathlib import Path
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--export", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args()
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    base = AutoModelForImageTextToText.from_pretrained(a.export, dtype=torch.bfloat16,
                                                     device_map={"": "cuda:0"}, attn_implementation="sdpa",
                                                     local_files_only=True, trust_remote_code=False)
    model = PeftModel.from_pretrained(base, a.export / "lora_adapter", is_trainable=False,
                                     local_files_only=True).eval()
    saved = load_file(str(a.export / "lora_adapter/adapter_model.safetensors"), device="cpu")
    loaded = get_peft_model_state_dict(model)
    if set(saved) != set(loaded):
        raise ValueError("reloaded adapter keys differ from exported checkpoint")
    for key, expected in saved.items():
        if not torch.equal(loaded[key].detach().cpu().to(expected.dtype), expected):
            raise ValueError("reloaded adapter tensor differs: " + key)
    tokenizer = AutoTokenizer.from_pretrained(a.export, local_files_only=True, trust_remote_code=False)
    text = tokenizer.apply_chat_template([{"role": "user", "content": "请用一句简短中文说明你已准备好。"}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer(text, return_tensors="pt").to("cuda:0")
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=16, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
    new = output[0, inputs["input_ids"].shape[-1]:]
    if not len(new):
        raise ValueError("reloaded model produced no tokens")
    result = {"status": "RELOADED_AND_GENERATED", "adapter_tensors_verified": len(saved),
              "adapter_file_sha256": hashlib.sha256((a.export / "lora_adapter/adapter_model.safetensors").read_bytes()).hexdigest(),
              "generated_tokens": len(new), "generated_text": tokenizer.decode(new, skip_special_tokens=True),
              "elapsed_seconds": time.monotonic() - started,
              "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(), "training_updates_added": 0,
              "scope": "exported base+adapter exact tensor reload and short text generation; not task evaluation or full-state resume"}
    a.report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
