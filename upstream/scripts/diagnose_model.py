#!/usr/bin/env python3
"""Bounded, local-snapshot vLLM inference diagnostic. Never trains or downloads."""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, ProxyHandler, build_opener

try:
    from scripts.model_artifacts import local_model_info
    from scripts.run_control import RunRecord
    from scripts.service_control import service_plan, start_service, stop_service
    from scripts.check_grpo_runtime import dependency_metadata_report
except ModuleNotFoundError:
    from model_artifacts import local_model_info
    from run_control import RunRecord
    from service_control import service_plan, start_service, stop_service
    from check_grpo_runtime import dependency_metadata_report

ROOT = Path(__file__).resolve().parents[1]
OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "UV_OFFLINE": "1",
           "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="local pinned HF snapshot; no remote model IDs")
    parser.add_argument("--model-revision")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/diagnostics/model")
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=.3)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--timeout-seconds", type=float, default=900)
    parser.add_argument("--startup-timeout", type=float, default=600)
    parser.add_argument("--request-timeout", type=float, default=60)
    parser.add_argument("--task-id", type=int, help="optional SFT-train task for one real environment search")
    parser.add_argument("--env-url", default="http://127.0.0.1:5700")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--inspection-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not 128 <= args.max_model_len <= 2048 or not 1 <= args.max_new_tokens <= 128:
        parser.error("this diagnostic is limited to context 128..2048 and output 1..128")
    for value in (args.timeout_seconds, args.startup_timeout, args.request_timeout):
        if not math.isfinite(value) or value <= 0:
            parser.error("timeouts must be finite and positive")
    if not math.isfinite(args.gpu_memory_utilization) or not 0 < args.gpu_memory_utilization <= 1:
        parser.error("GPU memory utilization must be in (0,1]")
    local_url(args.env_url)
    target = args.output_root.resolve()
    if any(target == p or p in target.parents for p in (ROOT / "outputs/models", ROOT / "outputs/evaluation")):
        parser.error("diagnostic outputs must not enter formal model/evaluation directories")
    return args


def local_url(url):
    value = urlparse(url)
    if value.scheme != "http" or value.hostname not in {"127.0.0.1", "localhost", "::1"} or value.username or value.password:
        raise ValueError("diagnostic HTTP endpoints must be local loopback without credentials")
    return url


def post_json(url, body, timeout):
    local_url(url)
    request = Request(url, json.dumps(body, ensure_ascii=False).encode("utf-8"),
                      {"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
        return json.loads(response.read())


def requests_for_probe(args):
    from shopping_grpo.environment.tools import SHOP_TOOL_SCHEMAS
    tools = [s for s in SHOP_TOOL_SCHEMAS if s["function"]["name"] == "search_products"]
    common = {"model": "shopping-agent", "temperature": 0, "seed": 42,
              "max_tokens": args.max_new_tokens, "chat_template_kwargs": {"enable_thinking": False}}
    return [
        ("short_text", {**common, "messages": [{"role": "user", "content": "Reply with one short greeting."}]}),
        ("tool_schema", {**common, "messages": [{"role": "user", "content":
            "搜索功能是否可用: True。请调用一次 search_products，query 为 枕头。只输出工具调用。"}],
                         "tools": tools, "tool_choice": "auto", "parallel_tool_calls": False}),
    ]


def inspect_processor(args):
    # No weights are loaded here. Config/processor presence is not worker reachability.
    from transformers import AutoConfig, AutoTokenizer, AutoProcessor
    from shopping_grpo.training.sft.preprocessing import load_preprocessing_components
    tokenizer, processor, multimodal = load_preprocessing_components(
        str(args.model), AutoConfig, AutoTokenizer, AutoProcessor,
        revision=args.model_revision, local_files_only=True)
    lengths = {}
    for name, request in requests_for_probe(args):
        text = processor.apply_chat_template(request["messages"], tools=request.get("tools"),
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
        lengths[name] = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        if lengths[name] + args.max_new_tokens > args.max_model_len:
            raise ValueError(f"{name} prompt plus output exceeds diagnostic context; no truncation applied")
    return {"tokenizer_class": type(tokenizer).__name__, "processor_class": type(processor).__name__,
            "multimodal_config": multimodal, "has_image_processor": hasattr(processor, "image_processor"),
            "prompt_tokens": lengths, "model_weights_loaded_by_inspector": False,
            "vllm_worker_visual_weights": "UNOBSERVED", "cv2_path_not_used": "NOT_PROVEN"}


def check_response(name, response):
    choice = response["choices"][0]
    if choice.get("finish_reason") == "length":
        raise ValueError(f"{name} reached output limit; diagnostic response incomplete")
    message = choice["message"]
    if name == "short_text":
        if not isinstance(message.get("content"), str) or not message["content"].strip():
            raise ValueError("empty short-text response")
        return None
    calls = message.get("tool_calls") or []
    if len(calls) != 1 or calls[0].get("type") != "function":
        raise ValueError("expected exactly one function tool call")
    function = calls[0]["function"]
    parameters = json.loads(function["arguments"])
    if function["name"] != "search_products" or not isinstance(parameters, dict) or set(parameters) != {"query"}:
        raise ValueError("tool schema mismatch")
    if not isinstance(parameters["query"], str) or not parameters["query"].strip():
        raise ValueError("query must be a nonempty string")
    from shopping_grpo.environment.tools import tool_call_to_action
    return tool_call_to_action(function["name"], parameters)


class GpuSampler:
    """Device-wide sampled NVML counters via nvidia-smi, including worker processes."""
    def __init__(self, path):
        self.path = Path(path)
        self.stop = threading.Event()
        self.thread = None
        self.rows = []

    @staticmethod
    def query(fields, kind):
        result = subprocess.run(["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=2, check=True)
        return list(csv.reader(io.StringIO(result.stdout), skipinitialspace=True))

    def sample(self):
        row = {"time_unix": time.time()}
        try:
            row["gpus"] = self.query("index,uuid,memory.used,memory.total", "gpu")
            row["processes"] = self.query("pid,gpu_uuid,used_memory", "compute-apps")
        except (OSError, subprocess.SubprocessError) as exc:
            row["error"] = str(exc)
        self.rows.append(row)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")

    def start(self):
        self.sample()
        def loop():
            while not self.stop.wait(1):
                self.sample()
        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()

    def finish(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=5)
        peaks = {}
        for row in self.rows:
            for gpu in row.get("gpus", []):
                try:
                    peaks[gpu[1]] = max(peaks.get(gpu[1], 0), float(gpu[2]))
                except (ValueError, IndexError):
                    continue
        return {"status": "SAMPLED" if peaks else "UNAVAILABLE", "peak_used_mib_by_gpu": peaks,
                "samples": len(self.rows), "errors": sum("error" in row for row in self.rows),
                "scope": "device-wide sampled usage, includes other processes; may miss transient peaks",
                "launcher_torch_peak": "NOT_USED: does not measure vLLM worker allocations"}


def plan(args):
    info = local_model_info(args.model, args.model_revision, require_weights=True)
    service = service_plan("model", str(args.model.absolute()), max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=1, enforce_eager=True, port=args.port)
    blockers = [*info["execution_blockers"], *service["execution_blockers"]]
    if sys.platform == "linux" and not any(Path("/dev").glob("nvidia[0-9]*")):
        blockers.append("no NVIDIA GPU device; do not load model weights in no-card mode")
    if not (ROOT / ".venv/bin/vllm").is_file():
        blockers.append("project .venv/bin/vllm executable missing")
    if args.task_id is not None:
        manifest = json.loads((ROOT / "data/sft_curriculum/manifest.json").read_text(encoding="utf-8"))
        ids = set().union(*(set(b["train_task_ids"]) for b in manifest["buckets"].values()))
        if args.task_id not in ids:
            blockers.append("environment diagnostic task must be an SFT train ID")
    return {"status": "PLANNED", "scope": "inference/tool diagnostic only; no training acceptance",
            "model": info, "service": service, "timeout_seconds": args.timeout_seconds,
            "max_new_tokens": args.max_new_tokens, "seed": 42, "task_id": args.task_id,
            "execution_blockers": blockers, "training": "NOT_RUN", "platform_shutdown": "NOT_IMPLEMENTED"}


def run_inspector(args, record, remaining):
    output = record.directory / "processor.json"
    command = [sys.executable, str(Path(__file__).absolute()), "--model", str(args.model.absolute()),
               "--model-revision", args.model_revision, "--max-model-len", str(args.max_model_len),
               "--max-new-tokens", str(args.max_new_tokens), "--inspection-output", str(output)]
    record.run(command, env={**os.environ, **OFFLINE}, timeout_seconds=remaining(), name="processor")
    return json.loads(output.read_text(encoding="utf-8"))


def run_diagnostic(args, planned, *, synthetic=False, inspector=run_inspector,
                   starter=start_service, stopper=stop_service, http=post_json, sampler_factory=GpuSampler,
                   metadata_reader=dependency_metadata_report):
    if synthetic and "fixtures" not in args.output_root.parts:
        raise ValueError("synthetic diagnostics must use a fixtures output root")
    record = RunRecord(stage="model-diagnostic", output_root=args.output_root,
                       config=planned, synthetic=synthetic, validation_level="FIXTURE" if synthetic else "RUNTIME_DIAGNOSTIC")
    record.transition("RUNNING")
    report = {"run_id": record.run_id, "synthetic": synthetic, "status": "RUNNING", "events": [],
              "training_acceptance": "NOT_RUN", "environment_feedback": "NOT_RUN",
              "visual_worker_state": "UNOBSERVED", "dependency_compatibility": "NOT_CERTIFIED"}
    deadline = time.monotonic() + args.timeout_seconds
    def remaining(limit=None):
        value = deadline - time.monotonic()
        if value <= 0:
            raise TimeoutError("diagnostic total deadline exceeded")
        return min(value, limit) if limit else value
    def event(name, fn):
        started = time.monotonic()
        item = {"name": name, "status": "RUNNING"}
        report["events"].append(item)
        try:
            value = fn()
            item.update(status="SUCCEEDED", result=value)
            return value
        except BaseException as exc:
            item.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            item["latency_seconds"] = time.monotonic() - started
    lease, sampler, env = None, sampler_factory(record.directory / "gpu_samples.jsonl"), None
    status, failure = "SUCCEEDED", None
    try:
        report["dependencies"] = metadata_reader()
        report["processor"] = event("processor_inspection", lambda: inspector(args, record, remaining))
        sampler.start()
        service = service_plan("model", str(args.model.absolute()), max_model_len=args.max_model_len,
                    gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=1,
                    enforce_eager=True, port=args.port, lease_root=record.directory / "services")
        lease = event("model_startup", lambda: starter(service, timeout=remaining(args.startup_timeout),
                      extra_environment={**OFFLINE, "SERVED_MODEL_NAME": "shopping-agent"}))
        action = None
        for name, body in requests_for_probe(args):
            response = event(name, lambda body=body: http(f"http://127.0.0.1:{args.port}/v1/chat/completions",
                                                         body, remaining(args.request_timeout)))
            action = event(name + "_validation", lambda: check_response(name, response)) or action
            print(json.dumps({"probe": name, "message": response["choices"][0]["message"]}, ensure_ascii=False))
        if args.task_id is not None:
            from shopping_grpo.environment.client import ShopAgentEnv
            env = ShopAgentEnv(args.env_url, transport=http, timeout=remaining(args.request_timeout))
            event("environment_reset", lambda: env.reset(args.task_id))
            env.timeout = remaining(args.request_timeout)
            event("environment_search", lambda: env.step(action))
            report["environment_feedback"] = "ONE_SEARCH_COMPLETED_NOT_TASK_EVALUATION"
    except BaseException as exc:
        status = "CANCELLED" if isinstance(exc, KeyboardInterrupt) else "FAILED"
        failure = f"{type(exc).__name__}: {exc}"
    finally:
        # Leave time for owned-service/lease cleanup after the work deadline.
        if sys.platform == "linux":
            signal.setitimer(signal.ITIMER_REAL, 0)
        for name, fn in (("environment_release", (lambda: env.release()) if env else None),
                         ("service_stop", (lambda: stopper(lease)) if lease else None)):
            if fn:
                try:
                    if env:
                        env.timeout = 5
                    event(name, fn)
                except BaseException as exc:
                    status, failure = "FAILED", f"cleanup failed: {exc}; previous failure: {failure}"
        report["gpu_memory"] = sampler.finish()
        report.update(status=status, failure=failure)
        log_path = record.directory / "services/model.log"
        if log_path.exists():
            report["warning_error_excerpt"] = [line[:500] for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    if any(word in line.lower() for word in ("opencv", "cv2", "error", "warning", "traceback"))][:50]
        write_json(record.directory / "report.json", report)
        record.artifact("report", record.directory / "report.json")
        if record.data["status"] == "RUNNING":
            record.transition(status, failure=failure)
    print(json.dumps({"status": status, "report": str(record.directory / "report.json"),
                      "training": "NOT_RUN"}, ensure_ascii=False))
    return 0 if status == "SUCCEEDED" else (130 if status == "CANCELLED" else 1)


def main(argv=None):
    args = parse_args(argv)
    planned = plan(args)
    if args.dry_run:
        print(json.dumps(planned, ensure_ascii=False, indent=2))
        return 0
    if args.inspection_output:
        info = local_model_info(args.model, args.model_revision)
        if info["execution_blockers"]:
            raise SystemExit("; ".join(info["execution_blockers"]))
        write_json(args.inspection_output, inspect_processor(args))
        return 0
    if planned["execution_blockers"]:
        print(json.dumps({**planned, "status": "BLOCKED"}, ensure_ascii=False, indent=2))
        return 2
    def timed_out(signum, frame):
        raise TimeoutError("diagnostic total wall-clock timeout")
    def cancelled(signum, frame):
        raise KeyboardInterrupt("diagnostic cancelled")
    previous = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGALRM)}
    signal.signal(signal.SIGALRM, timed_out)
    signal.signal(signal.SIGINT, cancelled)
    signal.signal(signal.SIGTERM, cancelled)
    signal.setitimer(signal.ITIMER_REAL, args.timeout_seconds)
    try:
        return run_diagnostic(args, planned)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())
