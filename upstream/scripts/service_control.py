#!/usr/bin/env python3
"""Plan and manage only services started by this project's service lease."""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import build_opener, ProxyHandler

ROOT = Path(__file__).resolve().parents[1]
LEASES = ROOT / "outputs/services"


def port_free(host: str, port: int) -> bool:
    with socket.socket() as probe:
        # Match the Linux HTTP server's rebind semantics after TIME_WAIT.
        # Windows SO_REUSEADDR can share an active port, so retain exclusivity there.
        if os.name != "nt":
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
            return True
        except OSError:
            return False


def process_start_ticks(pid: int) -> str | None:
    stat = Path(f"/proc/{pid}/stat")
    if not stat.is_file():
        return None
    # Field 22 is starttime; the command in parentheses may contain spaces.
    try:
        return stat.read_text(encoding="utf-8").rsplit(") ", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def service_plan(service: str, model: str | None = None, *, max_model_len=None,
                 gpu_memory_utilization=None, max_num_seqs=None, enforce_eager=None,
                 port=None, lease_root=None) -> dict:
    environment = {}
    if service == "environment":
        port = int(port if port is not None else os.environ.get("SHOPSIM_PORT", "5700"))
        argv = ["bash", str(ROOT / "scripts/start_environment.sh")]
    elif service == "model":
        port = int(port if port is not None else os.environ.get("LLM_PORT", "8000"))
        if not model:
            raise ValueError("model service requires --model")
        argv = ["bash", str(ROOT / "scripts/serve_model.sh"), model]
        length = int(max_model_len if max_model_len is not None else os.environ.get("LLM_MAX_MODEL_LEN", "24576"))
        memory = float(gpu_memory_utilization if gpu_memory_utilization is not None else os.environ.get("LLM_GPU_MEMORY_UTILIZATION", ".9"))
        sequences = max_num_seqs if max_num_seqs is not None else os.environ.get("LLM_MAX_NUM_SEQS")
        eager = (os.environ.get("LLM_ENFORCE_EAGER", "0") == "1") if enforce_eager is None else enforce_eager
        if length < 1 or not math.isfinite(memory) or not 0 < memory <= 1:
            raise ValueError("model length must be positive and memory utilization in (0,1]")
        environment.update(LLM_MAX_MODEL_LEN=str(length), LLM_GPU_MEMORY_UTILIZATION=str(memory),
                           LLM_ENFORCE_EAGER="1" if eager else "0")
        if sequences is not None:
            if int(sequences) < 1:
                raise ValueError("max num seqs must be positive")
            environment["LLM_MAX_NUM_SEQS"] = str(int(sequences))
    else:
        raise ValueError("unsupported service")
    if not 0 < port <= 65535:
        raise ValueError("port must be in 1..65535")
    environment["LLM_PORT" if service == "model" else "SHOPSIM_PORT"] = str(port)
    return {"service": service, "argv": argv, "host": "127.0.0.1", "port": port,
            "environment": environment, "lease": str(Path(lease_root or LEASES) / f"{service}.json"),
            "execution_blockers": (["service start requires Linux"] if sys.platform != "linux" else [])}


def stop_service(lease, *, grace_seconds=5):
    """Signal only the dedicated process group recorded by this service start."""
    current = process_start_ticks(lease["pid"])
    if current is not None and current != lease["start_ticks"]:
        raise RuntimeError("lease PID reused; refusing to stop unrelated process")
    try:
        os.killpg(lease["pid"], signal.SIGTERM)
        deadline = time.monotonic() + grace_seconds
        while time.monotonic() < deadline:
            try:
                os.waitpid(lease["pid"], os.WNOHANG)
            except ChildProcessError:
                pass  # stop CLI may be different from the launching parent
            os.killpg(lease["pid"], 0)
            time.sleep(.1)
        os.killpg(lease["pid"], signal.SIGKILL)
    except ProcessLookupError:
        pass
    Path(lease["lease"]).unlink(missing_ok=True)


def service_ready(plan):
    if plan["service"] != "model":
        return not port_free(plan["host"], plan["port"])
    try:
        # Local requests must not be routed through the user's network proxy.
        with build_opener(ProxyHandler({})).open(f"http://127.0.0.1:{plan['port']}/health", timeout=.5) as response:
            return response.status == 200
    except OSError:
        return False


def start_service(plan, *, timeout=30, extra_environment=None):
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("startup timeout must be finite and positive")
    if plan["execution_blockers"] or not port_free(plan["host"], plan["port"]):
        raise RuntimeError("service start blocked: platform or port unavailable")
    lease_path = Path(plan["lease"])
    if lease_path.exists():
        raise RuntimeError(f"existing service lease; inspect first: {lease_path}")
    lease_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = lease_path.with_suffix(".log")
    environment = {**os.environ, **(extra_environment or {}), **plan["environment"]}
    started = time.monotonic()
    with log_path.open("ab") as log:
        process = subprocess.Popen(plan["argv"], cwd=ROOT, env=environment,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    lease = {"service": plan["service"], "pid": process.pid, "start_ticks": process_start_ticks(process.pid),
             "argv": plan["argv"], "port": plan["port"], "log": str(log_path), "lease": str(lease_path),
             "environment": plan["environment"]}
    try:
        if lease["start_ticks"] is None:
            raise RuntimeError(f"service exited before lease could be recorded; see {log_path}")
        lease_path.write_text(json.dumps(lease, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        while time.monotonic() - started < timeout:
            if process.poll() is not None:
                raise RuntimeError(f"service exited {process.returncode}; see {log_path}")
            if service_ready(plan):
                return {**lease, "status": "RUNNING", "startup_seconds": time.monotonic() - started}
            time.sleep(.2)
        raise TimeoutError(f"service not ready within {timeout}s; see {log_path}")
    except BaseException:
        stop_service(lease)
        process.wait(timeout=5)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("service", choices=("environment", "model"))
    parser.add_argument("action", choices=("plan", "start", "stop", "status"))
    parser.add_argument("--model")
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float)
    parser.add_argument("--max-num-seqs", type=int)
    parser.add_argument("--enforce-eager", action="store_true", default=None)
    parser.add_argument("--port", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run and args.action not in {"plan", "start"}:
        parser.error("dry-run supports plan/start only")
    plan = service_plan(args.service, args.model, max_model_len=args.max_model_len,
                        gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=args.max_num_seqs,
                        enforce_eager=args.enforce_eager, port=args.port) if args.action in {"plan", "start"} else None
    lease_path = LEASES / f"{args.service}.json"
    if args.action == "plan" or args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    if sys.platform != "linux":
        raise SystemExit("service control execution requires Linux")
    if args.action in {"stop", "status"}:
        if not lease_path.is_file():
            raise SystemExit("no project-owned service lease")
        lease = json.loads(lease_path.read_text(encoding="utf-8"))
        owned = lease["start_ticks"] is not None and process_start_ticks(lease["pid"]) == lease["start_ticks"]
        if args.action == "status":
            print(json.dumps({**lease, "owned_process_alive": owned}, ensure_ascii=False))
            return
        stop_service({**lease, "lease": str(lease_path)})
        print(json.dumps({"service": args.service, "status": "STOPPED", "pid": lease["pid"]}))
        return
    print(json.dumps(start_service(plan, timeout=args.timeout), ensure_ascii=False))


if __name__ == "__main__":
    main()
