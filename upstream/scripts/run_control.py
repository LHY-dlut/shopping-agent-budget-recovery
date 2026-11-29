"""Small, local run manifest and owned-child process runner."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
STATES = {"PLANNED", "BLOCKED", "RUNNING", "FAILED", "CANCELLED", "SUCCEEDED"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_identity() -> dict:
    def git(*args):
        result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
        return result.stdout.strip() if result.returncode == 0 else None
    return {"commit": git("rev-parse", "HEAD"), "dirty_paths": git("status", "--short")}


def hardware_identity() -> dict:
    identity = {"machine": platform.machine(), "processor": platform.processor(),
                "logical_cpus": os.cpu_count(), "gpus": "UNRESOLVED"}
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                 "--format=csv,noheader"], capture_output=True, text=True,
                                timeout=3, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return identity
    if result.returncode == 0:
        identity["gpus"] = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return identity


class RunRecord:
    def __init__(self, *, stage: str, output_root: Path, config: dict, validation_level="STATIC",
                 synthetic=False, run_id: str | None = None):
        self.run_id = run_id or f"{stage}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
        self.directory = Path(output_root).resolve() / self.run_id
        self.directory.mkdir(parents=True, exist_ok=False)
        self.path = self.directory / "run.json"
        self.data = {
            "run_id": self.run_id, "stage": stage, "status": "PLANNED",
            "validation_level": validation_level, "synthetic": bool(synthetic),
            "created_at": now(), "started_at": None, "ended_at": None,
            "code": git_identity(), "host": {"os": platform.platform(), "python": platform.python_version(),
                                               "hardware": hardware_identity()},
            "config": config, "commands": [], "artifacts": {}, "failure": None,
        }
        self._save()

    def _save(self):
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.path)

    def transition(self, status: str, *, failure: str | None = None):
        if status not in STATES:
            raise ValueError(f"unknown run status: {status}")
        if self.data["status"] in {"FAILED", "CANCELLED", "BLOCKED", "SUCCEEDED"}:
            raise ValueError("terminal run status cannot transition")
        self.data["status"] = status
        if status == "RUNNING" and self.data["started_at"] is None:
            self.data["started_at"] = now()
        if status in {"FAILED", "CANCELLED", "BLOCKED", "SUCCEEDED"}:
            self.data["ended_at"] = now()
        self.data["failure"] = failure
        self._save()

    def artifact(self, name: str, path: Path):
        target = Path(path).resolve()
        self.data["artifacts"][name] = {"path": str(target), "sha256": sha256(target) if target.is_file() else None}
        self._save()

    def run(self, argv: list[str], *, cwd: Path = ROOT, env: dict | None = None,
            timeout_seconds: float | None = None, name: str = "command") -> int:
        if self.data["status"] == "PLANNED":
            self.transition("RUNNING")
        if self.data["status"] != "RUNNING":
            raise ValueError("run is not active")
        log_path = self.directory / f"{name}.log"
        item = {"name": name, "argv": list(argv), "cwd": str(Path(cwd).resolve()),
                "log": str(log_path), "started_at": now(), "pid": None, "exit_code": None}
        self.data["commands"].append(item)
        self._save()
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        with log_path.open("wb") as log:
            try:
                process = subprocess.Popen(argv, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=os.name != "nt", creationflags=creationflags)
            except OSError as exc:
                item["ended_at"] = now()
                self._save()
                self.transition("FAILED", failure=f"{name} could not start: {exc}")
                raise
            item["pid"] = process.pid
            self._save()
            try:
                code = process.wait(timeout=timeout_seconds)
            except (KeyboardInterrupt, subprocess.TimeoutExpired, TimeoutError) as exc:
                self._stop_owned(process)
                item["exit_code"] = process.returncode
                item["ended_at"] = now()
                self._save()
                self.transition("CANCELLED" if isinstance(exc, KeyboardInterrupt) else "FAILED",
                                failure=f"{type(exc).__name__}: {exc}")
                raise
        item["exit_code"] = code
        item["ended_at"] = now()
        self._save()
        if code != 0:
            self.transition("FAILED", failure=f"{name} exited {code}; see {log_path}")
            raise subprocess.CalledProcessError(code, argv)
        return code

    @staticmethod
    def _stop_owned(process: subprocess.Popen):
        if process.poll() is not None:
            return
        if os.name != "nt":
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            if os.name != "nt":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
            process.wait(timeout=5)
