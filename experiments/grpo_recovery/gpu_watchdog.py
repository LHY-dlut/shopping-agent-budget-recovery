"""Per-session ownership record and last-resort evidence preservation/shutdown deadline."""
import argparse
import json
import os
from pathlib import Path
import signal
import tarfile
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--session", type=Path, required=True)
    p.add_argument("--deadline", type=float, required=True)
    a = p.parse_args()
    session = a.session.resolve()
    data = json.loads((session / "session.json").read_text())
    import psutil
    root = psutil.Process(data["driver_pid"])
    owned = {root.pid: root.create_time()}
    while time.time() < a.deadline:
        if (session / "shutdown-handled.json").is_file():
            return
        try:
            for child in root.children(recursive=True):
                owned[child.pid] = child.create_time()
        except psutil.Error:
            pass
        (session / "owned-pids.json").write_text(json.dumps(owned, indent=2) + "\n")
        time.sleep(5)
    (session / "hard-deadline-reached.json").write_text(json.dumps({"unix_time": time.time(), "pid_count": len(owned)}) + "\n")
    for pid, created in sorted(owned.items(), reverse=True):
        try:
            process = psutil.Process(pid)
            if process.create_time() == created:
                process.terminate()
        except psutil.Error:
            pass
    time.sleep(8)
    for pid, created in owned.items():
        try:
            process = psutil.Process(pid)
            if process.create_time() == created:
                process.kill()
        except psutil.Error:
            pass
    archive = session.with_suffix(".deadline.tar.gz")
    with tarfile.open(archive, "w:gz") as tar:
        for f in session.rglob("*"):
            if f.is_file() and f.suffix in {".json", ".jsonl", ".log", ".py"}:
                tar.add(f, arcname=f.relative_to(session).as_posix(), recursive=False)
    (session / "shutdown-request.json").write_text(json.dumps({"reason": "authorized hard session deadline", "evidence": str(archive), "billing": "NOT_QUERIED"}) + "\n")
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            args = (proc / "cmdline").read_bytes().split(b"\0")
            if args[:3] == [b"/bin/supervisord", b"-c", b"/init/supervisor/supervisor.ini"]:
                os.kill(int(proc.name), signal.SIGTERM)
                return
        except OSError:
            pass
    raise RuntimeError("platform supervisor not found; deadline evidence preserved")


if __name__ == "__main__":
    main()
