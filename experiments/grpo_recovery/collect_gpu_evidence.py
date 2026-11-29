"""Preserve all smoke attempts and checkpoint inventory without copying model weights."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path("/root/autodl-tmp/shopping-agent")
RUNS = ("grpo-smoke-20261126-2050", "grpo-smoke-20261126-2100", "grpo-smoke-20261126-2108")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    latest = ROOT / "outputs/audit" / RUNS[-1]
    files = {}
    summary = {"collected_utc": datetime.now(timezone.utc).isoformat(), "attempts": [],
               "protected_config": {n: sha(ROOT / n) for n in ("pyproject.toml", "uv.lock")},
               "weights_included_in_archive": False, "formal_training": "NOT_RUN", "final200": "NOT_RUN"}
    def include(folder, prefix):
        if not folder.is_dir():
            return
        for f in folder.rglob("*"):
            if f.is_file() and f.suffix in {".json", ".jsonl", ".log", ".txt", ".py", ".yaml", ".sha256"}:
                files[prefix + "/" + f.relative_to(folder).as_posix()] = f
    for run in RUNS:
        session = ROOT / "outputs/audit" / run
        output = ROOT / "outputs/smoke/grpo-recovery" / run
        row = {"run_id": run, "completion": None, "event_counts": {}, "optimizer_updates": 0, "parameter_probes": [], "artifacts": []}
        if (session / "completion.json").exists():
            row["completion"] = json.loads((session / "completion.json").read_text())
        f = output / "training_diagnostics.jsonl"
        if f.exists():
            events = [json.loads(t) for t in f.read_text().splitlines() if t]
            row["event_counts"] = dict(Counter(e.get("event") for e in events))
            row["optimizer_updates"] = row["event_counts"].get("optimizer_step", 0)
            row["optimizer_events"] = [e for e in events if e.get("event") == "optimizer_step"]
        for f in (session / "optimizer-probe").glob("optimizer-*.jsonl"):
            row["parameter_probes"].extend(json.loads(t) for t in f.read_text().splitlines() if t)
        if output.exists():
            for f in output.rglob("*"):
                if f.is_file():
                    row["artifacts"].append({"path": f.relative_to(output).as_posix(), "bytes": f.stat().st_size})
        include(session, "sessions/" + run)
        include(output, "outputs/" + run)
        for d in (ROOT / "outputs/runs").glob("*"):
            f = d / "run.json"
            if f.is_file():
                record = json.loads(f.read_text())
                if run in str(record.get("config", {})):
                    include(d, "native-runs/" + d.name)
        lease = ROOT / "outputs/services" / run
        include(lease, "services/" + run)
        summary["attempts"].append(row)
    summary["total_optimizer_update_events"] = sum(r["optimizer_updates"] for r in summary["attempts"])
    summary["nvidia_compute_processes"] = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=5).stdout.strip()
    path = latest / "evidence-summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    files["evidence-summary.json"] = path
    archive = ROOT / "outputs/audit/grpo-gpu-20261126-evidence.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, f in sorted(files.items()):
            tar.add(f, arcname=name, recursive=False)
    with tarfile.open(archive) as tar:
        if any(not m.isfile() or ".." in Path(m.name).parts or Path(m.name).is_absolute() for m in tar.getmembers()):
            raise ValueError("unexpected evidence member")
    checksum = sha(archive)
    archive.with_suffix(".gz.sha256").write_text(checksum + "  " + archive.name + "\n")
    print(json.dumps({"archive": str(archive), "sha256": checksum, "bytes": archive.stat().st_size,
                      "optimizer_updates": summary["total_optimizer_update_events"], "members": len(files)}))


if __name__ == "__main__":
    main()
