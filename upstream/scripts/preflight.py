#!/usr/bin/env python3
"""Read-only host and data preflight for the frozen reproduction."""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from audit_reproduction_data import ROOT, audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grpo-train", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    gpu = None
    if shutil.which("nvidia-smi"):
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        )
        gpu = result.stdout.strip().splitlines() if result.returncode == 0 else None
    model = ROOT / "outputs/models/sft-curriculum/stage-c/merged"
    report = {
        "status": "VERIFIED_STATIC",
        "code_root": str(ROOT),
        "host": {"os": platform.platform(), "python": sys.version.split()[0],
                 "logical_cpus": __import__("os").cpu_count(),
                 "free_bytes": shutil.disk_usage(ROOT).free, "gpu": gpu},
        "imports_available": {name: importlib.util.find_spec(name) is not None
                              for name in ("torch", "transformers", "peft", "verl", "vllm", "ray", "pyarrow")},
        "sft_stage_c_merged_exists": model.is_dir() and (model / "config.json").is_file(),
        "data_audit": audit(ROOT, args.grpo_train),
    }
    if report["data_audit"]["status"] == "PASSED_CPU":
        report["status"] = "PASSED_CPU_DATA_PREFLIGHT"
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    if report["data_audit"]["status"] != "PASSED_CPU":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
