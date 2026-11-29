"""Create a small checksummed payload; exclude weights, envs and server dependency files."""
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

from launch import read, save, sha, verify_payload

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] / "upstream"
sys.path[:0] = [str(REPO / "src"), str(REPO)]
from scripts.check_grpo_runtime import CURRENT_RUNTIME_FILES, validate_reward_runtime_files
from shopping_grpo.training.grpo.data_contract import validate_data

UPDATES = [
    "configs/grpo.yaml", "configs/grpo_recovery.yaml", "configs/grpo_recovery_smoke.yaml", "configs/agent_loop_recovery.yaml",
    "scripts/check_grpo_config.py", "scripts/check_grpo_runtime.py", "scripts/train_grpo.py",
    "scripts/apply_verl_dynamic_sampling_patch.py", "patches/verl-0.8.0-shopping-dynamic-sampling.patch",
    "environments/ShopSimulator/shop_env/shop_env/pack_api.py", "environments/ShopSimulator/shop_env/shop_env/shop_agent.py",
    "src/shopping_grpo/environment/actions.py", "src/shopping_grpo/environment/observation.py",
    "src/shopping_grpo/environment/approved_tasks.py", "src/shopping_grpo/training/grpo/data_contract.py",
    "src/shopping_grpo/training/grpo/adapter/agent_loop.py", "src/shopping_grpo/training/grpo/adapter/runtime.py",
    "src/shopping_grpo/training/grpo/adapter/session.py", "src/shopping_grpo/training/grpo/adapter/tools.py",
    "src/shopping_grpo/training/grpo/reward_profiles.py",
]


def build():
    ready = HERE / "ready"
    if ready.exists():
        verify_payload(ready, read(ready / "plan.json"))
        raise FileExistsError("existing bundle preserved; choose a new version after source changes")
    data = HERE / "data"
    manifest = validate_data(data / "train.parquet", REPO, data / "task-registry.json")
    latest = read(HERE / "latest-offline.json")
    summary = read(HERE / latest["run"] / "summary.json")
    tokens = read(HERE / "token-profile.json")
    if summary["status"] != "OFFLINE_PASSED" or summary["witnesses"] != 168 or len(tokens["smoke"]) != 6:
        raise ValueError("offline acceptance missing")
    original = read(HERE.parent / "recovery_mix/ready/training-plan.json")
    with tempfile.TemporaryDirectory(prefix="bundle-", dir=HERE) as scratch:
        dest = Path(scratch) / "ready"
        dest.mkdir()
        for name in ("launch.py", "cpu_probe.py", "README.md"):
            shutil.copyfile(HERE / name, dest / name)
        shutil.copytree(data, dest / "data", ignore=shutil.ignore_patterns("replay-witnesses.private.json"))
        for name in ("token-profile.json",):
            shutil.copyfile(HERE / name, dest / name)
        shutil.copyfile(HERE / latest["run"] / "summary.json", dest / "offline-summary.json")
        plan = {"schema": "approved-grpo-preparation-v1", "status": "OFFLINE_PREPARED_GPU_NOT_RUN",
                "source_commit": subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
                "model": manifest["model_source"], "protected_config": {k: original["protected_config"][k] for k in ("pyproject.toml", "uv.lock")},
                "updates": {}, "data_counts": {"ordinary": 997, "recovery_train": 132, "train_total": 1129, "validation": 36, "smoke": 6},
                "cpu_readiness_remote": "NOT_RUN", "gpu_grpo": "NOT_RUN", "seed_data": 42}
        for relative in UPDATES:
            source = REPO / relative
            before = subprocess.run(["git", "-C", str(REPO), "show", "HEAD:" + relative], capture_output=True)
            target = dest / "patches" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            plan["updates"][relative] = {"before": hashlib.sha256(before.stdout).hexdigest() if before.returncode == 0 else None,
                                          "after": sha(source)}
        native = read(REPO / "data/environment.json")
        native["runtime_files_sha256"] = {name: sha(REPO / relative) for name, relative in CURRENT_RUNTIME_FILES.items()}
        native["approved_task_extension"] = {"registry_sha256": manifest["registry_sha256"], "reward_version": "approved-recovery-reward-v1"}
        validate_reward_runtime_files(native, REPO)
        save(dest / "environment.json", native)
        evidence = {"schema": "reviewed-runtime-exception-v1", "protected_config": plan["protected_config"],
                    "override_versions": {"numpy": "1.26.4", "opencv-python-headless": "4.10.0.84"},
                    "allowed_conflict": {"owner": "vllm", "requirement": "opencv-python-headless>=4.13.0", "installed": "4.10.0.84"},
                    "source": {"run_id": "mix-20261125-1856", "sft_optimizer_updates": 72,
                               "receipt_sha256": manifest["source_receipt_sha256"],
                               "scope": "Actual mixed SFT and vLLM evaluation only; existing cv2 guard required. GRPO remains unverified."},
                    "grpo_validation": "NOT_RUN"}
        save(dest / "runtime-evidence.json", evidence)
        relative = "environments/ShopSimulator/shop_env/data/fine_items_eval_train_all.json.gz"
        plan["catalog"] = {"path": relative, "gzip_sha256": sha(REPO / relative),
                           "json_sha256": read(data / "task-registry.json")["catalog_json_sha256"]}
        plan["files"] = {p.relative_to(dest).as_posix(): sha(p) for p in sorted(dest.rglob("*")) if p.is_file()}
        save(dest / "plan.json", plan)
        verify_payload(dest, plan)
        files = {p.relative_to(dest).as_posix(): p for p in dest.rglob("*") if p.is_file()}
        archive = dest / "grpo-recovery-v1.tar.gz"
        with archive.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w") as tar:
                for name, p in sorted(files.items()):
                    info = tarfile.TarInfo("grpo-recovery-v1/" + name)
                    info.mode, info.size = 0o644, p.stat().st_size
                    with p.open("rb") as stream:
                        tar.addfile(info, stream)
        with tarfile.open(archive) as tar:
            if set(tar.getnames()) != {"grpo-recovery-v1/" + n for n in files}:
                raise ValueError("archive member set differs")
            for name, p in files.items():
                if hashlib.file_digest(tar.extractfile("grpo-recovery-v1/" + name), "sha256").hexdigest() != sha(p):
                    raise ValueError("archive member checksum differs")
        (dest / (archive.name + ".sha256")).write_text(sha(archive) + "  " + archive.name + "\n", encoding="utf-8", newline="\n")
        save(dest / "bundle-check.json", {"status": "VERIFIED", "members": len(files), "archive_sha256": sha(archive),
                                           "bytes": archive.stat().st_size, "model_weights": "EXCLUDED", "server_dependency_files": "EXCLUDED"})
        dest.rename(ready)
    print(json.dumps(read(ready / "bundle-check.json"), ensure_ascii=False))


if __name__ == "__main__":
    build()
