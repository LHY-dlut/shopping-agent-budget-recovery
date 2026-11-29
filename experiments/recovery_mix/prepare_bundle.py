"""Package the frozen mixtures, reviewed SFT source updates and reusable GPU runner."""
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

from launch import command_plan, read, save, sha, shared

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] / "upstream"
OLD = HERE.parent / "budget_recovery"


def token_summary(rows, processor):
    from shopping_grpo.training.sft.dataset import inspect_supervised_example
    stats = {"rows": len(rows), "input_tokens": 0, "labeled_tokens": 0,
             "causal_target_tokens": 0, "explicit_message_mask_examples": 0}
    for row in rows:
        options = {}
        if "supervised_message_indices" in row:
            options["supervised_message_indices"] = row["supervised_message_indices"]
        r = inspect_supervised_example(row["messages"], row["tools"], processor, 8192, processor, **options)
        if r["status"] != "KEPT":
            raise ValueError("smoke row rejected by tokenizer/mask")
        stats["input_tokens"] += r["total_tokens"]
        stats["labeled_tokens"] += r["supervised_tokens"]
        stats["causal_target_tokens"] += sum(v != -100 for v in r["example"]["labels"][1:])
        stats["explicit_message_mask_examples"] += bool(options)
    return stats


def main():
    ready = HERE / "ready"
    if ready.exists():
        raise FileExistsError(ready)
    m = read(HERE / "data/manifest.json")
    old = read(OLD / "ready/training-plan.json")
    from make_data import TextProcessor, lines
    processor = TextProcessor()
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        dest = Path(tmp) / "ready"
        dest.mkdir()
        plan = {key: m[key] for key in ("parent_merged", "parent_weight_sha256", "parent_revision", "limit",
                                       "optimizer_steps", "batch_size", "gradient_accumulation", "arms")}
        plan.update(schema="recovery-mix-v1", seed=42, manifest_sha256=sha(HERE / "data/manifest.json"),
                    template_sha256=old["template_sha256"], shared_core_sha256=sha(OLD / "gpu_pilot.py"),
                    protected_config={k: old["protected"][k] for k in ("pyproject.toml", "uv.lock")},
                    arm_meanings={"parent": "retained standard SFT", "control": "mixture with all assistant turns supervised",
                                  "paired": "same mixture with explicit recovery decision supervision"},
                    files={arm + ".jsonl": m["files"][arm + ".jsonl"] for arm in ("control", "paired")},
                    smoke_files={"smoke-" + arm + ".jsonl": m["files"]["smoke-" + arm + ".jsonl"] for arm in ("control", "paired")},
                    smoke_arms={}, protected=dict(old["protected"]), source_updates={})
        for rel in ("scripts/train_lora_sft.py", "src/shopping_grpo/training/sft/dataset.py"):
            before = subprocess.check_output(["git", "-C", str(REPO), "show", "HEAD:" + rel])
            old_hash = hashlib.sha256(before).hexdigest()
            if rel in old["protected"] and old_hash != old["protected"][rel]:
                raise ValueError("source base differs from the A98 accepted entrypoint")
            patched = dest / "patches" / rel
            patched.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO / rel, patched)
            plan["source_updates"][rel] = {"before": old_hash, "after": sha(patched)}
            plan["protected"][rel] = sha(patched)
        for n, h in {**plan["files"], **plan["smoke_files"]}.items():
            if sha(HERE / "data" / n) != h:
                raise ValueError("frozen data changed")
            shutil.copyfile(HERE / "data" / n, dest / n)
        for arm in ("control", "paired"):
            plan["smoke_arms"][arm] = token_summary(lines(HERE / "data" / ("smoke-" + arm + ".jsonl")), processor)
        shutil.copyfile(OLD / "gpu_pilot.py", dest / "gpu_pilot_core.py")
        shutil.copyfile(HERE / "launch.py", dest / "launch.py")
        save(dest / "training-plan.json", plan)
        core = shared(dest, plan)
        project = Path("/root/autodl-tmp/shopping-agent")
        bundle = Path("/root/autodl-tmp/recovery-mix-v1")
        commands = [command_plan(core, plan, project, bundle, "recovery-mix-01", arm, 18122)
                    for arm in ("parent", "control", "paired")]
        smoke = [command_plan(core, plan, project, bundle, "recovery-mix-01", arm, 18122, smoke=True)
                 for arm in ("control", "paired")]
        save(dest / "dry-run.json", {"status": "PLANNED", "model_execution": "NOT_RUN", "commands": commands, "smoke": smoke})
        archive = dest / "recovery-mix-v1.tar.gz"
        contents = {p.relative_to(dest).as_posix(): p for p in dest.rglob("*")
                    if p.is_file() and p.name != "dry-run.json" and "__pycache__" not in p.parts}
        with archive.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as zipped:
            with tarfile.open(fileobj=zipped, mode="w") as tar:
                for n, p in sorted(contents.items()):
                    info = tarfile.TarInfo("recovery-mix-v1/" + n)
                    info.mode = 0o644
                    info.size = p.stat().st_size
                    with p.open("rb") as f:
                        tar.addfile(info, f)
        with tarfile.open(archive) as tar:
            if set(tar.getnames()) != {"recovery-mix-v1/" + n for n in contents}:
                raise ValueError("unexpected bundle entry")
            for n, p in contents.items():
                if hashlib.file_digest(tar.extractfile("recovery-mix-v1/" + n), "sha256").hexdigest() != sha(p):
                    raise ValueError("bundle member verification failed")
        (dest / (archive.name + ".sha256")).write_text(
            sha(archive) + "  " + archive.name + "\n", encoding="utf-8", newline="\n")
        save(dest / "files.json", {n: sha(p) for n, p in sorted(contents.items())})
        dest.rename(ready)
    print("OFFLINE_PREPARED", (ready / archive.name).stat().st_size, sha(ready / archive.name), flush=True)


if __name__ == "__main__":
    main()
