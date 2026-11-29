"""Plan, source-sync, verify, smoke, fit and serve the frozen recovery-mixture pilot."""
import argparse
from copy import deepcopy
import datetime
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

UPDATES = {"scripts/train_lora_sft.py", "src/shopping_grpo/training/sft/dataset.py"}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def shared(bundle, plan):
    path = bundle / "gpu_pilot_core.py"
    if sha(path) != plan["shared_core_sha256"]:
        raise ValueError("shared GPU launcher changed")
    spec = importlib.util.spec_from_file_location("recovery_mix_gpu_core", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_patch_inputs(project, bundle, plan):
    if set(plan["source_updates"]) != UPDATES:
        raise ValueError("source update scope must be the two reviewed SFT files")
    for rel, h in plan["protected_config"].items():
        if sha(project / rel) != h:
            raise ValueError(f"server dependency configuration changed: {rel}")
    for rel, record in plan["source_updates"].items():
        target = (project / rel).resolve()
        if not target.is_relative_to(project.resolve()) or sha(bundle / "patches" / rel) != record["after"]:
            raise ValueError(f"unsafe or modified source patch: {rel}")
        if sha(target) not in (record["before"], record["after"]):
            raise ValueError(f"server source differs from both reviewed versions: {rel}")


def replace_bytes(target, content):
    fd, name = tempfile.mkstemp(prefix=".mix-", dir=target.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(content)
        os.chmod(tmp, target.stat().st_mode & 0o777)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()


def apply_sources(project, bundle, plan, run):
    check_patch_inputs(project, bundle, plan)
    changed = {rel: (project / rel).read_bytes() for rel, rec in plan["source_updates"].items()
               if sha(project / rel) != rec["after"]}
    if not changed:
        return {"status": "ALREADY_APPLIED", "files": sorted(UPDATES)}
    backup = project / "outputs/audit" / ("recovery-mix-source-" + run)
    backup.mkdir(parents=True, exist_ok=False)
    for rel, content in changed.items():
        dest = backup / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
    written = []
    try:
        for rel in changed:
            target = project / rel
            replace_bytes(target, (bundle / "patches" / rel).read_bytes())
            written.append(rel)
        for rel, rec in plan["source_updates"].items():
            if sha(project / rel) != rec["after"]:
                raise ValueError("source copy verification failed")
        check_patch_inputs(project, bundle, plan)
    except BaseException:
        for rel in written:
            replace_bytes(project / rel, changed[rel])
        raise
    report = {"status": "APPLIED", "files": sorted(changed), "backup": str(backup)}
    save(backup / "applied.json", report)
    return report


def command_plan(core, plan, project, bundle, run, arm, port, smoke=False):
    result = core.commands(plan, project, bundle, run, arm, port)
    if smoke:
        if arm == "parent":
            raise ValueError("smoke needs a trainable arm")
        result = deepcopy(result)
        cmd = result["train"]
        cmd[cmd.index("--train") + 1] = (bundle / ("smoke-" + arm + ".jsonl")).as_posix()
        cmd[cmd.index("--max-steps") + 1] = "2"
        result["output"] = str(project / "outputs/pilots/budget-recovery" / run / ("smoke-" + arm))
        cmd[cmd.index("--output") + 1] = str(Path(result["output"]) / "adapter")
        result["merge"] = None
        result["expected_rows"] = 4
    return result


def verify_data(project, bundle, plan, arm, smoke=False):
    if arm == "parent":
        return None
    for rel, h in plan["protected"].items():
        if sha(project / rel) != h:
            raise ValueError("updated runtime source/config mismatch: " + rel)
    name = ("smoke-" if smoke else "") + arm + ".jsonl"
    expected_sha = plan["smoke_files"][name] if smoke else plan["files"][name]
    if sha(bundle / name) != expected_sha:
        raise ValueError("training data file changed")
    sys.path.insert(0, str(project / "src"))
    from shopping_grpo.training.sft import dataset
    if Path(dataset.__file__).resolve() != (project / "src/shopping_grpo/training/sft/dataset.py").resolve():
        raise ValueError("Python imported a different SFT dataset implementation")
    from transformers import AutoConfig, AutoProcessor, AutoTokenizer
    from shopping_grpo.training.sft.preprocessing import load_preprocessing_components
    tokenizer, processor, _ = load_preprocessing_components(
        plan["parent_merged"], AutoConfig, AutoTokenizer, AutoProcessor, local_files_only=True)
    examples, stats = dataset.load_supervised_examples(
        bundle / name, tokenizer, max_length=plan["limit"], chat_template=processor)
    report = {"rows": len(examples),
              "input_tokens": sum(len(e["input_ids"]) for e in examples),
              "labeled_tokens": sum(v != -100 for e in examples for v in e["labels"]),
              "causal_target_tokens": sum(v != -100 for e in examples for v in e["labels"][1:]),
              "explicit_message_mask_examples": sum("supervised_message_indices" in e for e in examples)}
    wanted = plan["smoke_arms"][arm] if smoke else plan["arms"][arm]
    if stats["dropped"] or stats["total"] != report["rows"] or any(report[k] != wanted[k] for k in report):
        raise ValueError(f"real tokenizer/mask differs from frozen local profile: {stats}, {report}")
    return report


def validate_update(summary, expected, steps):
    if (summary["train_examples"], summary["trainer_global_step"]) != (expected["rows"], steps):
        raise ValueError("training did not cover the expected examples/steps")
    for key in ("input_tokens", "labeled_tokens", "causal_target_tokens", "explicit_message_mask_examples"):
        if summary["supervision"][key] != expected[key]:
            raise ValueError("trainer used a different supervision mask")
    norms = [float(r["grad_norm"]) for r in summary["log_history"] if "grad_norm" in r]
    if len(norms) != steps or not all(math.isfinite(v) and v > 0 for v in [summary["parameter_delta_l2"], *norms]):
        raise ValueError("missing finite nonzero optimizer-update evidence")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("plan", "apply", "verify", "smoke", "fit", "serve"), nargs="?", default="plan")
    p.add_argument("--plan-file", type=Path, default=Path(__file__).with_name("training-plan.json"))
    p.add_argument("--project", type=Path, default=Path("/root/autodl-tmp/shopping-agent"))
    p.add_argument("--run", default="recovery-mix-01")
    p.add_argument("--arm", choices=("parent", "control", "paired"), default="parent")
    p.add_argument("--port", type=int, default=18122)
    p.add_argument("--until", type=int)
    p.add_argument("--smoke-plan", action="store_true")
    a = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", a.run) or not 0 < a.port < 65536:
        p.error("invalid run name/port")
    plan = read(a.plan_file)
    bundle = a.plan_file.resolve().parent
    core = shared(bundle, plan)
    cmd = command_plan(core, plan, a.project, bundle, a.run, a.arm, a.port,
                       smoke=a.operation == "smoke" or a.smoke_plan)
    if a.operation == "plan":
        print(json.dumps({"status": "PLANNED", "arm_meaning": plan["arm_meanings"][a.arm], **cmd}, indent=2))
        return
    if a.operation == "apply":
        print(apply_sources(a.project, bundle, plan, a.run))
        return
    if os.name != "posix":
        raise ValueError("real processor/training/service verification requires the existing Linux runtime")
    report = verify_data(a.project, bundle, plan, a.arm, smoke=a.operation == "smoke")
    if a.operation == "verify":
        print(json.dumps(report, indent=2))
        return
    if a.operation == "smoke":
        if a.until is None or not core.time.time() < a.until <= core.time.time() + 3600:
            raise ValueError("an explicit deadline within 60 minutes is required")
        parent = Path(plan["parent_merged"])
        if sha(parent / "model.safetensors") != plan["parent_weight_sha256"]:
            raise ValueError("parent weights changed")
        if core.subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip():
            raise RuntimeError("GPU already has a compute process")
        out = Path(cmd["output"])
        out.mkdir(parents=True, exist_ok=False)
        guard = Path("/root/autodl-tmp/cv2guard")
        if not (guard / "sitecustomize.py").is_file():
            raise ValueError("expected server cv2 guard missing")
        env = dict(os.environ, PYTHONPATH=f"{guard}:{a.project}/src:{a.project}", CV2_GUARD="1",
                   CV2_GUARD_LOG=str(out / "cv2.log"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   UV_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4")
        core.child(cmd["train"], a.project, env, out / "train.log", a.until)
        summary = read(out / "adapter/train_summary.json")
        validate_update(summary, report, 2)
        save(out / "smoke.json", {"status": "SUCCEEDED", "scope": "two optimizer updates; no checkpoint merge",
                                 "supervision": report, "completed": datetime.datetime.now().astimezone().isoformat()})
        return
    core.execute(a.operation, a.arm, plan, cmd, a.project, bundle, a.run, a.until)
    if a.operation == "fit":
        out = Path(cmd["output"])
        try:
            validate_update(read(out / "adapter/train_summary.json"), report, plan["optimizer_steps"])
        except BaseException:
            (out / "receipt.json").rename(out / "receipt.failed.json")
            raise


if __name__ == "__main__":
    main()
