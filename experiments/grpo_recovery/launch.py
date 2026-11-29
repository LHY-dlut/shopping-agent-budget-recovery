"""Verify/apply a reviewed payload, prepare CPU assets, or explicitly execute bounded GRPO smoke."""
import argparse
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from uuid import uuid4

HERE = Path(__file__).resolve().parent


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def save(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def module(project, name):
    sys.path[:0] = [str(project / "scripts"), str(project / "src"), str(project)]
    spec = importlib.util.spec_from_file_location("prepared_" + name, project / "scripts" / (name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def verify_payload(folder, plan):
    for relative, expected in plan["files"].items():
        path = (folder / relative).resolve()
        if not path.is_relative_to(folder.resolve()) or not path.is_file() or sha(path) != expected:
            raise ValueError("payload checksum/path mismatch: " + relative)
    for relative in plan["updates"]:
        if relative in {"pyproject.toml", "uv.lock"} or ".venv" in Path(relative).parts:
            raise ValueError("dependency files/environments cannot be deployed by this bundle")


def protected(project, plan):
    for relative, expected in plan["protected_config"].items():
        if sha(project / relative) != expected:
            raise ValueError("protected server config differs; preserve it and audit: " + relative)


def apply_updates(project, folder, plan):
    protected(project, plan)
    pending = []
    for relative, spec in plan["updates"].items():
        target = (project / relative).resolve()
        if not target.is_relative_to(project) or not target.parent.is_relative_to(project):
            raise ValueError("source update escapes project")
        current = sha(target) if target.is_file() else None
        if current == spec["after"]:
            continue
        if current != spec["before"]:
            raise ValueError("server source differs; refusing overwrite: " + relative)
        pending.append(relative)
    backup = project / "outputs/patches" / ("grpo-recovery-" + uuid4().hex[:12])
    backup.mkdir(parents=True)
    applied = []
    try:
        for relative in pending:
            target = project / relative
            old = backup / relative
            if target.exists():
                old.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(target, old)
            target.parent.mkdir(parents=True, exist_ok=True)
            applied.append(relative)
            shutil.copyfile(folder / "patches" / relative, target)
            if sha(target) != plan["updates"][relative]["after"]:
                raise ValueError("copied source differs: " + relative)
        protected(project, plan)
        save(backup / "receipt.json", {"status": "SOURCE_APPLIED", "files": pending, "plan_sha256": sha(folder / "plan.json")})
    except BaseException:
        for relative in reversed(applied):
            if (backup / relative).exists():
                shutil.copyfile(backup / relative, project / relative)
            else:
                (project / relative).unlink()
        raise
    return backup


def frozen_sources(project, plan):
    protected(project, plan)
    for relative, spec in plan["updates"].items():
        if not (project / relative).is_file() or sha(project / relative) != spec["after"]:
            raise ValueError("apply the reviewed source updates first: " + relative)


def training_arguments(project, folder, plan, run_id, timeout, port, mode="smoke"):
    if mode not in {"smoke", "pilot"}:
        raise ValueError("unknown bounded training mode")
    d = folder / "data"
    pilot_config = folder / plan["pilot"]["config_file"] if plan.get("pilot", {}).get("config_file") else project / "configs/grpo_recovery_pilot.yaml"
    return ["--profile", "baseline", "--model", plan["model"]["model_path"],
            "--model-revision", plan["model"]["base_revision"], "--train-data", str(d / ("smoke.parquet" if mode == "smoke" else "train.parquet")),
            "--val-data", str(d / "validation.parquet"), "--task-registry", str(d / "task-registry.json"),
            "--tool-config", str(d / "tools.json"), "--environment-manifest", str(folder / "environment.json"),
            "--runtime-evidence", str(folder / "runtime-evidence.json"),
            *(["--smoke"] if mode == "smoke" else ["--config", str(pilot_config)]),
            "--required-updates", "2" if mode == "smoke" else "20", "--timeout-seconds", str(timeout),
            "--output", str(project / ("outputs/smoke/grpo-recovery" if mode == "smoke" else "outputs/pilots/grpo-recovery") / run_id),
            "--env-url", f"http://127.0.0.1:{port}"]


def environment_variables(project, folder, ready):
    """The API's sibling web_agent_site package must resolve from any working directory."""
    env_root = project / "environments/ShopSimulator/shop_env"
    return {"SHOPSIM_PRODUCT_FILE": str(Path(ready["assets"]) / "products.json"),
            "SHOP_SEARCH_INDEX": str(Path(ready["assets"]) / "products.sqlite3"),
            "SHOP_ENV_CONFIG": str(env_root / "configs/environment.json"),
            "SHOPPING_TASK_REGISTRY": str(folder / "data/task-registry.json"),
            "SHOPSIM_ENV_SLOTS": "8", "SHOP_MAX_STEPS": "35", "PYTHONUTF8": "1",
            "PYTHONPATH": os.pathsep.join(filter(None, (str(project / "src"), str(env_root), os.environ.get("PYTHONPATH"))))}


def prepare_evaluation_workspace(project, folder):
    workspace = folder / 'eval_workspace'
    link = workspace / 'upstream'
    if link.exists() or link.is_symlink():
        if not link.is_symlink() or link.resolve() != project.resolve():
            raise ValueError('evaluation workspace upstream must link to this existing project')
    else:
        link.symlink_to(project.resolve(), target_is_directory=True)
    return workspace


def cpu_prepare(project, folder, plan, cpu_python):
    frozen_sources(project, plan)
    for name, command in (("main", [str(project / ".venv/bin/python"), "-c", "import importlib.metadata; print(importlib.metadata.version('verl'))"]),
                          ("environment", [str(cpu_python), "-c", "import flask,gym,bs4; print('CPU simulator imports ready')"])):
        subprocess.run(command, check=True, timeout=60)
    runs = module(project, "run_control")
    record = runs.RunRecord(stage="grpo-cpu-prepare", output_root=project / "outputs/grpo-preparation",
                            validation_level="CPU_ONLY", config={"plan_sha256": sha(folder / "plan.json"), "gpu": "NOT_RUN"})
    record.transition("RUNNING")
    assets = project / "outputs/derived/grpo-recovery-assets"
    assets.mkdir(parents=True, exist_ok=True)
    try:
        catalog = project / plan["catalog"]["path"]
        if sha(catalog) != plan["catalog"]["gzip_sha256"]:
            raise ValueError("original product source changed")
        product = assets / "products.json"
        if not product.is_file() or sha(product) != plan["catalog"]["json_sha256"]:
            tmp = assets / "products.partial"
            with gzip.open(catalog, "rb") as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if sha(tmp) != plan["catalog"]["json_sha256"]:
                raise ValueError("uncompressed catalog differs from registry")
            tmp.replace(product)
        index = assets / "products.sqlite3"
        index_manifest = index.with_suffix(".manifest.json")
        env_root = project / "environments/ShopSimulator/shop_env"
        if not index.is_file() or not index_manifest.is_file() or read(index_manifest)["product_data_sha256"] != sha(product):
            record.run([str(cpu_python), str(env_root / "scripts/build_index.py"), "--products", str(product), "--output", str(index)],
                       timeout_seconds=600, name="cpu-index")
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        record.run([str(cpu_python), str(folder / "cpu_probe.py"), "--project", str(project), "--data", str(folder / "data"), "--assets", str(assets)],
                   cwd=record.directory, env=env, timeout_seconds=300, name="cpu-native-api")
        trainer = module(project, "train_grpo")
        args = trainer.parse_args(training_arguments(project, folder, plan, "cpu-planning-only", 1500, 5700))
        command, training_env, blockers = trainer.plan_command(args)
        if blockers:
            raise ValueError("GPU execution prerequisites remain: " + json.dumps(blockers))
        training_env.update(PYTHONUTF8="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        record.run([str(project / ".venv/bin/python"), str(project / "scripts/apply_verl_dynamic_sampling_patch.py")],
                   env=training_env, timeout_seconds=60, name="cpu-verl-patch")
        record.run([str(project / ".venv/bin/python"), str(project / "scripts/check_grpo_config.py"), *command[5:]],
                   env=training_env, timeout_seconds=180, name="cpu-hydra")
        pilot_args = trainer.parse_args(training_arguments(project, folder, plan, "cpu-pilot-planning-only", 1800, 5700, "pilot"))
        pilot_command, pilot_env, pilot_blockers = trainer.plan_command(pilot_args)
        if pilot_blockers:
            raise ValueError("pilot prerequisites remain: " + json.dumps(pilot_blockers))
        literal_command, _ = trainer.literal_ray_environment(pilot_command, pilot_env)
        record.run([str(project / ".venv/bin/python"), str(project / "scripts/check_grpo_config.py"), *literal_command[5:]],
                   env=pilot_env, timeout_seconds=180, name="cpu-pilot-hydra-and-ray-transport")
        # Metadata/known exception checks read dist-info only, never engines.
        check = "import sys; sys.path.insert(0,'scripts'); import check_grpo_runtime as r; e=r.reviewed_runtime_evidence(); v=dict(r.EXPECTED_VERSIONS); v.update(e['override_versions']); r.validate_dependency_report(r.dependency_metadata_report(expected_versions=v),e)"
        record.run([str(project / ".venv/bin/python"), "-c", check], env=training_env, timeout_seconds=60, name="cpu-dependency-evidence")
        if 'evaluation_protocol_sha256' in plan:
            workspace = prepare_evaluation_workspace(project, folder)
            evaluator = workspace / 'experiments/grpo_recovery/evaluate_pilot.py'
            evaluation_root = workspace / 'experiments/grpo_recovery'
            record.run([str(cpu_python), str(evaluator), 'plan'], env=env, timeout_seconds=120, name='cpu-evaluation-plan')
            record.run([str(cpu_python), str(evaluator), 'fixture', '--assets', str(assets), '--limit', '3',
                        '--output', str(record.directory / 'fixtures/evaluation')], env=env, timeout_seconds=600, name='cpu-evaluation-fixture')
            record.run([str(project / '.venv/bin/python'), str(evaluation_root / 'model_receipts.py'), '--kind', 'sft',
                        '--alias', 'sft-control-f10', '--base', plan['model']['model_path'], '--training-manifest', str(folder / 'data/manifest.json'),
                        '--output', str(record.directory / 'sft-model-receipt.json')], env=env, timeout_seconds=300, name='cpu-register-sft-files')
        guard = Path("/root/autodl-tmp/cv2guard/sitecustomize.py")
        if not guard.is_file():
            raise ValueError("existing cv2 import guard missing; preserve environment and investigate in CPU mode")
        ready = {"status": "CPU_READY_GPU_NOT_RUN", "project": str(project), "plan_sha256": sha(folder / "plan.json"),
                 "data_sha256": sha(folder / "data/manifest.json"), "cpu_python": str(cpu_python), "assets": str(assets),
                 "index_sha256": sha(index), "index_manifest_sha256": sha(index_manifest),
                 "run": str(record.directory), "cv2_guard_sha256": sha(guard), "grpo_training": "NOT_RUN"}
        save(folder / "cpu-ready.json", ready)
        record.artifact("cpu_ready", folder / "cpu-ready.json")
        record.transition("SUCCEEDED")
        print(json.dumps(ready, ensure_ascii=False, indent=2))
    except BaseException as exc:
        if record.data["status"] in {"PLANNED", "RUNNING"}:
            record.transition("FAILED", failure=repr(exc))
        raise


def smoke(project, folder, plan, run_id, timeout, port, mode="smoke"):
    frozen_sources(project, plan)
    if mode == 'pilot' and shutil.disk_usage(project).free < 20 * 1024**3:
        raise ValueError('pilot needs at least 20 GiB free for its owned checkpoint/export workspace; no old artifacts are deleted')
    ready = read(folder / "cpu-ready.json")
    if (ready["project"] != str(project) or ready["plan_sha256"] != sha(folder / "plan.json")
            or ready["data_sha256"] != sha(folder / "data/manifest.json")
            or ready["index_sha256"] != sha(Path(ready["assets"]) / "products.sqlite3")):
        raise ValueError("CPU readiness is stale")
    env_root = project / "environments/ShopSimulator/shop_env"
    os.environ.update(environment_variables(project, folder, ready))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      VLLM_USE_FLASHINFER_SAMPLER="0", NO_PROXY="localhost,127.0.0.1", no_proxy="localhost,127.0.0.1")
    guard = Path("/root/autodl-tmp/cv2guard")
    if not (guard / "sitecustomize.py").is_file() or sha(guard / "sitecustomize.py") != ready["cv2_guard_sha256"]:
        raise ValueError("existing reviewed cv2 guard missing; do not reinstall dependencies")
    os.environ["PYTHONPATH"] = os.pathsep.join((str(guard), os.environ["PYTHONPATH"]))
    control = module(project, "service_control")
    service = control.service_plan("environment", port=port, lease_root=project / "outputs/services" / run_id)
    service["argv"] = [ready["cpu_python"], str(env_root / "shop_env/pack_api.py")]
    lease = None
    old_handler = signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        lease = control.start_service(service, timeout=90)
        trainer = module(project, "train_grpo")
        cli = training_arguments(project, folder, plan, run_id, timeout, port, mode)
        previous = sys.argv
        try:
            sys.argv = [str(project / "scripts/train_grpo.py"), *cli]
            trainer.main()
        finally:
            sys.argv = previous
        expected_updates = int(cli[cli.index("--required-updates") + 1])
        result = {"status": "TWO_UPDATE_ENTRY_COMPLETED" if expected_updates == 2 else "TWENTY_UPDATE_ENTRY_COMPLETED", "run_id": run_id,
                  "required_optimizer_updates": expected_updates,
                  "checkpoint_reload": "NOT_RUN", "parameter_delta": "NOT_RUN", "rollout_sync": "NOT_RUN"}
        save(project / ("outputs/smoke/grpo-recovery" if mode == "smoke" else "outputs/pilots/grpo-recovery") / run_id / "entry-result.json", result)
        print(json.dumps(result))
    finally:
        if lease:
            control.stop_service(lease)
        signal.signal(signal.SIGTERM, old_handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "apply", "plan", "cpu", "smoke", "pilot"))
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, default=HERE)
    parser.add_argument("--environment-python", type=Path)
    parser.add_argument("--run-id", default="grpo-smoke-" + uuid4().hex[:10])
    parser.add_argument("--timeout-seconds", type=int, default=1500)
    parser.add_argument("--port", type=int, default=5700)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.timeout_seconds <= 0 or args.timeout_seconds > (3600 if args.action == "pilot" else 1800):
        parser.error("wall-clock bound must be positive and at most 1800s for smoke or 3600s for pilot")
    if not args.run_id or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for ch in args.run_id):
        parser.error("run ID must be a simple unique name")
    project, folder = args.project.resolve(), args.bundle.resolve()
    plan = read(folder / "plan.json")
    verify_payload(folder, plan)
    if args.action == "verify":
        print("PAYLOAD_VERIFIED; SERVER/GPU NOT_RUN")
    elif args.action == "apply":
        print(apply_updates(project, folder, plan))
    elif args.action in {"plan", "smoke", "pilot"} and not args.execute:
        print(json.dumps({"status": "PLANNED", "model": plan["model"], "argv": training_arguments(project, folder, plan, args.run_id, args.timeout_seconds, args.port, "pilot" if args.action == "pilot" else "smoke"),
                          "data": plan["data_counts"], "gpu": "NOT_RUN",
                          "execution_prerequisites": {"server_cpu_preparation": "PRESENT_RECHECK_REQUIRED" if (folder / "cpu-ready.json").is_file() else "NOT_RUN",
                                                       "selected_model_directory": "PRESENT_RECHECK_REQUIRED" if Path(plan["model"]["model_path"]).is_dir() else "MISSING",
                                                       "runtime_gpu_validation": "NOT_RUN"}}, ensure_ascii=False, indent=2))
    elif args.action == "cpu":
        cpu_python = args.environment_python or project / "environments/ShopSimulator/.venv-shopsim/bin/python"
        if not cpu_python.is_file():
            raise SystemExit("BLOCKED: existing isolated simulator Python missing. Prepare/audit CPU dependencies in no-card mode; do not reinstall the GPU environment.")
        cpu_prepare(project, folder, plan, cpu_python)
    elif args.action in {"smoke", "pilot"}:
        if not sys.platform.startswith("linux"):
            raise SystemExit("GPU execution requires the reviewed Linux environment")
        smoke(project, folder, plan, args.run_id, args.timeout_seconds, args.port, args.action)
    else:
        parser.error("plan never executes; use smoke --execute only after CPU preparation and GPU authorization")


if __name__ == "__main__":
    main()
