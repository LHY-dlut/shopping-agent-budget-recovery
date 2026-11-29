"""One authorized two-update GRPO attempt with bounded lifetime and sampled diagnostics."""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time


def write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--session", type=Path, required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--work-deadline", type=float, required=True)
    p.add_argument("--rollouts-per-prompt", type=int, choices=(2, 4), default=2)
    p.add_argument("--temperature", type=float, default=.7)
    p.add_argument("--max-epochs", type=int, choices=(1, 3, 5), default=1)
    a = p.parse_args()
    if not .7 <= a.temperature <= 1.1:
        p.error("smoke temperature must be in [.7,1.1]")
    project, bundle, session = a.project.resolve(), a.bundle.resolve(), a.session.resolve()
    loader = importlib.util.spec_from_file_location("gpu_launch", bundle / "launch.py")
    launch = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(launch)
    plan = launch.read(bundle / "plan.json")
    launch.verify_payload(bundle, plan)
    launch.frozen_sources(project, plan)
    ready = launch.read(bundle / "cpu-ready.json")
    if ready["plan_sha256"] != launch.sha(bundle / "plan.json") or ready["index_sha256"] != launch.sha(Path(ready["assets"]) / "products.sqlite3"):
        raise ValueError("CPU readiness is stale")
    guard = Path("/root/autodl-tmp/cv2guard")
    if launch.sha(guard / "sitecustomize.py") != ready["cv2_guard_sha256"]:
        raise ValueError("cv2 guard fingerprint changed")
    os.environ.update(launch.environment_variables(project, bundle, ready))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_USE_FLASHINFER_SAMPLER="0",
                      RAY_USAGE_STATS_ENABLED="0", RAY_TMPDIR=str(project.parent / ("rg-" + a.run_id[-8:])),
                      NO_PROXY="localhost,127.0.0.1", no_proxy="localhost,127.0.0.1", PYTHONUNBUFFERED="1")
    os.environ["PYTHONPATH"] = os.pathsep.join((str(session), str(guard), os.environ["PYTHONPATH"]))
    probe_dir = session / "optimizer-probe"
    os.environ["SHOPPING_SMOKE_PROBE_DIR"] = str(probe_dir)
    overrides = ["ray_kwargs.ray_init.runtime_env.worker_process_setup_hook=grpo_smoke_probe.install",
                 "++ray_kwargs.ray_init.runtime_env.env_vars.SHOPPING_SMOKE_PROBE_DIR=" + json.dumps(str(probe_dir)),
                 "++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=" + json.dumps(os.environ["PYTHONPATH"]),
                 "actor_rollout_ref.rollout.n=" + str(a.rollouts_per_prompt),
                 "actor_rollout_ref.rollout.temperature=" + str(a.temperature),
                 "trainer.total_epochs=" + str(a.max_epochs)]
    trainer = launch.module(project, "train_grpo")
    cli = launch.training_arguments(project, bundle, plan, a.run_id, 1500, 5700) + ["--", *overrides]
    args = trainer.parse_args(cli)
    command, environment, blockers = trainer.plan_command(args)
    if not blockers:
        # veRL 0.8 passes runtime_env through to_container(resolve=False).
        # Resolve its env values at the launch boundary so workers receive
        # literals rather than recursive oc.env expressions.
        os.environ.update(environment)
        composer = launch.module(project, "check_grpo_config")
        from omegaconf import OmegaConf
        resolved = composer.compose_training_config(command[5:])
        worker_environment = OmegaConf.to_container(resolved.ray_kwargs.ray_init.runtime_env.env_vars, resolve=True)
        if any("${" in str(value) for value in worker_environment.values()):
            raise ValueError("worker environment still has unresolved expressions")
        write(session / "resolved-worker-environment.json", worker_environment)
        cli.extend("++ray_kwargs.ray_init.runtime_env.env_vars." + key + "=" + json.dumps(str(value))
                   for key, value in worker_environment.items())
        args = trainer.parse_args(cli)
        command, environment, blockers = trainer.plan_command(args)
    write(session / "planned.json", {"command": command, "blockers": blockers, "run_id": a.run_id,
                                    "model": plan["model"], "seed_data": 42, "total_optimizer_updates": 2,
                                    "sampling_probe": "AdamW samples only; no optimizer-math change"})
    if blockers:
        raise RuntimeError("execution blocked: " + json.dumps(blockers))
    control = launch.module(project, "service_control")
    service = control.service_plan("environment", port=5700, lease_root=project / "outputs/services" / a.run_id)
    service["argv"] = [ready["cpu_python"], str(project / "environments/ShopSimulator/shop_env/shop_env/pack_api.py")]
    stop = threading.Event()
    def sample():
        with (session / "device.jsonl").open("a") as f:
            while not stop.is_set():
                try:
                    q = subprocess.run(["nvidia-smi", "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"], capture_output=True, text=True, timeout=5)
                    f.write(json.dumps({"unix_time": time.time(), "code": q.returncode, "device": q.stdout.strip()}) + "\n")
                    f.flush()
                except Exception as e:
                    f.write(json.dumps({"sampling_error": repr(e)}) + "\n")
                stop.wait(5)
    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    def cancel(*_):
        raise KeyboardInterrupt("bounded GPU session deadline/cancellation")
    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGALRM, cancel)
    signal.setitimer(signal.ITIMER_REAL, max(1, a.work_deadline - time.time()))
    lease = None
    failure, exit_code = None, 1
    try:
        lease = control.start_service(service, timeout=90)
        write(session / "environment-service.json", lease)
        previous = sys.argv
        try:
            sys.argv = [str(project / "scripts/train_grpo.py"), *cli]
            trainer.main()
        finally:
            sys.argv = previous
        exit_code = 0
    except BaseException as exc:
        failure = repr(exc)
        import traceback
        traceback.print_exc()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if lease:
            try:
                control.stop_service(lease)
            except Exception as exc:
                failure = (failure or "") + "; service cleanup: " + repr(exc)
                exit_code = 1
        stop.set()
        thread.join(timeout=7)
        write(session / "completion.json", {"exit_code": exit_code, "failure": failure,
                                           "completed_utc": datetime.now(timezone.utc).isoformat(),
                                           "run_id": a.run_id, "scope": "two-update smoke only",
                                           "checkpoint_reload": "NOT_RUN", "rollout_sync": "NOT_RUN"})
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
