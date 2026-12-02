"""Self-closing remote GPU pipeline for V10 GiGPO: preflight -> 2-step smoke -> 40-step pilot
-> official export + ChatV5 -> Blind-60 + Final-200 -> evidence packaging -> shutdown.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile
import time


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def run_monitored(argv, phase, seconds, *, env, cwd, control, result, save, read, watch_paths_fn, output_dir=None):
    result["phase"] = phase
    result["phase_started_unix"] = time.time()
    save(control / "progress.json", result)
    with (control / f"{phase}.log").open("wb") as log:
        process = subprocess.Popen(
            ["timeout", "--signal=TERM", "--kill-after=20s", f"{seconds}s", *argv],
            env=env,
            cwd=cwd,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    signature = None
    changed = time.time()
    try:
        while process.poll() is None:
            current = watch_paths_fn()
            if current != signature:
                signature, changed = current, time.time()
            free = shutil.disk_usage(cwd).free
            if time.time() - changed >= 900:
                raise TimeoutError(f"900 seconds without {phase} progress")
            if free < 2 * 1024**3:
                raise RuntimeError("disk below 2 GiB reserve")
            if output_dir is not None:
                for meta in (cwd / "outputs/runs").glob("*/run.json"):
                    try:
                        record = read(meta)
                        if record.get("config", {}).get("output") != str(output_dir):
                            continue
                        logpath = meta.parent / "verl-train.log"
                        if logpath.exists():
                            with logpath.open("rb") as stream:
                                stream.seek(max(0, logpath.stat().st_size - 24000))
                                tail = stream.read().lower()
                            if b"cuda out of memory" in tail or b"outofmemoryerror" in tail:
                                raise RuntimeError("CUDA OOM reported in verl-train.log")
                    except (OSError, ValueError):
                        continue
            time.sleep(5)
        if process.returncode:
            raise RuntimeError(f"{phase} exited with code {process.returncode}")
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stamp", default=utc_stamp())
    parser.add_argument("--minutes", type=int, default=180)
    parser.add_argument("--bundle", type=Path, default=Path("/root/autodl-tmp/grpo-recovery-v9-native-price-filter"))
    parser.add_argument(
        "--smoke-proof",
        type=Path,
        default=None,
        help="reuse an already verified V10 GiGPO smoke v9-run.json instead of re-running 2-step smoke",
    )
    args = parser.parse_args()

    # Prevent duplicate concurrent driver launches from colliding on port 5700 or shutting each other down.
    lock_handle = Path("/tmp/v10-gigpo-pipeline.lock").open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise SystemExit("another V10 GiGPO pipeline instance is already running; refusing duplicate launch") from exc
    lock_handle.write(f"{os.getpid()} {args.stamp}\n")
    lock_handle.flush()

    project = Path("/root/autodl-tmp/shopping-agent")
    bundle = args.bundle.resolve()
    tools = Path("/root/autodl-tmp/v9-pilot40-tools")
    blind_data = Path("/root/autodl-tmp/p0-blind-eval")
    sft_source = project / "outputs/audit/p0-blind-eval-20261130T143143Z"

    stamp = args.stamp
    smoke_id = f"v10-gigpo-smoke-{stamp}"
    pilot_id = f"v10-gigpo-pilot40-{stamp}"
    smoke_session = project / "outputs/audit" / smoke_id
    pilot_session = project / "outputs/audit" / pilot_id
    control = project / "outputs/audit" / f"{pilot_id}-control"
    smoke_output = project / "outputs/pilots/grpo-recovery" / smoke_id
    pilot_output = project / "outputs/pilots/grpo-recovery" / pilot_id

    sys.path[:0] = [str(tools), str(bundle)]
    from gpu_session_guard import process_identity, shutdown
    from launch import read, save, sha
    from quota_session_guard import register

    if read(bundle / "plan.json")["sampling_ablation"].get("price_unverifiable_policy") != "native_v3_invalid_drops_uid_before_contract":
        raise ValueError("this pipeline requires the bundle built by build_v9_bundle.py with the native-price filter")

    base_env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            (str(tools), str(bundle), str(bundle / "eval_workspace/experiments/grpo_recovery"))
        ),
        PYTHONUTF8="1",
        PYTHONIOENCODING="utf-8",
        PYTHONUNBUFFERED="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        UV_OFFLINE="1",
    )

    if args.smoke_proof is not None:
        smoke_proof_path = args.smoke_proof.resolve()
        smoke_session = smoke_proof_path.parent
        smoke_id = read(smoke_proof_path)["run_id"]
        smoke_output = project / "outputs/pilots/grpo-recovery" / smoke_id
    else:
        smoke_proof_path = smoke_session / "v9-run.json"
    subprocess.run(
        [
            sys.executable,
            str(bundle / "quota_session_guard.py"),
            "--project",
            str(project),
            "--bundle",
            str(bundle),
            "--control",
            str(control),
            "--minutes",
            str(args.minutes),
            "--execute",
        ],
        check=True,
        env=base_env,
        cwd=project,
    )
    register(control, bundle)

    result = {
        "status": "RUNNING",
        "arm_preset": "v10_gigpo",
        "stamp": stamp,
        "smoke_id": smoke_id,
        "pilot_id": pilot_id,
        "smoke_session": str(smoke_session),
        "pilot_session": str(pilot_session),
        "control": str(control),
        "started_unix": time.time(),
    }
    save(control / "progress.json", result)

    def watch_training(output_dir: Path, session_dir: Path):
        def _probe():
            items = []
            for p in (
                output_dir / "training_diagnostics.jsonl",
                session_dir / "gigpo-diagnostics.jsonl",
                session_dir / "v9-run.json",
            ):
                if p.exists():
                    st = p.stat()
                    items.append((p.name, st.st_size, st.st_mtime_ns))
            return items
        return _probe

    def watch_dir_jsons(*roots: Path):
        def _probe():
            items = []
            for root in roots:
                if root.exists():
                    for p in root.rglob("*.json"):
                        try:
                            st = p.stat()
                            items.append((str(p), st.st_size, st.st_mtime_ns))
                        except OSError:
                            pass
            return sorted(items)
        return _probe

    try:
        # Stage 0: Hook import self-check in isolated subprocess.
        hook_env = dict(
            base_env,
            PYTHONPATH=os.pathsep.join(
                (str(bundle), str(tools), str(project / "src"), "/root/autodl-tmp/cv2guard")
            ),
            SHOPPING_GIGPO_ENABLE="true",
            SHOPPING_SMOKE_PROBE_DIR=str(control / "hook-selftest-probe"),
        )
        subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import v10_gigpo_hook, verl.trainer.ppo.ray_trainer as rt; "
                    "from shopping_grpo.training.grpo.adapter.agent_loop import ShoppingToolAgentLoop; "
                    "v10_gigpo_hook.install(); "
                    "assert getattr(rt.compute_advantage, '_shopping_gigpo_wrapped', False); "
                    "assert getattr(ShoppingToolAgentLoop._handle_generating_state, '_shopping_gigpo_wrapped', False); "
                    "assert getattr(ShoppingToolAgentLoop.run, '_shopping_gigpo_wrapped', False); "
                    "print('V10_HOOK_SELFTEST_OK')"
                ),
            ],
            check=True,
            env=hook_env,
            cwd=project,
            timeout=90,
        )

        # Stage 1: Verify existing V10 GiGPO smoke proof or run fresh 2-step GPU smoke.
        if args.smoke_proof is not None:
            smoke_proof = read(smoke_proof_path)
            if (
                smoke_proof.get("status") != "REAL_V9_SMOKE_VERIFIED"
                or smoke_proof.get("arm_preset") != "v10_gigpo"
                or (smoke_proof.get("gigpo") or {}).get("status") != "GIGPO_STEP_ADVANTAGE_VERIFIED"
            ):
                raise RuntimeError(f"provided --smoke-proof is not a verified V10 GiGPO smoke: {smoke_proof_path}")
            result["smoke_gigpo"] = smoke_proof["gigpo"]
            result["smoke_reused"] = str(smoke_proof_path)
            save(control / "progress.json", result)
        else:
            run_monitored(
                [
                    sys.executable,
                    "-u",
                    str(bundle / "v9_ablation.py"),
                    "run",
                    "--project",
                    str(project),
                    "--bundle",
                    str(bundle),
                    "--mode",
                    "smoke",
                    "--arm-preset",
                    "v10_gigpo",
                    "--run-id",
                    smoke_id,
                    "--session",
                    str(smoke_session),
                    "--control",
                    str(control),
                    "--timeout-seconds",
                    "1500",
                    "--execute",
                ],
                "smoke",
                1620,
                env=base_env,
                cwd=project,
                control=control,
                result=result,
                save=save,
                read=read,
                watch_paths_fn=watch_training(smoke_output, smoke_session),
                output_dir=smoke_output,
            )
            smoke_proof = read(smoke_proof_path)
            if smoke_proof.get("status") != "REAL_V9_SMOKE_VERIFIED":
                raise RuntimeError(f"smoke status invalid: {smoke_proof.get('status')}")
            if (smoke_proof.get("gigpo") or {}).get("status") != "GIGPO_STEP_ADVANTAGE_VERIFIED":
                raise RuntimeError(f"smoke GiGPO proof invalid: {smoke_proof.get('gigpo')}")
            result["smoke_gigpo"] = smoke_proof["gigpo"]
            save(control / "progress.json", result)

            # Immediately release temporary 11 GB global_step_2 smoke checkpoint to preserve 37 GiB headroom.
            smoke_ckpt = smoke_output / "global_step_2"
            if smoke_ckpt.exists():
                shutil.rmtree(smoke_ckpt)

        # Stage 2: 40-step V10 GiGPO Pilot.
        run_monitored(
            [
                sys.executable,
                "-u",
                str(bundle / "v9_ablation.py"),
                "run",
                "--project",
                str(project),
                "--bundle",
                str(bundle),
                "--mode",
                "pilot",
                "--arm-preset",
                "v10_gigpo",
                "--run-id",
                pilot_id,
                "--session",
                str(pilot_session),
                "--control",
                str(control),
                "--smoke-proof",
                str(smoke_proof_path),
                "--timeout-seconds",
                "5400",
                "--execute",
            ],
            "train",
            5580,
            env=base_env,
            cwd=project,
            control=control,
            result=result,
            save=save,
            read=read,
            watch_paths_fn=watch_training(pilot_output, pilot_session),
            output_dir=pilot_output,
        )
        pilot_proof = read(pilot_session / "v9-run.json")
        result["pilot_gigpo"] = pilot_proof.get("gigpo")
        result["pilot_quota"] = pilot_proof.get("quota")
        save(control / "progress.json", result)

        # Stage 3: Official Export + Strict 568-Tensor LoRA Reload + Frozen ChatV5 3-Panel Eval.
        run_monitored(
            [
                sys.executable,
                "-u",
                str(tools / "finish_pilot_session.py"),
                "--project",
                str(project),
                "--bundle",
                str(bundle),
                "--eval-bundle",
                str(bundle),
                "--session",
                str(pilot_session),
                "--control",
                str(control),
                "--run-id",
                pilot_id,
                "--training-proof",
                str(pilot_session / "v9-run.json"),
                "--execute",
            ],
            "postprocess",
            1800,
            env=base_env,
            cwd=project,
            control=control,
            result=result,
            save=save,
            read=read,
            watch_paths_fn=watch_dir_jsons(pilot_session / "evaluation-chat-v5", pilot_session),
        )

        # Stage 4: Full Independent P0 Eval (Blind-60 home + checkout + Final-200 home).
        destination = pilot_session / "p0-evaluation"
        for panel in ("blind60-home", "blind60-checkout", "final200-home"):
            parent = destination / panel
            parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(sft_source / panel / "sft", parent / "sft")
            for path in (parent / "sft").glob("*.json"):
                row = read(path)
                if row["arm"] != "sft" or row["synthetic"] is not False:
                    raise RuntimeError(f"invalid frozen SFT row: {path}")
                if sha(path.with_name(path.stem + ".trace.json.gz")) != row["trace_sha256"]:
                    raise RuntimeError(f"SFT trace sha mismatch: {path}")

        eval_ep = bundle / "eval_workspace/experiments/grpo_recovery"
        if sha(blind_data / "data/manifest.json") != "73fad4032d7479627ad47bfcbd949747f2258ed1226b8fd9c3cd149eaee2361b":
            raise RuntimeError("Blind-60 manifest checksum mismatch")
        eval_env = dict(base_env)
        eval_env["PYTHONPATH"] = os.pathsep.join(
            (
                str(pilot_session / "pilot40-receipt-runtime"),
                str(tools),
                str(eval_ep),
                "/root/autodl-tmp/cv2guard",
                str(project / "src"),
                str(project / "environments/ShopSimulator/shop_env"),
            )
        )
        receipt = pilot_session / "grpo40-model-receipt.json"
        loaded = pilot_session / "p0-v10-loaded.json"
        service_argv = [
            sys.executable,
            "-P",
            str(eval_ep / "hf_eval_service.py"),
            "--receipt",
            str(receipt),
            "--port",
            "18122",
            "--load-receipt",
            str(loaded),
            "--execute",
        ]
        with (control / "p0-service.log").open("wb") as log:
            service = subprocess.Popen(
                service_argv,
                env=eval_env,
                cwd=project,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        jobs = read(control / "owned-jobs.json")
        jobs[str(service.pid)] = process_identity(service.pid)
        save(control / "owned-jobs.json", jobs)
        try:
            until = time.time() + 240
            while not loaded.exists():
                if service.poll() is not None:
                    raise RuntimeError("V10 p0 hf_eval_service failed during adapter load")
                if time.time() > until:
                    raise TimeoutError("V10 p0 hf_eval_service startup timeout")
                time.sleep(2)
            identity = read(loaded)
            if (
                not identity.get("adapter_applied")
                or identity.get("verified_adapter_tensors") != 568
                or identity.get("adapter_weight_sha256") != read(receipt)["adapter"]["weight_sha256"]
            ):
                raise RuntimeError(f"V10 adapter identity mismatch: {identity}")
            run_monitored(
                [
                    read(bundle / "cpu-ready.json")["cpu_python"],
                    "-P",
                    str(blind_data / "run_p0_eval.py"),
                    "run",
                    "--execute",
                    "--workspace",
                    str(bundle / "eval_workspace"),
                    "--blind-dir",
                    str(blind_data / "data"),
                    "--chatv5-protocol",
                    str(eval_ep / "evaluation/protocol.json"),
                    "--assets",
                    str(project / "outputs/derived/grpo-recovery-assets"),
                    "--output",
                    str(destination),
                    "--arm",
                    "grpo",
                    "--receipt",
                    str(receipt),
                    "--port",
                    "18122",
                    "--panel",
                    "blind60-home",
                    "--panel",
                    "blind60-checkout",
                    "--panel",
                    "final200-home",
                    "--minutes",
                    "55",
                ],
                "p0_eval",
                3450,
                env=eval_env,
                cwd=project,
                control=control,
                result=result,
                save=save,
                read=read,
                watch_paths_fn=watch_dir_jsons(destination),
            )
            p0_summary = read(destination / "p0-summary.json")
            for panel, denom in (("blind60-home", 60), ("blind60-checkout", 60), ("final200-home", 200)):
                arm_stats = p0_summary["panels"][panel]["arms"]["grpo"]
                if arm_stats["completed_records"] != denom or arm_stats["missing"] != 0:
                    raise RuntimeError(f"incomplete {panel}: {arm_stats}")
        finally:
            if service.poll() is None:
                service.terminate()
                try:
                    service.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    service.kill()

        result["status"] = "V10_GIGPO40_CHATV5_BLIND60_FINAL200_EVALUATED"
    except BaseException as exc:
        result.update(status="FAILED", error=repr(exc))

    result["ended_unix"] = time.time()
    result["wall_minutes"] = round((result["ended_unix"] - result["started_unix"]) / 60.0, 2)
    save(control / "progress.json", result)

    # Package small evidence + portable LoRA adapter cleanly.
    files = {}
    for prefix, root in (("smoke_session", smoke_session), ("session", pilot_session), ("control", control)):
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.is_file() and not p.is_symlink() and p.suffix in {
                ".json", ".jsonl", ".log", ".txt", ".yaml", ".py", ".gz", ".csv", ".md"
            }:
                if p.name in {"small-evidence.tar.gz", "pilot40-adapter.tar.gz"}:
                    continue
                files[f"{prefix}/{p.relative_to(root).as_posix()}"] = p
    for prefix, out_dir in (("smoke_training", smoke_output), ("training", pilot_output)):
        for name in ("training_diagnostics.jsonl", "entry-result.json", "latest_checkpointed_iteration.txt"):
            p = out_dir / name
            if p.exists():
                files[f"{prefix}/{name}"] = p
    for meta in (project / "outputs/runs").glob("*/run.json"):
        try:
            out_val = read(meta).get("config", {}).get("output")
            if out_val in {str(smoke_output), str(pilot_output)}:
                for p in meta.parent.rglob("*"):
                    if p.is_file():
                        files[f"native/{meta.parent.name}/{p.relative_to(meta.parent).as_posix()}"] = p
        except (OSError, ValueError):
            pass

    inventory = [
        {"path": p.relative_to(pilot_output).as_posix(), "bytes": p.stat().st_size}
        for p in pilot_output.glob("global_step_40/**/*")
        if p.is_file()
    ]
    save(control / "checkpoint-files.json", inventory)
    files["checkpoint-files.json"] = control / "checkpoint-files.json"
    manifest = {name: {"sha256": sha(path), "bytes": path.stat().st_size} for name, path in sorted(files.items())}
    save(control / "files-sha256.json", manifest)
    files["files-sha256.json"] = control / "files-sha256.json"

    evidence = control / "small-evidence.tar.gz"
    with tarfile.open(evidence, "w:gz") as tar:
        for name, p in sorted(files.items()):
            tar.add(p, arcname=name, recursive=False)
    result["evidence"] = {"path": str(evidence), "sha256": sha(evidence), "bytes": evidence.stat().st_size}

    adapter = pilot_output / "exported/lora_adapter"
    if (adapter / "adapter_model.safetensors").exists():
        archive = control / "pilot40-adapter.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(adapter, arcname="adapter")
        result["adapter"] = {"path": str(archive), "sha256": sha(archive), "bytes": archive.stat().st_size}

    result["free_bytes"] = shutil.disk_usage(project).free
    save(control / "completion.json", result)

    # Wait up to 10 minutes on success (or 120s on failure) for local download handshake, then shut down automatically.
    wait_window = 600 if result.get("status") != "FAILED" else 120
    deadline = read(control / "session.json")["hard_deadline_unix"] - 20
    until = min(time.time() + wait_window, deadline)
    while time.time() < until:
        if (control / "download-verified.json").exists():
            break
        time.sleep(5)
    try:
        shutdown(control, "V10 GiGPO pipeline finished or failed; evidence closeout completed")
    except BaseException:
        pass
    subprocess.run(["/sbin/shutdown", "-h", "now"], check=False)


if __name__ == "__main__":
    main()
