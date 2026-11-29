"""Exercise the actual CPU HTTP service, scripted complete paths and owned-process cleanup."""
import argparse
import glob
import importlib.util
import json
import os
from pathlib import Path
import sys
import time


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def execute(project, folder, port):
    if glob.glob("/dev/nvidia[0-9]*"):
        raise ValueError("live CPU HTTP check requires no-card mode")
    ready = read(folder / "cpu-ready.json")
    loader = importlib.util.spec_from_file_location("checked_launch", folder / "launch.py")
    launch = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(launch)
    launch.verify_payload(folder, read(folder / "plan.json"))
    launch.frozen_sources(project, read(folder / "plan.json"))
    if ready["plan_sha256"] != launch.sha(folder / "plan.json"):
        raise ValueError("CPU readiness refers to another deployment revision")
    control = launch.module(project, "service_control")
    runs = launch.module(project, "run_control")
    from shopping_grpo.environment.client import ShopAgentEnv
    from shopping_grpo.environment.actions import action_reject_reason
    from shopping_grpo.environment.tools import tool_call_to_action
    from shopping_grpo.environment.observation import render_json_observation
    from shopping_grpo.environment.approved_tasks import validate_reward
    record = runs.RunRecord(stage="grpo-live-http", output_root=project / "outputs/grpo-preparation",
                            validation_level="REAL_HTTP_SCRIPTED_ACTOR", synthetic=True,
                            config={"model": "NONE", "gpu": "NOT_RUN", "bundle_plan_sha256": launch.sha(folder / "plan.json"),
                                    "port": port, "service_slots": 8})
    record.transition("RUNNING")
    service = control.service_plan("environment", port=port, lease_root=record.directory / "services")
    service["argv"] = [ready["cpu_python"], str(project / "environments/ShopSimulator/shop_env/shop_env/pack_api.py")]
    env = launch.environment_variables(project, folder, ready)
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.update(NO_PROXY="localhost,127.0.0.1", no_proxy="localhost,127.0.0.1")
    lease, rows, failure, restarted, service_pids = None, [], None, False, []
    try:
        lease = control.start_service(service, timeout=90, extra_environment=env)
        service_pids.append(lease["pid"])
        tasks = {t["task_id"]: t for t in read(folder / "data/task-registry.json")["tasks"]}
        witnesses = read(folder / "data/smoke-witnesses.private.json")
        expected_sha = launch.sha(folder / "data/task-registry.json")
        for witness in witnesses:
            client = ShopAgentEnv(base_url=f"http://127.0.0.1:{port}", timeout=45)
            client.include_trace_target = True
            timings = []
            try:
                reset = client.reset(witness["task_id"])
                task = tasks[witness["task_id"]]
                assert reset["task_registry_sha256"] == expected_sha
                assert "goal_options" not in reset and "_trace_target" not in reset
                assert reset["instruction"].removeprefix("Instruction: ").strip() == task["instruction"]
                observation = render_json_observation(reset["observation_state"])
                for name, parameters in witness["actions"]:
                    reason = action_reject_reason(name, parameters, observation)
                    if reason:
                        raise ValueError("scripted action guard rejected: " + reason)
                    started = time.monotonic()
                    result = client.step(tool_call_to_action(name, parameters))
                    timings.append({"tool": name, "seconds": time.monotonic() - started, "status": "OK"})
                    observation = render_json_observation(result["observation_state"])
                detail = validate_reward(result["training_reward_detail"], reset["task_contract"])
                expected = "verified_stop" if task["cell"] == "neither" else "approved_purchase"
                if not result.get("done") or detail["kind"] != expected:
                    raise ValueError("scripted HTTP task did not reach the contracted outcome")
                rows.append({"task_id": witness["task_id"], "case_id": witness["case_id"], "outcome": detail["kind"],
                             "native_type": result["reward_detail"]["reward_type"], "requests": timings})
            finally:
                client.release()
        # Both checks inspect source/config metadata; neither imports an engine.
        runtime = launch.module(project, "check_grpo_runtime")
        runtime.validate_transformers_revision()
        os.environ.update(SHOPPING_ENV_MANIFEST=str(folder / "environment.json"), SHOPPING_TOOL_CONFIG=str(folder / "data/tools.json"))
        runtime.validate_environment_contract()
        control.stop_service(lease)
        lease = None
        if not control.port_free("127.0.0.1", port):
            raise ValueError("closed service port is not reusable")
        lease = control.start_service(service, timeout=90, extra_environment=env)
        service_pids.append(lease["pid"])
        with ShopAgentEnv(base_url=f"http://127.0.0.1:{port}", timeout=45) as probe:
            reset = probe.reset(witnesses[0]["task_id"])
            if reset["task_registry_sha256"] != expected_sha:
                raise ValueError("restarted service returned another registry")
        restarted = True
    except BaseException as exc:
        failure = repr(exc)
        raise
    finally:
        if lease:
            control.stop_service(lease)
        cleanup = control.port_free("127.0.0.1", port)
        if not cleanup and failure is None:
            failure = "owned service port did not become reusable"
        report = {"status": "HTTP_CHECKS_PASSED" if failure is None and cleanup and restarted and len(rows) == 6 else "FAILED",
                  "tasks": rows, "completed": len(rows), "port_released": cleanup,
                  "service_pids": service_pids, "same_port_restart": restarted, "failure": failure,
                  "model": "NOT_RUN", "gpu": "NOT_RUN", "training": "NOT_RUN"}
        destination = record.directory / "http-report.json"
        destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        record.artifact("report", destination)
        log = Path(service["lease"]).with_suffix(".log")
        if log.is_file():
            record.artifact("service_log", log)
        record.transition("SUCCEEDED" if report["status"] == "HTTP_CHECKS_PASSED" else "FAILED", failure=failure)
    if report["status"] != "HTTP_CHECKS_PASSED":
        raise ValueError("live HTTP acceptance incomplete")
    print(json.dumps({"status": report["status"], "completed": len(rows), "port_released": cleanup,
                      "run": str(record.directory), "training": "NOT_RUN"}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--port", type=int, default=5713)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if not a.execute:
        print(json.dumps({"status": "PLANNED", "scope": "CPU HTTP/scripted actor only", "training": "NOT_RUN"}))
        return
    execute(a.project.resolve(), a.bundle.resolve(), a.port)


if __name__ == "__main__":
    main()
