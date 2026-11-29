"""Exercise the production registry initializer and all frozen instruction bindings on CPU."""
import argparse
import json
import logging
import os
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--assets", type=Path, required=True)
    a = p.parse_args()
    project, data, assets = a.project.resolve(), a.data.resolve(), a.assets.resolve()
    env_root = project / "environments/ShopSimulator/shop_env"
    sys.path[:0] = [str(project / "src"), str(env_root), str(env_root / "shop_env")]
    os.environ.update(SHOPSIM_PRODUCT_FILE=str(assets / "products.json"), SHOP_SEARCH_INDEX=str(assets / "products.sqlite3"),
                      SHOP_ENV_CONFIG=str(env_root / "configs/environment.json"), SHOPSIM_ENV_SLOTS="2",
                      SHOPPING_TASK_REGISTRY=str(data / "task-registry.json"), SHOP_MAX_STEPS="35")
    from shopping_grpo.environment.approved_tasks import digest
    from shopping_grpo.environment.actions import action_reject_reason
    from shopping_grpo.environment.observation import render_json_observation
    from shopping_grpo.environment.tools import tool_call_to_action
    import pack_api as api
    api.initialize_environments()
    logging.getLogger().setLevel(logging.WARNING)
    server = api.envs[0].server
    ordinary = json.loads((data / "ordinary-instructions.json").read_text(encoding="utf-8"))
    for r in ordinary:
        actual = server.goals[r["task_id"]]["instruction_text"].removeprefix("Instruction: ").strip()
        if actual != r["instruction"]:
            raise ValueError(f"ordinary source/reset instruction mismatch: {r['task_id']}")
    registry = json.loads((data / "task-registry.json").read_text(encoding="utf-8"))
    tasks = {t["task_id"]: t for t in registry["tasks"]}
    witnesses = json.loads((data / "smoke-witnesses.private.json").read_text(encoding="utf-8"))
    for witness in witnesses:
        with api.app.test_client() as client:
            reset = client.post("/api/shop_agent", json={"action": "reset", "idx": witness["task_id"], "include_trace_target": True}).get_json()["result"]
            slot = reset["env_idx"]
            try:
                if reset.get("task_registry_sha256") != digest(data / "task-registry.json") or "goal_options" in reset or "_trace_target" in reset:
                    raise ValueError("approved reset leaked private target or returned another registry")
                if reset["instruction"].removeprefix("Instruction: ").strip() != tasks[witness["task_id"]]["instruction"]:
                    raise ValueError("approved public instruction mismatch")
                obs = render_json_observation(reset["observation_state"])
                for name, parameters in witness["actions"]:
                    reason = action_reject_reason(name, parameters, obs)
                    if reason:
                        raise ValueError("frozen legal path rejected: " + reason)
                    result = client.post("/api/shop_agent", json={"action": "interact", "env_idx": slot,
                                        "response": tool_call_to_action(name, parameters)}).get_json()["result"]
                    if result.get("error"):
                        raise ValueError(result["error"])
                    obs = render_json_observation(result["observation_state"])
                expected = "verified_stop" if tasks[witness["task_id"]]["cell"] == "neither" else "approved_purchase"
                if not result.get("done") or result["training_reward_detail"]["kind"] != expected:
                    raise ValueError("frozen complete path does not reach expected task outcome")
            finally:
                client.post("/api/shop_agent", json={"action": "release_one", "env_idx": slot})
    if len(api.slot_pool.free_slots()) != 2 or len(server.goals) != registry["native_task_count"] + len(registry["tasks"]):
        raise ValueError("slot leak or registry was appended more than once")
    print(json.dumps({"status": "CPU_ENVIRONMENT_PASSED", "ordinary_instruction_bindings": len(ordinary),
                      "smoke_witnesses": len(witnesses), "registry_sha256": digest(data / "task-registry.json"),
                      "model": "NOT_RUN", "gpu": "NOT_RUN"}))


if __name__ == "__main__":
    main()
