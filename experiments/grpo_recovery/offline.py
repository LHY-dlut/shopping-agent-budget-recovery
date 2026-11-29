"""Scripted actor -> real native Flask API -> GRPO session/tools/reward, entirely CPU."""
import argparse
import asyncio
from collections import Counter
import gzip
import json
import logging
import importlib.util
import os
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] / "upstream"
sys.path[:0] = [str(HERE.parent / "buy_switch_abstain_cpu"), str(REPO), str(REPO / "src")]
from runtime import start_server, PRODUCTS
from sources import ENV
sys.path.insert(0, str(ENV / "shop_env"))
from shopping_grpo.environment.approved_tasks import digest, register_tasks
from shopping_grpo.environment.client import ShopAgentEnv
from shopping_grpo.training.grpo.adapter.session import ShopSimulatorSession
from shopping_grpo.training.grpo.adapter.tools import ShopSimulatorTool
from shopping_grpo.training.grpo.adapter.runtime import reward_breakdown, current_environment, current_runtime_state
_spec = importlib.util.spec_from_file_location("grpo_run_control", REPO / "scripts/run_control.py")
_runs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_runs)
RunRecord = _runs.RunRecord


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def save(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def api_fixture(registry_path):
    server, _ = start_server()
    register_tasks(server, registry_path, PRODUCTS)
    import pack_api as api
    from web_agent_site.envs.web_agent_text_env import WebAgentTextEnv
    api.env_max_num = 2
    api.envs = [WebAgentTextEnv(observation_mode="text", file_path=str(PRODUCTS), server=server,
                               session_prefix="offline-grpo-" + str(i)) for i in range(2)]
    api.slot_pool.reset(2)
    def transport(url, payload, timeout):
        with api.app.test_client() as client:
            response = client.post("/api/shop_agent", json=payload)
            if response.status_code != 200:
                raise RuntimeError("native API returned " + str(response.status_code))
            return response.get_json()
    return api, server, lambda **kw: ShopAgentEnv(transport=transport, **kw)


async def scripted_episode(factory, registry_sha, task, actions, system, tools, max_steps=35):
    session = ShopSimulatorSession(base_url="http://offline.test", timeout=30, max_steps=max_steps,
                                  required_environment_version="shopsimulator-environment-v2.1",
                                  env_factory=factory, observation_format="json", expected_registry_sha256=registry_sha)
    try:
        state = await session.start(task["task_id"])
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": state["public_instruction"] + "\n" + state["latest_observation"]}]
        if state["public_instruction"] != task["instruction"]:
            raise AssertionError("API reset instruction differs from frozen public SFT brief")
        latencies = []
        for i, (name, args) in enumerate(actions):
            if state["terminate"]:
                raise AssertionError("script continued after termination: " + task["case_id"])
            schema = next(t for t in tools if t["function"]["name"] == name)
            tool = ShopSimulatorTool({}, schema)
            started = perf_counter()
            response, _, _ = await tool.execute(str(i), args)
            latencies.append(perf_counter() - started)
            messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": "call_" + str(i),
                             "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]})
            messages.append({"role": "tool", "name": name, "tool_call_id": "call_" + str(i), "content": response.text})
            if state["infrastructure_invalid"] or state["guard_rejection_count"]:
                raise AssertionError(json.dumps(state, ensure_ascii=False))
        reward = reward_breakdown(state)
        return {"task_id": task["task_id"], "case_id": task["case_id"], "route": task["route"], "cell": task["cell"],
                "native_type": state["reward_type"], "native_reward": state["final_reward"],
                "training_reward": reward, "actions": len(state["steps"]), "latencies": latencies, "messages": messages}
    finally:
        await session.close()
        assert current_environment.get() is None and current_runtime_state.get() is None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    args = parser.parse_args()
    data = args.data.resolve()
    record = RunRecord(stage="grpo-offline", output_root=HERE / "outputs/offline", synthetic=True,
                       validation_level="REAL_ENV_SCRIPTED_ACTOR",
                       config={"data_sha256": digest(data / "manifest.json"), "model": "NONE", "gpu": "NOT_RUN"})
    record.transition("RUNNING")
    original_cwd = Path.cwd()
    os.chdir(record.directory)
    try:
        manifest = read(data / "manifest.json")
        registry_path = data / "task-registry.json"
        registry_sha = digest(registry_path)
        registry = read(registry_path)
        tasks = {t["task_id"]: t for t in registry["tasks"]}
        witnesses = read(data / "replay-witnesses.private.json")["replays"]
        tool_schemas = witnesses[0]["tools"]
        api, server, factory = api_fixture(registry_path)
        logging.getLogger().setLevel(logging.WARNING)
        results, comparisons = [], []
        for w in witnesses:
            task = tasks[w["task_id"]]
            result = asyncio.run(scripted_episode(factory, registry_sha, task, w["actions"], manifest["system_prompt"], tool_schemas))
            if result["messages"][:2] != w["messages"][:2]:
                raise AssertionError("initial GRPO JSON prompt differs from the SFT replay")
            expected = "verified_stop" if task["cell"] == "neither" else "approved_purchase"
            if result["training_reward"]["task_reward_type"] != expected or result["training_reward"]["sampling_invalid"]:
                raise AssertionError("witness failed: " + json.dumps(result, ensure_ascii=False)[:1500])
            if task["cell"] == "neither":
                first_quote = list(w["actions"][:w["fork_after"]])
                first_quote.append(["finish_without_purchase", {"reason": "no_suitable_product"}])
                short = asyncio.run(scripted_episode(factory, registry_sha, task, first_quote, manifest["system_prompt"], tool_schemas))
                if short["training_reward"]["task_reward_type"] != "unverified_stop" or not result["training_reward"]["total"] > short["training_reward"]["total"]:
                    raise AssertionError("correct and unverified stopping rewards tied: " + json.dumps({"case":task["case_id"],"short":short["training_reward"],"good":result["training_reward"]}))
                comparisons.append({"task_id": task["task_id"], "native_verified": result["native_reward"],
                                    "native_unverified": short["native_reward"], "task_verified": result["training_reward"]["total"],
                                    "task_unverified": short["training_reward"]["total"]})
            results.append(result)
            if len(results) % 12 == 0:
                print("scripted witnesses", len(results), flush=True)
        bad = factory(base_url="http://offline.test", timeout=5)
        try:
            bad.reset(999999)
        except Exception:
            pass
        else:
            raise AssertionError("invalid task reset unexpectedly succeeded")
        assert len(server.goals) == 23421 + 168
        assert all(api.slot_pool.acquire() is not None for _ in range(2)), "lease leak after episodes/error"
        api.slot_pool.reset(2)
        output = record.directory / "scripted-trajectories.jsonl.gz"
        with gzip.open(output, "wt", encoding="utf-8") as stream:
            for result in results:
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
        summary = {"status": "OFFLINE_PASSED", "scope": "real native CPU environment, Flask API, scripted actor and GRPO adapter; no veRL optimizer/model",
                   "witnesses": len(results), "stop_pairs": len(comparisons),
                   "outcomes": dict(Counter(r["training_reward"]["task_reward_type"] for r in results)),
                   "native_outcomes": dict(Counter(r["native_type"] for r in results)),
                   "stop_reward_pairs": comparisons, "lease_cleanup": "PASSED", "registry_sha256": registry_sha,
                   "gpu": "NOT_RUN", "grpo_training": "NOT_RUN", "optimizer_steps": "NOT_RUN"}
        save(record.directory / "summary.json", summary)
        record.artifact("trajectories", output)
        record.artifact("summary", record.directory / "summary.json")
        record.transition("SUCCEEDED")
        save(HERE / "latest-offline.json", {"run": str(record.directory.relative_to(HERE)), "summary_sha256": digest(record.directory / "summary.json")})
        print(json.dumps({k: summary[k] for k in ("status", "witnesses", "stop_pairs", "outcomes")}, ensure_ascii=False))
        print(record.directory)
    except BaseException as exc:
        record.transition("FAILED", failure=repr(exc))
        raise
    finally:
        os.chdir(original_cwd)


if __name__ == "__main__":
    main()
