"""Frozen data, command and real pinned-Hydra regression for this local preparation."""
from copy import deepcopy
import builtins
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] / "upstream"
sys.path[:0] = [str(REPO), str(REPO / "src")]
from scripts.train_grpo import parse_args, plan_command, build_command
from shopping_grpo.environment.approved_tasks import digest, load_registry_document
from shopping_grpo.training.grpo.data_contract import validate_data


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def save(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def args(data=None):
    data = data or HERE / "data"
    return parse_args(["--model", str(HERE / "no-real-model-weights"), "--model-revision", read(data / "manifest.json")["model_source"]["base_revision"],
                       "--task-registry", str(data / "task-registry.json"), "--train-data", str(data / "smoke.parquet"),
                       "--val-data", str(data / "validation.parquet"), "--tool-config", str(data / "tools.json"), "--smoke"])


def test_exact_source_isolation_preserves_both_original_pools():
    data = HERE / "data"
    manifest = validate_data(data / "train.parquet", REPO, data / "task-registry.json")
    assert manifest["ordinary_rows"] == 997 and manifest["recovery_train_rows"] == 132
    assert manifest["removed_original_task_ids"] == [7682, 14953, 17219]
    assert manifest["datasets"]["train.parquet"]["rows"] == 1129
    assert manifest["datasets"]["validation.parquet"]["rows"] == 36
    assert pq.read_table(REPO / "data/grpo/train.parquet").num_rows == 1000
    old = REPO / "outputs/derived/grpo-no-sft-dev"
    assert pq.read_table(old / "train.parquet").num_rows == 998
    assert digest(old / "train.parquet") == read(old / "manifest.json")["output_sha256"]
    clean = {r["extra_info"]["task_id"] for r in pq.read_table(data / "ordinary-clean.parquet").to_pylist()}
    assert not clean & {7682, 14953, 17219}


@pytest.mark.parametrize("fault", ["duplicate", "unknown", "prompt", "source", "private_goal", "wrong_validation"])
def test_manifest_hash_alone_does_not_hide_bad_records(tmp_path, fault):
    data = tmp_path / "中文 空格数据"
    shutil.copytree(HERE / "data", data)
    rows = pq.read_table(data / "smoke.parquet").to_pylist()
    if fault == "duplicate":
        rows[1] = deepcopy(rows[0])
    elif fault == "unknown":
        rows[0]["extra_info"]["task_id"] = 987654
    elif fault == "prompt":
        rows[0]["prompt"][-1]["content"] = "another task"
    elif fault == "source":
        rows[0]["extra_info"]["source_task_ids"] = [17219]
    elif fault == "private_goal":
        rows[0]["prompt"][-1]["content"] += '\n{"reward":1}'
    elif fault == "wrong_validation":
        rows[0] = pq.read_table(data / "validation.parquet").to_pylist()[0]
    pq.write_table(pa.Table.from_pylist(rows), data / "smoke.parquet")
    m = read(data / "manifest.json")
    m["datasets"]["smoke.parquet"]["sha256"] = digest(data / "smoke.parquet")
    save(data / "manifest.json", m)
    with pytest.raises(ValueError):
        validate_data(data / "smoke.parquet", REPO, data / "task-registry.json")


def test_missing_model_is_plannable_and_execution_stays_blocked():
    original = builtins.__import__
    def guarded(name, *a, **kw):
        if name.split(".")[0] in {"torch", "transformers", "vllm", "verl"}:
            raise AssertionError("engine imported during planning")
        return original(name, *a, **kw)
    with patch("builtins.__import__", side_effect=guarded):
        command, environment, blockers = plan_command(args())
    assert "grpo_recovery_smoke" in " ".join(command)
    assert environment["GRPO_TRAIN_FILE"].endswith("smoke.parquet")
    assert environment["SHOPPING_TASK_REGISTRY_SHA256"] == digest(HERE / "data/task-registry.json")
    assert environment["SHOPPING_GRPO_MAX_STEPS"] == "16"
    assert any("merged model config/weights missing" in s for s in blockers)
    with pytest.raises(SystemExit, match="execution blocked"):
        build_command(args())


@pytest.mark.parametrize("config", ["grpo_recovery", "grpo_recovery_smoke"])
def test_real_pinned_hydra_composes_without_importing_engines(config):
    a = args()
    a.config = REPO / "configs" / (config + ".yaml")
    command, environment, _ = plan_command(a)
    environment["PYTHONPATH"] = os.pathsep.join((str(REPO), str(REPO / "src"), str(HERE / ".deps")))
    process = subprocess.run([sys.executable, str(REPO / "scripts/check_grpo_config.py"), *command[5:]],
                             env=environment, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert process.returncode == 0, process.stderr + process.stdout
    result = json.loads(process.stdout[process.stdout.index('{\n'):])
    assert result["engine_modules_loaded"] == []
    cfg = result["config"]
    assert cfg["actor_rollout_ref"]["rollout"]["max_model_len"] == 12288
    assert cfg["data"]["max_response_length"] == 8192
    assert cfg["actor_rollout_ref"]["actor"]["use_kl_loss"] is True
    assert cfg["actor_rollout_ref"]["actor"]["calculate_entropy"] is False
    assert cfg["actor_rollout_ref"]["rollout"]["checkpoint_engine"]["backend"] == "naive"
    assert cfg["trainer"]["total_training_steps"] == 2


def test_actual_offline_run_and_complete_smoke_witnesses():
    latest = read(HERE / "latest-offline.json")
    run = HERE / latest["run"]
    summary = read(run / "summary.json")
    assert digest(run / "summary.json") == latest["summary_sha256"]
    assert summary["witnesses"] == 168 and summary["stop_pairs"] == 56
    assert summary["outcomes"] == {"approved_purchase": 112, "verified_stop": 56}
    assert all(p["task_verified"] == .8 and p["task_unverified"] == -.2 for p in summary["stop_reward_pairs"])
    assert summary["grpo_training"] == "NOT_RUN"
    assert read(run / "run.json")["synthetic"] is True
    profile = read(HERE / "token-profile.json")
    assert len(profile["smoke"]) == 6
    assert all(r["max_pre_generation"] <= 11264 and r["response_including_observations"] <= 8192 for r in profile["smoke"])


def launch_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("prepared_bundle_launch", HERE / "launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_checked_archive_excludes_environment_and_model_files():
    import tarfile
    ready = HERE / "ready"
    meta = read(ready / "bundle-check.json")
    archive = ready / "grpo-recovery-v1.tar.gz"
    assert digest(archive) == meta["archive_sha256"]
    launch_module().verify_payload(ready, read(ready / "plan.json"))
    with tarfile.open(archive) as tar:
        names = tar.getnames()
        assert len(names) == meta["members"]
        assert all(not any(part in {".venv", ".deps", "pyproject.toml", "uv.lock"} for part in Path(n).parts) for n in names)
        assert not any(n.endswith((".safetensors", ".bin", ".pt")) for n in names)


def test_apply_is_transactional_and_preserves_server_dependency_files(tmp_path):
    mod = launch_module()
    project, folder = tmp_path / "project", tmp_path / "bundle"
    project.mkdir()
    folder.mkdir()
    for name in ("pyproject.toml", "uv.lock"):
        (project / name).write_text("server-specific-locked-content", encoding="utf-8")
    target = project / "source.py"
    target.write_text("previous", encoding="utf-8")
    src = folder / "patches/source.py"
    src.parent.mkdir(parents=True)
    src.write_text("reviewed-new-source", encoding="utf-8")
    save(folder / "plan.json", {})
    plan = {"protected_config": {name: digest(project / name) for name in ("pyproject.toml", "uv.lock")},
            "updates": {"source.py": {"before": digest(target), "after": digest(src)}}}
    before = dict(plan["protected_config"])
    backup = mod.apply_updates(project.resolve(), folder, plan)
    assert target.read_text() == "reviewed-new-source" and (backup / "source.py").read_text() == "previous"
    mod.apply_updates(project.resolve(), folder, plan)
    assert all(digest(project / name) == sha for name, sha in before.items())
    target.write_text("unrelated user modification", encoding="utf-8")
    with pytest.raises(ValueError, match="refusing overwrite"):
        mod.apply_updates(project.resolve(), folder, plan)
    assert target.read_text() == "unrelated user modification"


def test_bundle_smoke_defaults_to_planning_without_spawning():
    command = [sys.executable, str(HERE / "ready/launch.py"), "smoke", "--project", str(REPO)]
    process = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert process.returncode == 0, process.stderr
    result = json.loads(process.stdout)
    assert result["status"] == "PLANNED" and result["gpu"] == "NOT_RUN"
    assert result["execution_prerequisites"]["server_cpu_preparation"] == "NOT_RUN"


def test_cpu_patcher_locates_source_without_importing_engines(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scripts import apply_verl_dynamic_sampling_patch as patcher
    project = tmp_path / "project"
    env = project / ".venv"
    target = env / "verl/trainer/ppo/ray_trainer.py"
    target.parent.mkdir(parents=True)
    target.write_text("# location fixture only", encoding="utf-8")
    monkeypatch.setattr(patcher, "PROJECT_ROOT", project)
    monkeypatch.setattr(patcher.importlib.metadata, "version", lambda _: "0.8.0")
    monkeypatch.setattr(patcher.importlib.metadata, "distribution", lambda _: SimpleNamespace(locate_file=lambda name: env / name))
    original = builtins.__import__
    def guard(name, *a, **kw):
        if name.split(".")[0] in {"verl", "vllm", "torch"}:
            raise AssertionError("engine import in CPU patch locator")
        return original(name, *a, **kw)
    with patch("builtins.__import__", side_effect=guard):
        assert patcher.resolve_installed_ray_trainer() == target.resolve()


def test_actual_pinned_source_patch_is_reversible_and_syntax_checked(tmp_path):
    from scripts import apply_verl_dynamic_sampling_patch as patcher
    source = HERE / ".deps/verl/trainer/ppo/ray_trainer.py"
    assert digest(source) == patcher.EXPECTED_ORIGINAL_SHA256
    target = tmp_path / "ray_trainer.py"
    shutil.copyfile(source, target)
    patcher.apply_patch(target)
    assert digest(target) == patcher.EXPECTED_PATCHED_SHA256
    patcher.apply_patch(target)
    patcher.restore_patch(target)
    assert digest(target) == patcher.EXPECTED_ORIGINAL_SHA256
