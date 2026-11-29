"""No-card bootstrap guards and exact environment separation; no package installation."""
from pathlib import Path
import importlib.util
import json
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("server_cpu_preparation", HERE / "prepare_server_cpu.py")
cpu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cpu)


def test_plan_always_uses_existing_main_python_for_parquet_checks(tmp_path):
    project = tmp_path / "中文 项目"
    p = cpu.plan(project, tmp_path / "bundle", HERE / "cpu-requirements.txt", "/existing/uv")
    assert p["prepare"][0] == str(project.resolve() / ".venv/bin/python")
    assert p["install"][p["install"].index("--python") + 1] == str(project.resolve() / "environments/ShopSimulator/.venv-shopsim/bin/python")
    assert "--no-deps" in p["install"] and "--no-python-downloads" in p["create"]
    assert not {"torch", "vllm", "verl", "transformers"} & set(p["pins"])
    assert not project.exists()


def test_gpu_mode_is_rejected_before_any_write_or_install(tmp_path, monkeypatch):
    monkeypatch.setattr(cpu.sys, "platform", "linux")
    monkeypatch.setattr(cpu.glob, "glob", lambda _: ["/dev/nvidia3"])
    monkeypatch.setattr(cpu.subprocess, "run", lambda *a, **k: pytest.fail("subprocess reached in GPU mode"))
    with pytest.raises(ValueError, match="GPU allocation detected"):
        cpu.execute({})


def test_no_card_gate_never_imports_or_queries_cuda(monkeypatch):
    monkeypatch.setattr(cpu.sys, "platform", "linux")
    monkeypatch.setattr(cpu.glob, "glob", lambda _: [])
    monkeypatch.setattr(cpu.subprocess, "run", lambda *a, **k: pytest.fail("CUDA query reached"))
    cpu.ensure_no_card()


def test_cpu_requirement_changes_cannot_pull_in_the_ml_stack(tmp_path):
    path = tmp_path / "requirements.txt"
    path.write_text((HERE / "cpu-requirements.txt").read_text() + "\ntorch==2.11.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="differs"):
        cpu.validate_requirements(path)


def test_different_main_config_is_preserved(tmp_path):
    path = tmp_path / "pyproject.toml"
    path.write_text("existing server configuration", encoding="utf-8")
    with pytest.raises(ValueError, match="preserve and audit"):
        cpu.check_protected(tmp_path, {"protected_config": {"pyproject.toml": "0" * 64}})
    assert path.read_text() == "existing server configuration"


def test_existing_partial_cpu_environment_is_not_overwritten(tmp_path, monkeypatch):
    project = tmp_path / "project"
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "plan.json").write_text(json.dumps({"protected_config": {}}))
    partial = project / "environments/ShopSimulator/.venv-shopsim"
    partial.mkdir(parents=True)
    (partial / "original-note").write_text("keep")
    main = project / ".venv/bin/python"
    main.parent.mkdir(parents=True)
    main.write_text("test-only path fixture")
    monkeypatch.setattr(cpu, "ensure_no_card", lambda: None)
    p = cpu.plan(project, bundle, HERE / "cpu-requirements.txt", "/existing/uv")
    with pytest.raises(ValueError, match="partial simulator environment"):
        cpu.execute(p)
    assert (partial / "original-note").read_text() == "keep"


def test_standalone_default_is_planning_only(tmp_path):
    p = subprocess.run([sys.executable, str(HERE / "prepare_server_cpu.py"), "--project", str(tmp_path / "no-project"),
                        "--bundle", str(tmp_path / "no-bundle")], capture_output=True, text=True, encoding="utf-8", timeout=20)
    assert p.returncode == 0, p.stderr
    result = json.loads(p.stdout)
    assert result["status"] == "PLANNED" and result["gpu_training"] == "NOT_RUN"
    assert not (tmp_path / "no-project").exists()


def test_service_module_root_is_explicit_and_independent_of_cwd(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("http_launch", HERE / "launch.py")
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    project = tmp_path / "中文 项目"
    folder = tmp_path / "bundle"
    ready = {"assets": str(tmp_path / "assets")}
    env = launch.environment_variables(project, folder, ready)
    paths = env["PYTHONPATH"].split(cpu.os.pathsep)
    assert str(project / "environments/ShopSimulator/shop_env") in paths
    assert str(project / "src") in paths
    assert env["SHOPPING_TASK_REGISTRY"] == str(folder / "data/task-registry.json")
    assert env["SHOPSIM_ENV_SLOTS"] == "8"
