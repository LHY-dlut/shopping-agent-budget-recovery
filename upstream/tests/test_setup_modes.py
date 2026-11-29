"""Verify setup command selection without installing dependencies or using a GPU."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")
if os.name == "nt":
    git_bash = Path("C:/Program Files/Git/bin/bash.exe")
    BASH = str(git_bash) if git_bash.is_file() else BASH


def run_setup(tmp_path, args, *, main=True):
    project = tmp_path / "中文 project"
    (project / "scripts").mkdir(parents=True)
    script = project / "scripts/setup.sh"
    script.write_bytes((ROOT / "scripts/setup.sh").read_bytes().replace(b"\r\n", b"\n"))
    main_inputs = {"pyproject.toml": b'[project]\nname="setup-fixture"\nversion="0.0.1"\n',
                   "uv.lock": b'version = 1\n'}
    for name, data in main_inputs.items():
        (project / name).write_bytes(data)
    products = project / "environments/ShopSimulator/shop_env/data/fine_items_eval_train_all.json.gz"
    products.parent.mkdir(parents=True)
    products.write_bytes(b"fixture-not-decompressed: uv intentionally fails first")
    if main:
        executable = project / ".venv/bin/python"
        executable.parent.mkdir(parents=True)
        executable.write_text("#!/usr/bin/env bash\nexit 99\n", encoding="ascii", newline="\n")
        executable.chmod(0o755)
    tools = tmp_path / "fake-tools"
    tools.mkdir()
    uv = tools / "uv"
    uv.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$SETUP_TEST_CALLS"\nexit 17\n', encoding="ascii", newline="\n")
    uv.chmod(0o755)
    calls = tmp_path / "calls.log"
    env = dict(os.environ)
    env["SETUP_TEST_CALLS"] = calls.as_posix()
    env["PATH"] = str(tools) + os.pathsep + env["PATH"]
    result = subprocess.run([BASH, str(script), *args], env=env, capture_output=True,
                            text=True, encoding="utf-8", errors="replace", timeout=30)
    for name, data in main_inputs.items():
        assert (project / name).read_bytes() == data
    return result, calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []


@pytest.mark.skipif(not BASH, reason="Bash unavailable")
def test_cpu_only_does_not_sync_main_and_propagates_environment_failure(tmp_path):
    result, calls = run_setup(tmp_path, ["--cpu-only"])
    assert result.returncode == 17, result.stdout + result.stderr
    assert len(calls) == 1
    assert calls[0].startswith("venv --python 3.10 ")
    assert ".venv-shopsim" in calls[0]
    assert not any(line.startswith("sync") for line in calls)
    assert "CPU_PREPARATION_COMPLETED" not in result.stdout


@pytest.mark.skipif(not BASH, reason="Bash unavailable")
def test_default_setup_uses_locked_sync_and_preserves_failure(tmp_path):
    result, calls = run_setup(tmp_path, [])
    assert result.returncode == 17
    assert calls == ["sync --locked --python 3.12 --extra sft --extra grpo"]


@pytest.mark.skipif(not BASH, reason="Bash unavailable")
def test_cpu_only_rejects_missing_main_environment_before_uv(tmp_path):
    result, calls = run_setup(tmp_path, ["--cpu-only"], main=False)
    assert result.returncode == 1
    assert calls == []
    assert "requires the existing project" in result.stderr


@pytest.mark.skipif(not BASH, reason="Bash unavailable")
def test_help_has_no_setup_side_effects(tmp_path):
    result, calls = run_setup(tmp_path, ["--help"], main=False)
    assert result.returncode == 0
    assert "--cpu-only" in result.stdout
    assert calls == []
