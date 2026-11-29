"""Catch overridden dependency conflicts before engine imports or GPU work."""
from importlib.metadata import PackageNotFoundError
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts.check_grpo_runtime import EXPECTED_VERSIONS, dependency_metadata_report


def fixtures(numpy, opencv):
    versions = dict(EXPECTED_VERSIONS, numpy=numpy, **{"opencv-python-headless": opencv})
    versions["torch"] = "2.11.0+cu130"
    metadata = {
        "verl": ["numpy<2.0.0"],
        "vllm": ["numpy", "opencv-python-headless>=4.13.0", "torch==2.11.0", 'not-installed; extra == "video"'],
        "opencv-python-headless": ["numpy>=1.26.0"] if opencv == "4.10.0.84" else ["numpy>=2; python_version >= '3.9'"],
    }

    def version(name):
        if name not in versions:
            raise PackageNotFoundError(name)
        return versions[name]

    return versions, metadata, version


def report(versions, metadata, version):
    return dependency_metadata_report(distribution_provider=lambda name: SimpleNamespace(requires=metadata[name]), version_provider=version)


def test_original_numpy2_override_conflicts_with_verl():
    result = report(*fixtures("2.2.6", "5.0.0.93"))
    assert result["status"] == "BLOCKED_DEPENDENCIES"
    assert result["pin_mismatches"] == []
    assert result["violations"] == [{"owner": "verl", "requirement": "numpy<2.0.0", "installed": "2.2.6"}]


def test_reported_numpy1_opencv4_override_conflicts_with_vllm():
    result = report(*fixtures("1.26.4", "4.10.0.84"))
    assert result["status"] == "BLOCKED_DEPENDENCIES"
    assert result["violations"] == [{"owner": "vllm", "requirement": "opencv-python-headless>=4.13.0", "installed": "4.10.0.84"}]
    assert result["pin_mismatches"] == [{"package": "numpy", "expected": "2.2.6", "installed": "1.26.4"}]


def test_new_opencv_requires_numpy2_on_supported_python():
    result = report(*fixtures("1.26.4", "4.13.0.92"))
    assert any(row["owner"] == "opencv-python-headless" and "numpy>=2" in row["requirement"] for row in result["violations"])


def test_missing_required_distribution_is_reported():
    versions, metadata, version = fixtures("2.2.6", "5.0.0.93")
    del versions["opencv-python-headless"]
    result = report(versions, metadata, version)
    assert "opencv-python-headless" in result["missing"]
    assert any(row["owner"] == "vllm" and row["installed"] is None for row in result["violations"])


def test_engines_are_not_imported_and_inactive_extras_are_skipped():
    import builtins

    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in {"torch", "vllm", "verl", "transformers"}:
            raise AssertionError("engine import during metadata-only check")
        return original(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=guarded):
        result = report(*fixtures("1.26.4", "4.10.0.84"))
    assert result["gpu_model_training"] == "NOT_RUN"
    assert not any("not-installed" in row["requirement"] for row in result["violations"])


def test_version_policy_still_blocks_even_if_metadata_is_compatible():
    versions, metadata, version = fixtures("1.26.4", "4.10.0.84")
    metadata["vllm"] = ["numpy", "torch==2.11.0"]
    result = report(versions, metadata, version)
    assert result["violations"] == []
    assert result["status"] == "BLOCKED_VERSION_POLICY"


def test_real_entrypoint_blocks_before_hydra_or_engine_imports(monkeypatch):
    import scripts.check_grpo_runtime as runtime

    monkeypatch.setattr(runtime.sys, "argv", ["check_grpo_runtime.py"])
    monkeypatch.setattr(runtime, "dependency_metadata_report", lambda: report(*fixtures("1.26.4", "4.10.0.84")))
    monkeypatch.setattr(runtime, "compose_runtime_config", lambda *_: pytest.fail("Hydra reached before dependency rejection"))
    with pytest.raises(SystemExit, match="metadata preflight blocked"):
        runtime.main()


def test_report_mode_returns_json_with_failure_exit_code(monkeypatch, capsys):
    import json
    import scripts.check_grpo_runtime as runtime

    monkeypatch.setattr(runtime.sys, "argv", ["check_grpo_runtime.py", "--dependency-report"])
    monkeypatch.setattr(runtime, "dependency_metadata_report", lambda: report(*fixtures("1.26.4", "4.10.0.84")))
    with pytest.raises(SystemExit) as failure:
        runtime.main()
    assert failure.value.code == 2
    assert json.loads(capsys.readouterr().out)["status"] == "BLOCKED_DEPENDENCIES"
