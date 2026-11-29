"""Regressions from the first real GRPO smoke; CPU fixtures, never model training."""
import hashlib
import json
import os
from pathlib import Path
import sys

import pytest

from scripts import check_grpo_config
from scripts.train_grpo import literal_ray_environment
from scripts.export_grpo import exact_adapter_targets


def cfg(values):
    from omegaconf import OmegaConf
    return OmegaConf.create({"ray_kwargs": {"ray_init": {"runtime_env": {"env_vars": values}}}})


def test_ray_transport_receives_literals_and_keeps_parent_environment(monkeypatch):
    from omegaconf import OmegaConf
    monkeypatch.setenv("SHOPPING_TRANSPORT_TEST", "parent")
    config = cfg({"SHOPPING_TRANSPORT_TEST": "${oc.env:SHOPPING_TRANSPORT_TEST}", "MODE": "terminal_v3"})
    assert "${" in OmegaConf.to_container(config)["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]["SHOPPING_TRANSPORT_TEST"]
    monkeypatch.setattr(check_grpo_config, "compose_training_config", lambda _: config)
    command = [sys.executable, "-m", "verl.trainer.main_ppo", "--config-path=x", "--config-name=y"]
    result, values = literal_ray_environment(command, dict(os.environ, SHOPPING_TRANSPORT_TEST="16"))
    assert values == {"SHOPPING_TRANSPORT_TEST": "16", "MODE": "terminal_v3"}
    assert result[-2].endswith('SHOPPING_TRANSPORT_TEST="16"')
    assert os.environ["SHOPPING_TRANSPORT_TEST"] == "parent"


def test_missing_worker_env_is_not_hidden_and_environment_is_restored(monkeypatch):
    monkeypatch.delenv("MISSING_SMOKE_TEST_ENV", raising=False)
    monkeypatch.delenv("TEMPORARY_SMOKE_TEST_ENV", raising=False)
    monkeypatch.setattr(check_grpo_config, "compose_training_config", lambda _: cfg({"MISSING": "${oc.env:MISSING_SMOKE_TEST_ENV}"}))
    with pytest.raises(Exception, match="MISSING_SMOKE_TEST_ENV"):
        literal_ray_environment(["python", "-m", "verl.trainer.main_ppo", "--config-path=x", "--config-name=y"],
                                dict(os.environ, TEMPORARY_SMOKE_TEST_ENV="temporary"))
    assert "TEMPORARY_SMOKE_TEST_ENV" not in os.environ


def test_worker_env_does_not_mutate_source_config(monkeypatch):
    from omegaconf import OmegaConf
    config = cfg({"MODE": "${oc.env:TRANSPORT_MODE,terminal_v3}"})
    original = OmegaConf.to_container(config, resolve=False)
    monkeypatch.setattr(check_grpo_config, "compose_training_config", lambda _: config)
    _, values = literal_ray_environment(["python", "-m", "verl.trainer.main_ppo", "--config-path=x", "--config-name=y"], dict(os.environ))
    assert values["MODE"] == "terminal_v3"
    assert OmegaConf.to_container(config, resolve=False) == original


def adapter_fixture(tmp_path, *, paired=True):
    import torch
    from safetensors.torch import save_file
    directory = tmp_path / "lora_adapter"
    directory.mkdir()
    base = "base_model.model.model.visual.blocks.0.attn.proj"
    tensors = {base + ".lora_A.weight": torch.ones(2, 3)}
    if paired:
        tensors[base + ".lora_B.weight"] = torch.zeros(3, 2)
    save_file(tensors, directory / "adapter_model.safetensors")
    (directory / "adapter_config.json").write_text(json.dumps({"target_modules": ["proj"], "r": 2, "lora_alpha": 4}))
    return directory


def test_export_targets_exact_modules_and_preserves_weights(tmp_path):
    directory = adapter_fixture(tmp_path)
    before = hashlib.sha256((directory / "adapter_model.safetensors").read_bytes()).hexdigest()
    result = exact_adapter_targets(tmp_path)
    config = json.loads((directory / "adapter_config.json").read_text())
    assert result["status"] == "EXACT_MODULE_TARGETS_WRITTEN"
    assert config["target_modules"] == ["model.visual.blocks.0.attn.proj"]
    assert "model.visual.patch_embed.proj" not in config["target_modules"]
    assert config["r"] == 2 and config["lora_alpha"] == 4
    assert before == hashlib.sha256((directory / "adapter_model.safetensors").read_bytes()).hexdigest()
    assert json.loads((directory / "adapter_config.before-exact-targets.json").read_text())["target_modules"] == ["proj"]


def test_export_target_fix_is_idempotent(tmp_path):
    directory = adapter_fixture(tmp_path)
    exact_adapter_targets(tmp_path)
    original = (directory / "adapter_config.json").read_bytes()
    assert exact_adapter_targets(tmp_path)["status"] == "UNCHANGED"
    assert (directory / "adapter_config.json").read_bytes() == original


def test_incomplete_adapter_pairs_fail_without_changing_config(tmp_path):
    directory = adapter_fixture(tmp_path, paired=False)
    before = (directory / "adapter_config.json").read_bytes()
    with pytest.raises(ValueError, match="module pairs"):
        exact_adapter_targets(tmp_path)
    assert (directory / "adapter_config.json").read_bytes() == before


def test_non_lora_export_does_not_create_an_adapter(tmp_path):
    assert exact_adapter_targets(tmp_path) == {"status": "NOT_APPLICABLE"}
    assert not (tmp_path / "lora_adapter").exists()
