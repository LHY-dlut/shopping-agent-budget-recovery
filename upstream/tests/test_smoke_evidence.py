import json

import pytest

from scripts.verify_grpo_smoke import compare_weight_directories, inspect


def write_weights(directory, value, *, key="weight"):
    import torch
    from safetensors.torch import save_file
    directory.mkdir()
    save_file({key: torch.tensor(value, dtype=torch.float32)}, str(directory / "model.safetensors"))


def test_real_tensor_artifact_delta_is_measured_on_cpu(tmp_path):
    pytest.importorskip("torch", reason="CPU tensor fixture requires torch")
    pytest.importorskip("safetensors", reason="CPU tensor fixture requires safetensors")
    before, after = tmp_path / "initial", tmp_path / "updated"
    write_weights(before, [[0., 1.], [2., 3.]])
    write_weights(after, [[0., 1.], [2., 4.]])
    result = compare_weight_directories(before, after, chunk_rows=1)
    assert result["parameter_delta_l2"] == 1
    assert result["changed_tensors"] == 1
    assert result["compared_values"] == 4
    assert result["measurement_device"] == "cpu"
    assert result["initial_files_sha256"] != result["updated_files_sha256"]


@pytest.mark.parametrize("value,key,match", [([0., 1.], "weight", "nonzero"),
                                            ([0., float('nan')], "weight", "non-finite"),
                                            ([0., 2.], "other", "keys mismatch"),
                                            ([0., 1., 2.], "weight", "shape mismatch")])
def test_no_update_nan_and_mismatched_checkpoints_are_rejected(tmp_path, value, key, match):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    before, after = tmp_path / "initial", tmp_path / "updated"
    write_weights(before, [0., 1.])
    write_weights(after, value, key=key)
    with pytest.raises(ValueError, match=match):
        compare_weight_directories(before, after)


def test_partial_diagnostics_do_not_claim_live_reload_or_sync(tmp_path):
    path = tmp_path / "diagnostics.jsonl"
    path.write_text(json.dumps({"event": "optimizer_step", "metrics": {"actor/grad_norm": 1}}) + "\n")
    report = inspect(path)
    assert report["checks"]["effective_optimizer_updates"]
    assert report["parameter_delta"] is None
    assert report["checkpoint_reload_inference"] == report["rollout_weight_sync"] == report["gpu_acceptance"] == "NOT_RUN"
    with pytest.raises(ValueError, match="together"):
        inspect(path, initial_weights=tmp_path)
