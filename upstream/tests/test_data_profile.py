import hashlib
import json
from pathlib import Path

import pytest

from scripts.profile_reproduction_data import build_profile, freeze_development, index_rows, trajectory_features


def sample(task_id=1):
    return {"task_id": task_id, "messages": [
        {"role": "user", "content": "买 中文商品"},
        {"role": "assistant", "tool_calls": [{"function": {"name": "search_products", "arguments": '{"query":"笔"}'}}]},
        {"role": "tool", "content": "[SHOPPING_OBSERVATION_V2]\n价格未核验"},
        {"role": "assistant", "tool_calls": [{"function": {"name": "search_products", "arguments": '{"query": "笔"}'}}]},
        {"role": "tool", "content": "购买已完成。"}]}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def write_rows(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(value, ensure_ascii=False) + "\n" for value in values), encoding="utf-8")


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture_root(root):
    import pyarrow as pa
    import pyarrow.parquet as pq
    source = root / "data/sft_pure_v4/all.jsonl"
    labels = root / "data/sft_pure_v4/difficulty_labels.jsonl"
    write_rows(source, [sample(1), sample(2)])
    write_rows(labels, [{"task_id": i, "difficulty": "medium"} for i in (1, 2)])
    write_json(source.parent / "metadata.json", {"teacher_model": "fixture-teacher"})
    curriculum_path = root / "data/sft_curriculum/manifest.json"
    write_json(curriculum_path, {"source": {"path": "data/sft_pure_v4/all.jsonl", "sha256": hash_file(source)},
                                "labels": {"path": "data/sft_pure_v4/difficulty_labels.jsonl", "sha256": hash_file(labels)},
                                "buckets": {"x": {"train_task_ids": [1], "validation_task_ids": [2]}}})
    original = root / "data/grpo/train.parquet"
    original.parent.mkdir(parents=True)
    table = pa.Table.from_pylist([{"extra_info": {"task_id": i}, "prompt": [{"role": "user", "content": "fixture"}]} for i in (1, 2, 3)])
    pq.write_table(table, original)
    derived = root / "outputs/derived/clean/train.parquet"
    derived.parent.mkdir(parents=True)
    pq.write_table(table.filter(pa.array([True, False, True])), derived)
    write_json(derived.parent / "manifest.json", {"source_sha256": hash_file(original), "output_sha256": hash_file(derived),
                                                "sft_manifest_sha256": hash_file(curriculum_path)})
    val = root / "data/grpo/validation.jsonl"
    write_rows(val, [{"task_id": 4}])
    val_pq = root / "data/grpo/validation.parquet"
    pq.write_table(pa.Table.from_pylist([{"extra_info": {"task_id": 4}}]), val_pq)
    write_json(root / "data/grpo/metadata.json", {"train": {"parquet": "data/grpo/train.parquet", "parquet_sha256": hash_file(original)},
               "validation": {"jsonl": "data/grpo/validation.jsonl", "parquet": "data/grpo/validation.parquet", "parquet_sha256": hash_file(val_pq)}})
    final = root / "data/evaluation/tasks.jsonl"
    write_rows(final, [{"task_id": 99, "hidden": "DO_NOT_PROFILE_FINAL"}])
    write_json(final.parent / "metadata.json", {"tasks": 1, "sha256": hash_file(final)})
    return derived


def test_character_and_signature_measurements_do_not_claim_tokens():
    result = trajectory_features(sample())
    assert result["action_attempts"] == 2
    assert result["consecutive_equal_action_signatures"] == 1
    assert result["reused_action_signatures"] == 1
    assert result["structured_observations"] == 1
    assert result["tool_characters"] == len("[SHOPPING_OBSERVATION_V2]\n价格未核验") + len("购买已完成。")
    assert "tokens" not in result


def test_duplicate_ids_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        index_rows([{"task_id": 1}, {"task_id": 1}], "fixture")


def test_freeze_is_reproducible_and_refuses_tampering(tmp_path):
    directory = tmp_path / "中文 path" / "development"
    tasks, metadata = [{"task_id": 2}], {"tasks": 1, "task_ids": [2]}
    assert freeze_development(directory, tasks, metadata) == "FROZEN"
    assert freeze_development(directory, tasks, metadata) == "VERIFIED_REUSE"
    assert json.loads((directory / "tasks.jsonl").read_text()) == {"task_id": 2}
    (directory / "tasks.jsonl").write_text('{"task_id":3}\n')
    with pytest.raises(ValueError, match="overwrite"):
        freeze_development(directory, tasks, metadata)


def test_actual_profile_preserves_final_blindness_and_dev_answers(tmp_path):
    derived = fixture_root(tmp_path)
    report, features, tasks, dev = build_profile(tmp_path, derived)
    assert tasks == [{"task_id": 2}]
    assert report["excluded_original_grpo_ids"] == [2]
    assert report["split_counts"] == {"sft_train": 1, "sft_dev": 1, "grpo_train": 2, "grpo_validation": 1}
    assert "DO_NOT_PROFILE_FINAL" not in json.dumps([report, features, tasks, dev])
    assert report["current_model_failure_analysis"] == "NOT_RUN"
    assert report["pairwise_overlap_ids"]["sft_train__grpo_train"] == [1]


def test_profile_rejects_derived_record_changes(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    derived = fixture_root(tmp_path)
    table = pq.read_table(derived).to_pylist()
    table[0]["prompt"][0]["content"] = "mutated"
    pq.write_table(pa.Table.from_pylist(table), derived)
    with pytest.raises(ValueError, match="exactly original"):
        build_profile(tmp_path, derived)


def test_profile_rejects_development_contamination(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    derived = fixture_root(tmp_path)
    val = tmp_path / "data/grpo/validation.jsonl"
    write_rows(val, [{"task_id": 2}])
    val_pq = val.with_suffix(".parquet")
    pq.write_table(pa.Table.from_pylist([{"extra_info": {"task_id": 2}}]), val_pq)
    metadata_path = val.parent / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["validation"]["parquet_sha256"] = hash_file(val_pq)
    write_json(metadata_path, metadata)
    with pytest.raises(ValueError, match="contamination"):
        build_profile(tmp_path, derived)
