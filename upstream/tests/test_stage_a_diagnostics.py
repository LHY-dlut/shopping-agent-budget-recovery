"""Synthetic CPU regressions. No real tokenizer, model, GPU, or network downloads."""
import builtins
import json
import os
from pathlib import Path
import subprocess
import sys
import shutil
from unittest.mock import patch

import pytest

from scripts import diagnose_model as diag
from scripts import profile_reproduction_data as profile
from scripts import run_sft_curriculum as curriculum
from scripts import service_control as services
from scripts.model_artifacts import local_model_info
from scripts.run_control import RunRecord
from shopping_grpo.training.sft.dataset import build_supervised_example, select_training_examples
from tests.test_data_profile import fixture_root, write_json, write_rows, hash_file
from tests.test_sft_training import CharacterTokenizer, ProcessorTemplate

ROOT = Path(__file__).resolve().parents[1]
REVISION = "a" * 40  # Synthetic revision only; never used as real provenance.


def snapshot(root, *, weights=True):
    files = {"config.json": {"model_type": "qwen3_5", "vision_config": {}},
             "tokenizer.json": {}, "tokenizer_config.json": {"chat_template": "fixture"},
             "preprocessor_config.json": {}}
    root.mkdir(parents=True)
    for name, value in files.items():
        write_json(root / name, value)
    if weights:
        (root / "model.safetensors").write_bytes(b"synthetic-not-real-weights")
    for name in [*files, *(["model.safetensors"] if weights else [])]:
        metadata = root / ".cache/huggingface/download" / (name + ".metadata")
        metadata.parent.mkdir(parents=True, exist_ok=True)
        metadata.write_text(REVISION + "\nfixture-etag\n0\n")
    return root


def test_local_snapshot_missing_empty_or_wrong_revision_is_blocked(tmp_path):
    missing = local_model_info(tmp_path / "missing", None, require_weights=True)
    assert missing["execution_blockers"]
    root = snapshot(tmp_path / "中文 模型")
    assert not local_model_info(root, REVISION, require_weights=True)["execution_blockers"]
    (root / "model.safetensors").write_bytes(b"")
    assert any("empty" in e for e in local_model_info(root, REVISION, require_weights=True)["execution_blockers"])
    assert any("revision" in e for e in local_model_info(root, "b" * 40)["execution_blockers"])


def test_sharded_model_requires_every_shard(tmp_path):
    root = snapshot(tmp_path / "model", weights=False)
    write_json(root / "model.safetensors.index.json", {"weight_map": {"a": "part1.safetensors", "b": "part2.safetensors"}})
    result = local_model_info(root, REVISION, require_weights=True)
    assert any("part1" in e for e in result["execution_blockers"])
    assert any("part2" in e for e in result["execution_blockers"])


def test_all_dry_runs_block_framework_imports_and_subprocesses(tmp_path, capsys, monkeypatch):
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.split('.')[0] in {"torch", "transformers", "vllm", "ray", "pyarrow"}:
            raise AssertionError("dry-run imported engine: " + name)
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded)
    with patch("subprocess.Popen", side_effect=AssertionError("dry-run spawned process")):
        assert diag.main(["--model", str(tmp_path / "模型 missing"), "--dry-run"]) == 0
        assert 'UNRESOLVED' in capsys.readouterr().out
        for smoke in ([], ["--smoke"]):
            monkeypatch.setattr(sys, "argv", ["run_sft_curriculum.py", "--dry-run", *smoke])
            curriculum.main()
            output = capsys.readouterr().out
            assert 'PLANNED' in output
            assert ('--max-length 2048' if smoke else '--max-length 24576') in output
            if smoke:
                assert '--skip-validation' in output and 'merge_lora_adapter.py' not in output
        monkeypatch.setattr(sys, "argv", ["profile_reproduction_data.py", "--output-dir", str(tmp_path / "out"),
                                           "--tokenizer-model", str(tmp_path / "missing"), "--dry-run"])
        profile.main()
        assert not (tmp_path / "out").exists()
        monkeypatch.setattr(sys, "argv", ["service_control.py", "model", "start", "--model", "中文 空格",
                                           "--max-model-len", "2048", "--max-num-seqs", "1", "--dry-run"])
        services.main()
        assert 'LLM_MAX_MODEL_LEN' in capsys.readouterr().out


@pytest.mark.parametrize('args', [["--max-model-len", "24576"], ["--max-new-tokens", "129"],
                                 ["--timeout-seconds", "nan"], ["--gpu-memory-utilization", "1.1"]])
def test_invalid_diagnostic_limits_fail_without_loading(args):
    with pytest.raises(SystemExit):
        diag.parse_args(["--model", "absent", *args])


def test_real_execution_missing_model_returns_blocked_without_spawn(tmp_path):
    with patch("subprocess.Popen", side_effect=AssertionError("must not spawn")):
        assert diag.main(["--model", str(tmp_path / "missing")]) == 2


def token_fixture(root):
    fixture_root(root)
    source = root / "data/sft_pure_v4/all.jsonl"
    # Character-token fixture, with exact lengths including the shared chat template.
    rows = [{"task_id": i, "messages": [{"role": "user", "content": "x" * (n - 38)},
                                        {"role": "assistant", "content": "ok"}], "tools": []}
            for i, n in ((1, 24576), (2, 24577))]
    write_rows(source, rows)
    manifest_path = root / "data/sft_curriculum/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["source"]["sha256"] = hash_file(source)
    manifest["stages"] = {"a": {"buckets": ["x"]}}
    write_json(manifest_path, manifest)
    return root


def test_token_profile_counts_rejected_lengths_and_exact_boundary(tmp_path):
    root = token_fixture(tmp_path)
    tokenizer = CharacterTokenizer()
    processor = ProcessorTemplate(tokenizer)
    report, rows = profile.token_profile(root, tokenizer, processor)
    assert [row["total_tokens"] for row in rows] == [24576, 24577]
    assert rows[0]["status"] == "KEPT" and rows[1]["reason"] == "over_length"
    assert report["groups"]["train"]["above_24576"]["fraction"] == 0
    assert report["groups"]["dev"]["above_24576"]["fraction"] == 1
    assert report["groups"]["dev"]["full_tokens"]["max"] == 24577
    assert report["groups"]["stage_a_train"] == report["groups"]["train"]
    assert processor.calls
    assert profile.distribution([0, 100])["p99"] == 99


def test_unknown_template_length_is_not_treated_as_short(tmp_path):
    root = token_fixture(tmp_path)
    class BrokenTemplate:
        def apply_chat_template(self, *a, **kw):
            raise ValueError("fixture template failure")
    report, rows = profile.token_profile(root, CharacterTokenizer(), BrokenTemplate())
    assert rows[0]["error"] == "fixture template failure"
    assert report["groups"]["train"]["above_24576"]["fraction"] is None
    assert report["groups"]["train"]["unmeasured_records"] == 1


def test_short_selection_keeps_complete_masked_trajectory():
    tokenizer = CharacterTokenizer()
    messages = [{"role": "user", "content": "request"}, {"role": "tool", "content": "observation"},
                {"role": "assistant", "content": "finished"}]
    complete = build_supervised_example(messages, [], tokenizer, max_length=2048)
    long = build_supervised_example([{**messages[0], "content": "x" * 3000}, *messages[1:]], [], tokenizer, 2048)
    assert long is None
    selected = select_training_examples([dict(complete, task_id=1)], count=4)
    assert selected[0]["input_ids"] == complete["input_ids"]
    trained = tokenizer.decode([v for v in selected[0]["labels"] if v != -100])
    assert 'finished' in trained and 'observation' not in trained and 'request' not in trained


def test_sft_override_reaches_real_command_and_formal_chain_is_preserved():
    manifest = {"stages": {s: {"epochs": 1, "learning_rate": .0001} for s in "abc"}}
    kwargs = dict(manifest_path=Path("清单 manifest.json"), source=Path("all.jsonl"), base_model="模型 path",
                  output_root=Path("output"), python="python")
    formal = curriculum.build_stage_commands(manifest, **kwargs)
    smoke = curriculum.build_stage_commands(manifest, **kwargs, smoke=True, stop_after_stage="a", max_length=1024)
    assert len(formal) == 3 and formal[0]["train"][formal[0]["train"].index("--max-length") + 1] == "24576"
    command = smoke[0]["train"]
    assert command[command.index("--max-length") + 1] == "1024"
    assert command[command.index("--max-steps") + 1] == "2"
    assert command[command.index("--gradient-accumulation-steps") + 1] == "1"
    assert '--skip-validation' in command and '--capture-initial-adapter' in command


class FakeSampler:
    def __init__(self, path):
        self.path = path
    def start(self):
        self.path.write_text('{"synthetic": true}\n')
    def finish(self):
        return {"status": "FIXTURE", "real_gpu": "NOT_RUN"}


def run_fixture(tmp_path, monkeypatch, *, mode="ok"):
    monkeypatch.setattr("scripts.run_control.hardware_identity", lambda: {"gpus": "NOT_RUN"})
    monkeypatch.setattr("scripts.run_control.git_identity", lambda: {"fixture": True})
    args = diag.parse_args(["--model", str(tmp_path / "fake model"), "--output-root", str(tmp_path / "fixtures"),
                            "--task-id", "496"])
    stopped, calls = [], []
    def http(url, body, timeout):
        calls.append(body)
        if mode == "timeout":
            raise TimeoutError("fixture response timeout")
        if mode == "cancel":
            raise KeyboardInterrupt()
        if 'messages' not in body:
            return {"result": {"env_idx": 1, "observation": "fixture feedback", "done": False}}
        if 'tools' not in body:
            return {"choices": [{"finish_reason": "stop", "message": {"content": "Hello"}}]}
        arguments = '{"query":"枕头"}' if mode != "invalid" else '{"bad":"x"}'
        return {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
            {"type": "function", "function": {"name": "search_products", "arguments": arguments}}]}}]}
    def starter(*a, **kw):
        if mode == "startup_fail":
            raise RuntimeError("service exited 17")
        return {"fixture": True}
    code = diag.run_diagnostic(args, {"fixture": True}, synthetic=True,
        inspector=lambda *a: {"processor": "fake", "real_tokenizer": "NOT_RUN"}, starter=starter,
        stopper=lambda lease: stopped.append(lease), http=http, sampler_factory=FakeSampler,
        metadata_reader=lambda: {"status": "BLOCKED_DEPENDENCIES", "fixture": True})
    report_path = next((tmp_path / "fixtures").glob("*/report.json"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    run = json.loads(report_path.with_name("run.json").read_text(encoding="utf-8"))
    return code, report, run, stopped, calls


def test_cpu_fixture_drives_full_diagnostic_state_and_environment_cleanup(tmp_path, monkeypatch):
    code, report, run, stopped, calls = run_fixture(tmp_path, monkeypatch)
    assert code == 0 and report["status"] == run["status"] == "SUCCEEDED"
    assert run["synthetic"] and report["training_acceptance"] == "NOT_RUN"
    assert report["dependency_compatibility"] == "NOT_CERTIFIED"
    assert report["dependencies"]["status"] == "BLOCKED_DEPENDENCIES"
    assert len(stopped) == 1 and calls[-1]["action"] == "release_one"
    assert all(e["latency_seconds"] >= 0 for e in report["events"])


@pytest.mark.parametrize('mode,code,state,stops', [('invalid', 1, 'FAILED', 1), ('timeout', 1, 'FAILED', 1),
                                              ('cancel', 130, 'CANCELLED', 1), ('startup_fail', 1, 'FAILED', 0)])
def test_failure_cancel_return_codes_and_owned_cleanup(tmp_path, monkeypatch, mode, code, state, stops):
    actual, report, run, stopped, calls = run_fixture(tmp_path, monkeypatch, mode=mode)
    assert actual == code and run['status'] == report['status'] == state
    assert len(stopped) == stops and report['failure']


def test_gpu_sampler_uses_device_and_worker_counters_not_launcher(tmp_path, monkeypatch):
    sampler = diag.GpuSampler(tmp_path / 'gpu.jsonl')
    samples = iter([[["0", "GPU-A", "100", "96000"]], [["10", "GPU-A", "80"]],
                    [["0", "GPU-A", "500", "96000"]], [["11", "GPU-A", "450"]]])
    monkeypatch.setattr(sampler, "query", lambda *a: next(samples))
    sampler.sample()
    sampler.sample()
    result = sampler.finish()
    assert result['peak_used_mib_by_gpu']['GPU-A'] == 500
    assert 'NOT_USED' in result['launcher_torch_peak']


def test_pid_reuse_cannot_kill_unrelated_service(tmp_path, monkeypatch):
    monkeypatch.setattr(services, 'process_start_ticks', lambda pid: 'new-process')
    with patch.object(services.os, 'killpg', create=True) as kill:
        with pytest.raises(RuntimeError, match='reused'):
            services.stop_service({'pid': 12, 'start_ticks': 'old-process', 'lease': str(tmp_path / 'lease')})
        kill.assert_not_called()


@pytest.mark.parametrize('mode', ['exit', 'timeout', 'cancel'])
def test_start_service_failure_cleans_owned_group(tmp_path, monkeypatch, mode):
    class Process:
        pid = 1234
        returncode = 17
        def poll(self):
            if mode == 'cancel':
                raise KeyboardInterrupt()
            return 17 if mode == 'exit' else None
        def wait(self, **kw):
            return 17
    monkeypatch.setattr(services.subprocess, 'Popen', lambda *a, **kw: Process())
    monkeypatch.setattr(services, 'process_start_ticks', lambda pid: 'fixture')
    monkeypatch.setattr(services, 'port_free', lambda *a: True)
    monkeypatch.setattr(services, 'service_ready', lambda *a: False)
    stopped = []
    monkeypatch.setattr(services, 'stop_service', lambda lease: stopped.append(lease))
    plan = {'service': 'model', 'argv': ['fake'], 'host': '127.0.0.1', 'port': 8000,
            'lease': str(tmp_path / 'model.json'), 'environment': {}, 'execution_blockers': []}
    with pytest.raises((RuntimeError, TimeoutError, KeyboardInterrupt)):
        services.start_service(plan, timeout=.01)
    assert len(stopped) == 1 and stopped[0]['pid'] == 1234


def test_service_controls_reach_shell_argv_with_unicode_spaces(tmp_path):
    bash = Path('C:/Program Files/Git/bin/bash.exe') if os.name == 'nt' else Path(shutil.which('bash') or '/missing')
    if not bash.is_file():
        pytest.skip('Bash unavailable for actual shell parsing test')
    root = tmp_path / '中文 project'
    script = root / 'scripts/serve_model.sh'
    script.parent.mkdir(parents=True)
    script.write_bytes((ROOT / 'scripts/serve_model.sh').read_bytes().replace(b'\r\n', b'\n'))
    executable = root / '.venv/bin/vllm'
    executable.parent.mkdir(parents=True)
    executable.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n', encoding='utf-8', newline='\n')
    executable.chmod(0o755)
    env = {**os.environ, 'LLM_MAX_MODEL_LEN': '2048', 'LLM_GPU_MEMORY_UTILIZATION': '0.3',
           'LLM_MAX_NUM_SEQS': '1', 'LLM_ENFORCE_EAGER': '1'}
    result = subprocess.run([str(bash), str(script), '中文 model with spaces'], env=env,
                            capture_output=True, text=True, encoding='utf-8', timeout=15)
    assert result.returncode == 0, result.stderr
    argv = result.stdout.splitlines()
    assert argv[:2] == ['serve', '中文 model with spaces']
    assert argv[argv.index('--max-model-len') + 1] == '2048'
    assert argv[argv.index('--gpu-memory-utilization') + 1] == '0.3'
    assert argv[argv.index('--max-num-seqs') + 1] == '1'
    assert '--enforce-eager' in argv
    # Dry run must work without any executable installed.
    executable.unlink()
    dry = subprocess.run([str(bash), str(script), '中文 model', '--dry-run'], env=env,
                         capture_output=True, text=True, encoding='utf-8', timeout=15)
    assert dry.returncode == 0 and '--max-model-len 2048' in dry.stdout
    env['LLM_GPU_MEMORY_UTILIZATION'] = '1.5'
    invalid = subprocess.run([str(bash), str(script), '--dry-run'], env=env, capture_output=True, timeout=15)
    assert invalid.returncode == 2


def test_processor_inspection_records_configuration_not_loaded_visual_weights(tmp_path, monkeypatch):
    import types
    from shopping_grpo.training.sft import preprocessing
    args = diag.parse_args(['--model', str(tmp_path / 'fake')])
    class Tokenizer:
        def __call__(self, text, **kw):
            return {'input_ids': list(range(10))}
    class Processor:
        image_processor = object()
        def apply_chat_template(self, *a, **kw):
            assert kw['enable_thinking'] is False
            return 'fixture'
    monkeypatch.setitem(sys.modules, 'transformers', types.SimpleNamespace(AutoConfig=None, AutoProcessor=None, AutoTokenizer=None))
    monkeypatch.setattr(preprocessing, 'load_preprocessing_components', lambda *a, **kw: (Tokenizer(), Processor(), True))
    report = diag.inspect_processor(args)
    assert report['has_image_processor']
    assert report['vllm_worker_visual_weights'] == 'UNOBSERVED'
    assert report['model_weights_loaded_by_inspector'] is False


def test_local_preprocessor_never_falls_back_to_wrong_template(monkeypatch):
    from types import SimpleNamespace
    from shopping_grpo.training.sft.preprocessing import load_preprocessing_components
    class Config:
        @staticmethod
        def from_pretrained(path, **kw):
            assert kw['local_files_only'] is True
            return SimpleNamespace(model_type='qwen3_5')
    class Broken:
        @staticmethod
        def from_pretrained(path, **kw):
            raise ValueError('processor unavailable')
    with pytest.raises(ValueError, match='processor unavailable'):
        load_preprocessing_components('local', Config, None, Broken, local_files_only=True)


def test_sft_smoke_refuses_missing_weights_before_cuda_or_spawn(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['run_sft_curriculum.py', '--smoke', '--base-model', str(tmp_path),
                                    '--base-revision', REVISION])
    with patch('subprocess.Popen', side_effect=AssertionError('must not spawn')):
        with pytest.raises(SystemExit, match='SFT smoke blocked'):
            curriculum.main()


def test_alarm_timeout_terminates_process_and_records_failure(tmp_path, monkeypatch):
    monkeypatch.setattr('scripts.run_control.hardware_identity', lambda: {})
    monkeypatch.setattr('scripts.run_control.git_identity', lambda: {})
    record = RunRecord(stage='fixture', output_root=tmp_path, config={}, synthetic=True)
    class Process:
        pid = 1234
        returncode = None
        def wait(self, **kw):
            raise TimeoutError('alarm fired')
    stopped = []
    monkeypatch.setattr('scripts.run_control.subprocess.Popen', lambda *a, **kw: Process())
    monkeypatch.setattr(record, '_stop_owned', lambda process: stopped.append(process.pid))
    with pytest.raises(TimeoutError):
        record.run(['fake'])
    assert stopped == [1234] and record.data['status'] == 'FAILED'


def test_tokenizer_cli_writes_reports_without_loading_model_or_final(tmp_path, monkeypatch):
    from types import SimpleNamespace
    derived = fixture_root(tmp_path / 'dataset')
    root = tmp_path / 'dataset'
    model = snapshot(tmp_path / 'snapshot', weights=False)
    class Config:
        @staticmethod
        def from_pretrained(path, **kw):
            assert kw['local_files_only'] is True and kw['revision'] == REVISION
            return SimpleNamespace(model_type='qwen3_5')
    class Processor:
        @staticmethod
        def from_pretrained(path, **kw):
            assert kw['local_files_only'] is True
            return ProcessorTemplate(CharacterTokenizer())
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(AutoConfig=Config, AutoProcessor=Processor, AutoTokenizer=None))
    output = tmp_path / 'fixtures/token-profile'
    monkeypatch.setattr(sys, 'argv', ['profile_reproduction_data.py', '--root', str(root), '--grpo-train', str(derived),
        '--output-dir', str(output), '--tokenizer-model', str(model), '--tokenizer-revision', REVISION])
    profile.main()
    result = json.loads((output / 'token_summary.json').read_text(encoding='utf-8'))
    assert result['groups']['train']['records'] == 1
    assert result['template_class'] == 'ProcessorTemplate'
    assert result['gpu_acceptance'] == 'NOT_RUN'
    assert 'DO_NOT_PROFILE_FINAL' not in (output / 'token_per_task.jsonl').read_text(encoding='utf-8')
    assert 'p99' in (output / 'report.md').read_text(encoding='utf-8')


def test_failed_environment_feedback_releases_lease_and_stops_service(tmp_path, monkeypatch):
    monkeypatch.setattr('scripts.run_control.hardware_identity', lambda: {})
    monkeypatch.setattr('scripts.run_control.git_identity', lambda: {})
    args = diag.parse_args(['--model', 'fake', '--output-root', str(tmp_path / 'fixtures'), '--task-id', '496'])
    actions, stopped = [], []
    def http(url, body, timeout):
        if 'messages' in body:
            message = {'content': 'Hi'} if 'tools' not in body else {'tool_calls': [
                {'type': 'function', 'function': {'name': 'search_products', 'arguments': '{"query":"枕头"}'}}]}
            return {'choices': [{'finish_reason': 'stop', 'message': message}]}
        actions.append(body['action'])
        if body['action'] == 'interact':
            raise RuntimeError('environment failed')
        return {'result': {'env_idx': 1}}
    code = diag.run_diagnostic(args, {}, synthetic=True, inspector=lambda *a: {},
        starter=lambda *a, **kw: {'fixture': True}, stopper=lambda lease: stopped.append(lease),
        http=http, sampler_factory=FakeSampler, metadata_reader=lambda: {})
    assert code == 1 and actions == ['reset', 'interact', 'release_one'] and len(stopped) == 1
