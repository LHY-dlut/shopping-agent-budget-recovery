"""CPU fixture regressions for the actual incomplete-clone/disk failure."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from check_clone_readiness import check, MINIMUM_FREE


def fixture(tmp_path):
    p, b = tmp_path / '中文 项目', tmp_path / 'bundle'
    p.mkdir(); b.mkdir()
    def write(path, content):
        path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(content)
        return hashlib.sha256(content).hexdigest()
    protected = write(p / 'uv.lock', b'fixture lock, not server config')
    source = write(p / 'src/actions.py', b'fixture source')
    data = write(b / 'data.json', b'fixture data')
    model = p / 'synthetic-model'
    weight = write(model / 'model.safetensors', b'non-model fixture bytes; never deserialized')
    protocol = {'common': {'source_files': {'upstream/src/actions.py': source}}}
    write(b / 'eval_workspace/experiments/grpo_recovery/evaluation/protocol.json', json.dumps(protocol).encode())
    plan = {'protected_config': {'uv.lock': protected}, 'updates': {'src/actions.py': {'after': source}},
            'files': {'data.json': data}, 'model': {'model_path': str(model), 'weight_sha256': weight, 'base_revision': 'a' * 40}}
    write(b / 'plan.json', json.dumps(plan).encode())
    return p, b


def run(p, b, free=MINIMUM_FREE + 1024**3, **kw):
    return check(p, b, copy_confirmed=True, disk_usage=lambda _: SimpleNamespace(free=free), quiet_seconds=0, **kw)


def test_complete_fixture_is_files_only_not_model_load(tmp_path):
    r = run(*fixture(tmp_path))
    assert r['status'] == 'FILES_AND_SPACE_READY_RUNTIME_NOT_RUN' and r['model_loaded'] == 'NOT_RUN'


@pytest.mark.parametrize('free', [208896, 5233909760, MINIMUM_FREE - 1])
def test_real_observed_low_space_never_passes(tmp_path, free):
    r = run(*fixture(tmp_path), free=free)
    assert r['status'] == 'BLOCKED' and any('20 GiB' in s for s in r['issues'])
    assert r['full_model_hash'] == 'NOT_RUN_PREREQUISITES_BLOCKED'


def test_source_missing_is_blocked_even_with_stale_cpu_ready(tmp_path):
    p, b = fixture(tmp_path); (p / 'src/actions.py').unlink()
    (b / 'cpu-ready.json').write_text('{"status":"CPU_READY_GPU_NOT_RUN"}')
    r = run(p, b)
    assert any('missing' in s and 'actions.py' in s for s in r['issues'])


def test_changing_disk_detected_without_accepting_clone_as_complete(tmp_path):
    p, b = fixture(tmp_path); values = iter([MINIMUM_FREE + 2 * 1024**3, MINIMUM_FREE + 1024**3])
    r = check(p, b, copy_confirmed=True, disk_usage=lambda _: SimpleNamespace(free=next(values)), quiet_seconds=0)
    assert any('still changing' in s for s in r['issues'])


def test_operator_copy_confirmation_does_not_replace_file_checks(tmp_path):
    p, b = fixture(tmp_path)
    r = check(p, b, copy_confirmed=False, disk_usage=lambda _: SimpleNamespace(free=MINIMUM_FREE * 2), quiet_seconds=0)
    assert r['status'] == 'FILES_AND_SPACE_READY_RUNTIME_NOT_RUN'
    assert r['copy_completion_confirmed'] is False
    assert r['readiness_scope'] == 'required_experiment_files_and_disk_only'
    (b / 'data.json').write_bytes(b'partially copied')
    assert any('checksum differs' in s for s in run(p, b)['issues'])


def test_wrong_model_bytes_are_rejected_without_loading(tmp_path):
    p, b = fixture(tmp_path); (p / 'synthetic-model/model.safetensors').write_bytes(b'incomplete')
    r = run(p, b)
    assert r['full_model_hash'] == 'FAILED' and r['model_loaded'] == 'NOT_RUN'
