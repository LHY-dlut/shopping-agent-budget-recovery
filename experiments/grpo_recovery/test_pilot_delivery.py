"""Local acceptance for the repaired deployment, actual-LoRA contract and paired panels."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import types
from unittest.mock import patch

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] / 'upstream'
sys.path[:0] = [str(HERE), str(REPO), str(REPO / 'src')]
import eval_protocol as protocol
import eval_aggregate as reports
import model_receipts as receipts
import hf_eval_service as service
import launch
import backup_adapter as backup


def document():
    return protocol.build()


def receipt(kind='sft'):
    r = {'schema': receipts.SCHEMA, 'kind': kind, 'alias': 'control-sft', 'effective_model': 'merged_sft',
         'base': {k: 'a' * 64 for k in ('weight_sha256', 'config_sha256', 'tokenizer_sha256', 'template_sha256')}, 'adapter': None}
    r['base'].update(path='missing real base', revision='b' * 40)
    if kind != 'sft':
        r.update(effective_model='base_plus_adapter', adapter={'path': 'missing adapter', 'weight_sha256': 'c' * 64, 'config_sha256': 'd' * 64},
                 training={'optimizer_updates': 20 if kind == 'grpo' else 2})
    return r


def identity(r):
    return {'id': r['alias'], 'receipt_sha256': receipts.fingerprint(r), 'base_weight_sha256': r['base']['weight_sha256'],
            'backend': 'hf-peft', 'adapter_weight_sha256': r['adapter']['weight_sha256'] if r['adapter'] else None,
            'adapter_applied': bool(r['adapter']), 'verified_adapter_tensors': 568 if r['adapter'] else 0, 'max_model_len': 12288,
            'service_source_sha256': receipts.sha(HERE / 'hf_eval_service.py')}


def row(panel, arm, task, *, synthetic=True, status='completed', correct=True):
    return {'task_id': task['task_id'], 'source_group': task['source_group'], 'panel': panel['name'],
            'start': panel['start'], 'protocol_id': panel['protocol_id'], 'arm': arm, 'status': status,
            'score': {'correct': correct, 'verdict': 'verified_purchase' if correct else status},
            'model_receipt_sha256': receipts.fingerprint({'arm': arm}), 'environment_id': 'a' * 64,
            'synthetic': synthetic, 'run_id': 'fixture-run', 'policy_actions': 3}


def test_frozen_denominators_and_home_checkout_are_independent():
    d = document()
    assert {k: v['denominator'] for k, v in d['panels'].items()} == {'old24-home': 24, 'recovery36-home': 36, 'recovery36-checkout': 36}
    assert len({p['protocol_id'] for p in d['panels'].values()}) == 3
    assert d['panels']['recovery36-home']['tasks'] == d['panels']['recovery36-checkout']['tasks']
    assert d['common']['extra_budget_guard'] is False
    assert d['common']['context_window'] == 12288


@pytest.mark.parametrize('damage', ['duplicate_old', 'duplicate_recovery', 'source', 'cell', 'brief'])
def test_task_protocol_rejects_malformed_private_or_public_records(monkeypatch, damage):
    original = protocol.lines
    def modified(path):
        rows = original(path)
        name = str(path).replace('\\', '/')
        if damage == 'duplicate_old' and name.endswith('witnesses.private.jsonl'):
            rows.append(deepcopy(rows[0]))
        if name.endswith('fresh.private.jsonl'):
            if damage == 'duplicate_recovery': rows[1] = deepcopy(rows[0])
            if damage == 'source': rows[0]['sources'] = [0]
            if damage == 'cell': rows[0]['cell'] = 'unknown'
        if damage == 'brief' and name.endswith('fresh.public.jsonl'): rows[0]['text'] = 'changed'
        return rows
    monkeypatch.setattr(protocol, 'lines', modified)
    with pytest.raises(ValueError): protocol.task_panels(protocol.WORKSPACE)


def test_missing_failed_timeout_invalid_tasks_stay_in_denominator(tmp_path):
    p = document()['panels']['old24-home']
    rows = {t['task_id']: row(p, 'sft', t, status=s, correct=s == 'completed')
            for t, s in zip(p['tasks'], ('completed', 'timeout', 'invalid_action', 'infrastructure', 'running'))}
    m = reports.metrics(rows, p['tasks'])
    assert m['correct'] == 1 and m['denominator'] == 24 and m['correct_fraction'] == 1/24
    assert m['statuses']['missing'] == 19 and not m['coverage_complete']
    assert m['judge_panel'] is None and m['judge_scope'] == 'deterministic_only'
    empty = reports.metrics({}, p['tasks'])
    assert empty['correct'] is None and empty['correct_fraction'] is None


@pytest.mark.parametrize('damage', ['wrong_panel', 'wrong_start', 'wrong_receipt', 'unknown', 'duplicate', 'mixed_environment', 'mixed_fixture'])
def test_reader_rejects_mixed_or_duplicate_results(tmp_path, damage):
    p = document()['panels']['recovery36-home']
    r = row(p, 'sft', p['tasks'][0])
    name = r['task_id']
    if damage == 'wrong_panel': r['panel'] = 'recovery36-checkout'
    if damage == 'wrong_start': r['start'] = 'checkout'
    if damage == 'wrong_receipt': r['model_receipt_sha256'] = 'changed'
    if damage == 'unknown': r['task_id'] = name = 'unknown'
    (tmp_path / (name + '.json')).write_text(json.dumps(r), encoding='utf-8')
    if damage == 'duplicate': (tmp_path / 'another.json').write_text(json.dumps(r), encoding='utf-8')
    if damage in {'mixed_environment', 'mixed_fixture'}:
        r2 = row(p, 'sft', p['tasks'][1])
        if damage == 'mixed_environment': r2['environment_id'] = 'b' * 64
        else: r2['synthetic'] = False
        (tmp_path / (r2['task_id'] + '.json')).write_text(json.dumps(r2), encoding='utf-8')
    with pytest.raises(ValueError): reports.read_rows(tmp_path, p, 'sft', receipts.fingerprint({'arm': 'sft'}))


def test_paired_source_group_intervals_and_environment_identity():
    p = document()['panels']['recovery36-home']
    a = {t['task_id']: row(p, 'sft', t) for t in p['tasks']}
    b = {t['task_id']: row(p, 'grpo', t) for t in p['tasks']}
    r = reports.paired(a, b, p, draws=200)
    assert r['independent_source_groups'] == 12 and r['cluster_bootstrap_95'] == [0, 0]
    b.pop(p['tasks'][0]['task_id'])
    assert reports.paired(a, b, p)['cluster_bootstrap_95'] is None
    for record in b.values(): record['environment_id'] = 'b' * 64
    with pytest.raises(ValueError, match='index'): reports.paired(a, b, p)


@pytest.mark.parametrize('kind', ['sft', 'grpo', 'grpo_smoke'])
def test_actual_loaded_identity_requires_the_correct_adapter(kind):
    r = receipt(kind)
    assert receipts.validate_loaded_identity(r, identity(r))
    bad = identity(r)
    bad['adapter_applied'] = not bad['adapter_applied']
    with pytest.raises(ValueError): receipts.validate_loaded_identity(r, bad)
    if kind != 'sft':
        bad = identity(r); bad['verified_adapter_tensors'] = 0
        with pytest.raises(ValueError): receipts.validate_loaded_identity(r, bad)
        r['adapter'] = None
        with pytest.raises(ValueError): receipts.validate_document(r)


def test_grpo_receipt_does_not_treat_two_update_smoke_as_twenty():
    r = receipt('grpo'); r['training']['optimizer_updates'] = 2
    with pytest.raises(ValueError, match='update count'): receipts.validate_document(r)
    r = receipt(); r['synthetic'] = True
    with pytest.raises(ValueError, match='fixture'): receipts.verify_files(r)


def test_tensor_verification_checks_all_saved_values_not_just_a_flag(tmp_path, monkeypatch):
    import torch
    from safetensors.torch import save_file
    tensors = {'module.lora_A.weight': torch.tensor([[1., 2.]]), 'module.lora_B.weight': torch.tensor([[3.], [4.]])}
    save_file(tensors, str(tmp_path / 'adapter_model.safetensors'))
    peft = types.ModuleType('peft')
    peft.get_peft_model_state_dict = lambda _: tensors
    monkeypatch.setitem(sys.modules, 'peft', peft)
    assert service.assert_adapter_loaded(object(), tmp_path) == 2
    peft.get_peft_model_state_dict = lambda _: dict(tensors, **{'module.lora_A.weight': torch.zeros(1, 2)})
    with pytest.raises(ValueError, match='differs'): service.assert_adapter_loaded(object(), tmp_path)
    peft.get_peft_model_state_dict = lambda _: {}
    with pytest.raises(ValueError, match='keys'): service.assert_adapter_loaded(object(), tmp_path)


@pytest.mark.parametrize('kind', ['sft', 'grpo', 'grpo_smoke'])
def test_gpu_loader_calls_peft_on_the_requested_adapter_without_merging(monkeypatch, kind):
    r, calls = receipt(kind), []
    model = types.SimpleNamespace(eval=lambda: None, generation_config=types.SimpleNamespace(eos_token_id=248044))
    attached = types.SimpleNamespace(eval=lambda: None, generation_config=types.SimpleNamespace(eos_token_id=248044))
    torch = types.ModuleType('torch')
    torch.cuda = types.SimpleNamespace(is_available=lambda: True)
    torch.bfloat16 = 'bf16'; torch.manual_seed = lambda _: None
    transformers = types.ModuleType('transformers')
    transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **kw: types.SimpleNamespace(eos_token_id=248046))
    transformers.AutoModelForImageTextToText = types.SimpleNamespace(from_pretrained=lambda *a, **kw: model)
    peft = types.ModuleType('peft')
    def attach(base, path, **kw):
        calls.append((base, path, kw)); return attached
    peft.PeftModel = types.SimpleNamespace(from_pretrained=attach)
    parser = types.ModuleType('verl.experimental.agent_loop.tool_parser')
    parser.ToolParser = types.SimpleNamespace(get_tool_parser=lambda *a: object())
    for name, value in [('torch', torch), ('transformers', transformers), ('peft', peft),
                        ('verl.experimental.agent_loop.tool_parser', parser)]:
        monkeypatch.setitem(sys.modules, name, value)
    monkeypatch.setattr(service, 'verify_files', lambda value: value)
    monkeypatch.setattr('importlib.metadata.version', lambda name: '0.8.0')
    checked = []
    monkeypatch.setattr(service, 'assert_adapter_loaded', lambda m, p: checked.append((m, p)) or 568)
    backend = service.HfPeftBackend(r)
    if kind == 'sft':
        assert backend.model is model and not calls and not checked and not backend.identity['adapter_applied']
    else:
        assert backend.model is attached and calls == [(model, r['adapter']['path'], {'is_trainable': False, 'local_files_only': True})]
        assert checked == [(attached, r['adapter']['path'])]
        assert backend.identity['adapter_applied'] and backend.identity['verified_adapter_tensors'] == 568


@pytest.mark.parametrize('updates', [0, 19, 20, 21])
def test_twenty_effective_updates_gate_never_accepts_generated_or_skipped_batches(tmp_path, monkeypatch, updates):
    from scripts import train_grpo as trainer
    training = tmp_path / 'training-data'; training.write_text('test record')
    diagnostic = tmp_path / 'training_diagnostics.jsonl'
    diagnostic.write_text('\n'.join(json.dumps({'event': e}) for e in ['generation_batch'] * 30 + ['skipped_update'] * 10 + ['optimizer_step'] * updates))
    a = trainer.parse_args(['--profile', 'baseline', '--required-updates', '20'])
    env = {'GRPO_MODEL_PATH': 'not loaded', 'GRPO_TRAIN_FILE': str(training), 'GRPO_VAL_FILE': str(training),
           'GRPO_OUTPUT_DIR': str(tmp_path / 'run'), 'SHOPSIM_BASE_URL': 'not contacted', 'SHOPPING_GRPO_DIAGNOSTICS_PATH': str(diagnostic)}
    states = []
    class Record:
        data = {'config': {}}
        def __init__(self, **kw): pass
        def run(self, *a, **kw): pass
        def artifact(self, *a, **kw): pass
        def transition(self, state, **kw): states.append(state)
    monkeypatch.setattr(trainer, 'parse_args', lambda: a)
    monkeypatch.setattr(trainer, 'plan_command', lambda _: (['fake'] * 5, env, []))
    monkeypatch.setattr(trainer, 'literal_ray_environment', lambda cmd, env: (cmd, {}))
    monkeypatch.setattr(trainer, 'RunRecord', Record)
    if updates == 20:
        trainer.main(); assert states[-1] == 'SUCCEEDED'
    else:
        with pytest.raises(SystemExit, match='expected 20'): trainer.main()
        assert states[-1] == 'FAILED'


def test_pilot_plan_is_fresh_sft_train1129_and_exact20_not_smoke():
    plan = launch.read(HERE / 'ready-http-v2/plan.json')
    cli = launch.training_arguments(REPO, HERE, plan, 'unique-pilot20', 1800, 5700, 'pilot')
    assert cli[cli.index('--train-data') + 1].endswith('train.parquet')
    assert cli[cli.index('--required-updates') + 1] == '20'
    assert cli[cli.index('--model') + 1] == plan['model']['model_path']
    assert 'mix-20261125-1856/control/merged' in cli[cli.index('--model') + 1]
    assert '--smoke' not in cli and 'outputs/pilots/grpo-recovery' in cli[cli.index('--output') + 1].replace('\\', '/')
    assert all('lora_adapter' not in v for v in cli)


def test_real_pinned_hydra_pilot_composition():
    import os
    from scripts.train_grpo import parse_args, plan_command
    plan = launch.read(HERE / 'ready-http-v2/plan.json')
    cli = launch.training_arguments(REPO, HERE, plan, 'pilot-offline', 1800, 5700, 'pilot')
    # The bundle's data folder is HERE/data. Missing model is deliberately plannable.
    command, env, blockers = plan_command(parse_args(cli))
    env['PYTHONPATH'] = os.pathsep.join((str(REPO), str(REPO / 'src'), str(HERE / '.deps')))
    done = subprocess.run([sys.executable, str(REPO / 'scripts/check_grpo_config.py'), *command[5:]], env=env, capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr
    cfg = json.loads(done.stdout[done.stdout.index('{\n'):])['config']
    assert cfg['trainer']['total_training_steps'] == 20 and cfg['trainer']['save_freq'] == 5
    assert cfg['trainer']['max_actor_ckpt_to_keep'] == 1 and cfg['trainer']['test_freq'] == -1
    assert cfg['actor_rollout_ref']['rollout']['n'] == 4 and cfg['actor_rollout_ref']['rollout']['temperature'] == 1.0
    assert cfg['actor_rollout_ref']['rollout']['max_model_len'] == 12288
    assert cfg['algorithm']['norm_adv_by_std_in_grpo'] is False
    assert done.returncode == 0 and blockers  # Windows/no real weights: not execution approval.


@pytest.mark.parametrize('file,args', [('evaluate_pilot.py', ['--help']), ('hf_eval_service.py', ['--receipt', 'missing.json']),
                                     ('model_receipts.py', ['--help']), ('backup_adapter.py', ['--host', 'example.invalid', '--port', '22', '--identity', 'missing', '--destination', '中文 空格/adapter.tar.gz'])])
def test_help_and_plans_import_no_model_or_network(file, args):
    wrapper = "import builtins,runpy,sys; old=builtins.__import__; " + \
        "exec(\"def guarded(n,*a,**kw):\\n if n.split('.')[0] in {'torch','transformers','vllm','verl','peft','socket'}: raise AssertionError(n)\\n return old(n,*a,**kw)\"); " + \
        "builtins.__import__=guarded; sys.path.insert(0,sys.argv[1]); sys.argv=sys.argv[2:]; runpy.run_path(sys.argv[0],run_name='__main__')"
    # http.server imports socket to define classes, but opens no connection. The
    # service imports no model engines; network activity is tested independently.
    wrapper = wrapper.replace("'peft','socket'", "'peft'")
    process = subprocess.run([sys.executable, '-c', wrapper, str(HERE), str(HERE / file), *args], capture_output=True, text=True, encoding='utf-8', timeout=30)
    assert process.returncode == 0, process.stdout + process.stderr


def test_backup_plan_resume_success_and_corrupt_partial(tmp_path, monkeypatch):
    data = b'adapter archive test fixture'
    monkeypatch.setattr(backup, 'EXPECTED_BYTES', len(data))
    import hashlib
    monkeypatch.setattr(backup, 'EXPECTED_SHA', hashlib.sha256(data).hexdigest())
    target = tmp_path / '中文 空格/adapter.tar.gz'
    assert backup.backup('example.invalid', 22, 'key', target)['status'] == 'PLANNED'
    target.parent.mkdir()
    partial = target.with_suffix('.gz.partial'); partial.write_bytes(data[:5])
    def runner(argv, **kwargs):
        batch = Path(argv[argv.index('-b') + 1]).read_text(encoding='utf-8')
        assert batch.startswith('reget ') and '中文 空格' in batch
        assert '-oStrictHostKeyChecking=yes' in argv and partial.stat().st_size == 5
        partial.write_bytes(data)
        return types.SimpleNamespace(returncode=0, stderr='')
    assert backup.backup('example.invalid', 22, 'key', target, execute=True, runner=runner)['status'] == 'BACKUP_VERIFIED'
    assert target.read_bytes() == data and not partial.exists()
    assert backup.backup('example.invalid', 22, 'key', target, execute=True)['status'] == 'ALREADY_VERIFIED'
    target.unlink(); partial.write_bytes(b'x' * len(data))
    bad = lambda *a, **kw: types.SimpleNamespace(returncode=0, stderr='')
    with pytest.raises(ValueError, match='checksum'): backup.backup('example.invalid', 22, 'key', target, execute=True, runner=bad)
    assert partial.exists() and not target.exists()


@pytest.mark.parametrize('failure', ['exit', 'timeout', 'cancel'])
def test_backup_failure_preserves_partial_and_never_marks_success(tmp_path, failure):
    target = tmp_path / 'adapter.tar.gz'
    part = target.with_suffix('.gz.partial'); part.write_bytes(b'partial')
    def runner(*a, **kw):
        if failure == 'timeout': raise subprocess.TimeoutExpired(a[0], 1)
        if failure == 'cancel': raise KeyboardInterrupt()
        return types.SimpleNamespace(returncode=7, stderr='simulated transfer failure')
    with pytest.raises((RuntimeError, subprocess.TimeoutExpired, KeyboardInterrupt)):
        backup.backup('example.invalid', 22, 'key', target, execute=True, runner=runner)
    assert part.read_bytes() == b'partial' and not target.exists()


def test_backup_decodes_real_utf8_child_output_on_windows(tmp_path, monkeypatch):
    payload = b'fixture archive'
    import hashlib
    monkeypatch.setattr(backup, 'EXPECTED_BYTES', len(payload))
    monkeypatch.setattr(backup, 'EXPECTED_SHA', hashlib.sha256(payload).hexdigest())
    target = tmp_path / '中文 日志/adapter.tar.gz'
    def runner(argv, **kwargs):
        target.with_suffix('.gz.partial').write_bytes(payload)
        assert kwargs['encoding'] == 'utf-8' and kwargs['errors'] == 'replace'
        done = subprocess.run([sys.executable, '-c', "import sys; sys.stdout.buffer.write('\\u8d2d\\u7269\\u9002\\u914d\\u5668'.encode('utf-8'))"], **kwargs)
        assert done.stdout == '购物适配器'
        return done
    result = backup.backup('example.invalid', 22, 'key', target, execute=True, runner=runner)
    assert result['status'] == 'BACKUP_VERIFIED' and target.read_bytes() == payload


def test_service_handler_with_fake_backend():
    from io import BytesIO
    class Backend:
        identity = {'synthetic': True}
        def complete(self, payload):
            if payload.get('bad'): raise ValueError('invalid fixture request')
            return {'model': 'fixture', 'choices': []}
    handler = service.handler_for(Backend())
    h = object.__new__(handler)
    replies = []
    h.reply = lambda code, value: replies.append((code, value))
    h.path = '/v1/models'; h.do_GET()
    assert replies[-1] == (200, {'data': [{'synthetic': True}]})
    for body, expected in ((b'{}', 200), (b'{"bad":true}', 400), (b'not json', 400)):
        h.path, h.headers, h.rfile = '/v1/chat/completions', {'Content-Length': str(len(body))}, BytesIO(body)
        h.do_POST(); assert replies[-1][0] == expected


def test_interrupted_copy_restores_original_file(tmp_path, monkeypatch):
    project, bundle = tmp_path / '中文 项目', tmp_path / 'bundle'
    project.mkdir(); (bundle / 'patches').mkdir(parents=True)
    source = project / 'source.py'; source.write_text('existing local change')
    patch_source = bundle / 'patches/source.py'; patch_source.write_text('approved repair')
    (bundle / 'plan.json').write_text('{}')
    plan = {'protected_config': {}, 'updates': {'source.py': {'before': launch.sha(source), 'after': launch.sha(patch_source)}}}
    original_copy = launch.shutil.copyfile
    def interrupted(src, dst):
        if Path(src) == patch_source:
            Path(dst).write_text('partial copy')
            raise KeyboardInterrupt('simulated cancellation in copy')
        return original_copy(src, dst)
    monkeypatch.setattr(launch.shutil, 'copyfile', interrupted)
    with pytest.raises(KeyboardInterrupt): launch.apply_updates(project.resolve(), bundle, plan)
    assert source.read_text() == 'existing local change'


def test_bind_failure_happens_before_loading_any_model(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['hf_eval_service.py', '--receipt', 'not-read.json', '--load-receipt', str(tmp_path / 'not-written.json'), '--execute'])
    def busy(*a, **kw): raise OSError('fixture busy port')
    monkeypatch.setattr(service, 'ThreadingHTTPServer', busy)
    monkeypatch.setattr(service, 'HfPeftBackend', lambda *a: pytest.fail('model load before port check'))
    with pytest.raises(OSError, match='busy port'): service.main()
    assert not (tmp_path / 'not-written.json').exists()


def test_actual_local_http_adapter_identity_and_error_cleanup():
    import threading
    from urllib.error import HTTPError
    from urllib.request import Request, build_opener, ProxyHandler
    r = receipt('grpo'); r['synthetic'] = True
    card = identity(r)
    class Backend:
        identity = card
        def complete(self, payload):
            if payload.get('model') != r['alias']: raise ValueError('wrong fixture model')
            return {'model': r['alias'], 'choices': [{'message': {'role': 'assistant', 'content': 'fixture only'}}]}
    server = service.ThreadingHTTPServer(('127.0.0.1', 0), service.handler_for(Backend()))
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=.05))
    thread.start()
    client = build_opener(ProxyHandler({}))
    address = 'http://127.0.0.1:' + str(server.server_address[1])
    try:
        with client.open(address + '/v1/models', timeout=3) as response:
            loaded = json.load(response)['data'][0]
        assert receipts.validate_loaded_identity(r, loaded)['adapter_applied'] is True
        payload = json.dumps({'model': r['alias']}).encode()
        with client.open(Request(address + '/v1/chat/completions', data=payload), timeout=3) as response:
            assert json.load(response)['model'] == r['alias']
        with pytest.raises(HTTPError) as error:
            client.open(Request(address + '/v1/chat/completions', data=b'{"model":"wrong"}'), timeout=3)
        assert error.value.code == 400
        error.value.close()
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=3)
    assert not thread.is_alive() and server.socket.fileno() == -1


def test_fixture_aggregate_is_explicit_and_has_no_incomplete_effect(tmp_path):
    d = document(); p = d['panels']['old24-home']
    output = tmp_path / 'fixtures/report'
    for arm in ('sft', 'grpo'):
        target = output / p['name'] / arm; target.mkdir(parents=True)
        r = row(p, arm, p['tasks'][0])
        (target / (r['task_id'] + '.json')).write_text(json.dumps(r), encoding='utf-8')
    report = reports.aggregate(output, d)
    assert report['scope'] == 'SCRIPTED_FIXTURE_NO_MODEL_SCORES'
    assert report['paired']['old24-home']['grpo_minus_sft'] is None
    assert report['pooled_home_checkout_score'] is None
    assert 'SCRIPTED_FIXTURE_NO_MODEL_SCORES' in (output / 'REPORT.md').read_text()
    assert report['panels']['old24-home']['arms']['sft']['all']['denominator'] == 24


def test_reviewed_v3_archive_parent_fingerprints_and_plans(tmp_path):
    from build_next_bundle import build, NAME
    import tarfile
    destination = tmp_path / '中文 上机包'
    result = build(destination)
    plan = launch.read(destination / 'plan.json')
    old = launch.read(HERE / 'ready-http-v2/plan.json')
    assert result['status'] == 'LOCAL_BUNDLE_VERIFIED'
    assert plan['parent_plan_sha256'] == launch.sha(HERE / 'ready-http-v2/plan.json')
    assert plan['pilot']['required_optimizer_updates'] == 20 and plan['pilot']['auto_start'] is False
    assert plan['protected_config'] == old['protected_config']
    for name in old['updates']:
        assert plan['updates'][name]['before'] == old['updates'][name]['after']
    assert plan['updates']['scripts/train_grpo.py']['after'] == launch.sha(REPO / 'scripts/train_grpo.py')
    launch.verify_payload(destination, plan)
    with tarfile.open(destination / (NAME + '.tar.gz')) as archive:
        names = archive.getnames()
        assert len(names) == result['members']
        assert not any(n.endswith(('.safetensors', '.bin', '.pt', 'uv.lock', 'pyproject.toml')) for n in names)
        assert not any('/.venv/' in n or '/.deps/' in n or '/.git/' in n for n in names)
    for action in ('verify', 'pilot'):
        done = subprocess.run([sys.executable, str(destination / 'launch.py'), action, '--project', str(REPO)], capture_output=True, text=True, encoding='utf-8', timeout=30)
        assert done.returncode == 0, done.stderr
        if action == 'pilot':
            planned = json.loads(done.stdout)
            assert planned['status'] == 'PLANNED' and planned['gpu'] == 'NOT_RUN'
            assert planned['argv'][planned['argv'].index('--required-updates') + 1] == '20'
    # Archived side-workspace source hashes must reproduce the local protocol.
    # Copy only the protocol's existing upstream inputs; do not need symlink
    # privileges on Windows or any model/data regeneration.
    import shutil
    workspace = destination / 'eval_workspace'
    d = document()
    source_files = [n for n in d['common']['source_files'] if n.startswith('upstream/')]
    source_files.append('upstream/environments/ShopSimulator/shop_env/data/fine_items_eval_train_all.json.gz')
    for name in source_files:
        target = workspace / name; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(protocol.WORKSPACE / name, target)
    assert protocol.load(workspace / 'experiments/grpo_recovery/evaluation/protocol.json', workspace) == d
