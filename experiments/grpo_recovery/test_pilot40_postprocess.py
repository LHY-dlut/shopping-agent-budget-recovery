"""CPU contracts for the pilot40 postprocessor. Model execution is never invoked."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import finish_pilot_session as finish
import model_receipts as receipts
from run_pilot_session import verify_updates
from v9_ablation import verify_nonblocking_updates

HERE = Path(__file__).resolve().parent
BUNDLE = HERE / 'ready-v9'
EP = BUNDLE / 'eval_workspace/experiments/grpo_recovery'
PROTOCOL = EP / 'evaluation/protocol.json'
HIST = HERE / 'checks/gpu3h-20261128-28260/evidence/session/evaluation-chat-v5'


def test_real_v9_proof_gate_with_synthetic_event_stream(tmp_path):
    plan = finish.read(BUNDLE/'plan.json')
    output = tmp_path/'pilot-fixture'
    output.mkdir()
    probe = tmp_path/'optimizer-probe'
    probe.mkdir()
    native, samples = [], []
    for step in range(1, 41):
        family = 'switch' if step % 2 else 'neither'
        rollouts = [{'uid': f'{step}-{group}', 'task_id': step + group,
                     'task_contract': {'case_id': f'pair/{family}'}} for group in (0, 1) for _ in range(4)]
        native.append({'event':'optimizer_step','global_step':step,'rollouts':rollouts,
                       'metrics':{'actor/grad_norm':.25,'actor/lr':1e-5,'quota/trained_ordinary':0,'quota/trained_recovery':2}})
        samples.append({'unix_time':step,'sample_parameters_finite':True,'sample_gradients_finite':True,
                        'sample_delta_l2':.001,'before_sha256':str(step-1),'after_sha256':str(step)})
    (output/'training_diagnostics.jsonl').write_text('\n'.join(map(json.dumps,native)))
    (probe/'optimizer-1.jsonl').write_text('\n'.join(map(json.dumps,samples)))
    path = tmp_path/'v9-run.json'
    proof = dict(synthetic=False, status='REAL_V9_PILOT40_UPDATES_VERIFIED', mode='pilot',
                 required_updates=40, run_id=output.name, plan_sha256=finish.sha(BUNDLE/'plan.json'),
                 model_sha256=plan['model']['weight_sha256'], updates=verify_updates(output,probe,40),
                 quota=verify_nonblocking_updates(output,40))
    finish.save(path, proof)
    finish.verify_pilot40(BUNDLE,output,tmp_path,path)
    for key, value in [('run_id','other'),('required_updates',20),('quota',{}),('synthetic',True)]:
        finish.save(path, dict(proof, **{key:value}))
        with pytest.raises(ValueError):
            finish.verify_pilot40(BUNDLE,output,tmp_path,path)
    finish.save(path,proof)
    (probe/'optimizer-1.jsonl').write_text('\n'.join(map(json.dumps,samples[:-1])))
    with pytest.raises(ValueError,match='40/39'):
        finish.verify_pilot40(BUNDLE,output,tmp_path,path)


def test_registration_and_frozen_service_and_evaluator_consume_same_receipt(tmp_path):
    base = tmp_path/'base'
    adapter = tmp_path/'adapter'
    base.mkdir()
    adapter.mkdir()
    for name in ('model.safetensors','config.json','tokenizer.json','chat_template.jinja'):
        (base/name).write_bytes(b'CPU fixture only')
    (adapter/'adapter_model.safetensors').write_bytes(b'CPU fixture only')
    finish.save(adapter/'adapter_config.json',{'target_modules':['layer.test']})
    manifest = tmp_path/'manifest.json'
    finish.save(manifest,{'model_source':{'weight_sha256':finish.sha(base/'model.safetensors'),'base_revision':'a'*40}})
    diagnostics = tmp_path/'diagnostics.jsonl'
    def write_steps(steps):
        diagnostics.write_text('\n'.join(json.dumps({'event':'optimizer_step','global_step':i}) for i in steps))
    write_steps(range(1,41))
    args=('grpo','pilot40-fixture',base,manifest,adapter,diagnostics)
    with pytest.raises(ValueError,match='update count'):
        receipts.register(*args)  # Historical grpo registration still expects 20.
    receipt = receipts.register(*args,required_updates=40)
    path = tmp_path/'receipt.json'
    finish.save(path,receipt)
    env = dict(os.environ, PYTHONPATH='', PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1')
    bridge = finish.receipt_environment(env,tmp_path,EP)
    # Exercise both real import paths with the exact environment used for the child processes.
    code = """
from pathlib import Path
import sys
import model_receipts as m, evaluate_pilot as evaluation, hf_eval_service as service
assert Path(m.__file__).resolve() == Path(sys.argv[1]).resolve()
assert evaluation.validate_document is m.validate_document and service.verify_files is m.verify_files
receipt=m.read(sys.argv[2])
service.verify_files(receipt)
identity=dict(id=receipt['alias'],receipt_sha256=m.fingerprint(receipt),base_weight_sha256=receipt['base']['weight_sha256'],
              backend='hf-peft',adapter_weight_sha256=receipt['adapter']['weight_sha256'],adapter_applied=True,
              verified_adapter_tensors=1,max_model_len=12288,service_source_sha256=m.sha(service.__file__))
evaluation.validate_loaded_identity(receipt,identity)
identity['adapter_applied']=False
try: evaluation.validate_loaded_identity(receipt,identity)
except ValueError: pass
else: raise AssertionError('missing adapter accepted')
"""
    subprocess.run([sys.executable,'-P','-c',code,str(bridge),str(path)],env=env,cwd=tmp_path,check=True)
    write_steps([1]*40)
    with pytest.raises(ValueError,match='consecutive'):
        receipts.register(*args,required_updates=40)


def test_frozen_evaluator_plan_with_receipt_overlay(tmp_path):
    workspace = tmp_path/'eval_workspace'
    shutil.copytree(EP.parents[1]/'experiments', workspace/'experiments')
    doc = finish.read(PROTOCOL)
    catalog = 'upstream/environments/ShopSimulator/shop_env/data/fine_items_eval_train_all.json.gz'
    for name in [n for n in doc['common']['source_files'] if n.startswith('upstream/')] + [catalog]:
        target = workspace/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE.parents[1]/name,target)
    ep = workspace/'experiments/grpo_recovery'
    env = dict(os.environ,PYTHONPATH='',PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1')
    finish.receipt_environment(env,tmp_path,ep)
    protocol = ep/'evaluation/protocol.json'
    assert finish.sha(protocol)==finish.CHAT_V5_SHA
    result=subprocess.run([sys.executable,'-P',str(ep/'evaluate_pilot.py'),'plan','--protocol',str(protocol)],
                          env=env,check=True,capture_output=True,cwd=tmp_path)
    panels=json.loads(result.stdout)['panels']
    assert {k:v['denominator'] for k,v in panels.items()}=={'old24-home':24,'recovery36-home':36,'recovery36-checkout':36}
    assert {k:v['protocol_id'] for k,v in panels.items()}==finish.read(BUNDLE/'plan.json')['evaluation_protocol_ids']


def test_paired_completion_requires_full_real_coverage_in_all_three_panels():
    doc, summary = finish.read(PROTOCOL), finish.read(HIST/'summary.json')
    finish.verify_chatv5_summary(summary,doc)
    summary['panels']['recovery36-checkout']['arms']['grpo']['all']['complete_results'] -= 1
    with pytest.raises(ValueError, match='incomplete recovery36-checkout/grpo'):
        finish.verify_chatv5_summary(summary,doc)


def test_controller_dispatches_step40_export_registration_and_frozen_evaluation(tmp_path, monkeypatch):
    import quota_session_guard
    from types import SimpleNamespace

    session = tmp_path/'session'
    session.mkdir()
    control = tmp_path/'control'
    control.mkdir()
    finish.save(control/'session.json', {'hard_deadline_unix':finish.time.time()+5300})
    finish.save(control/'owned-jobs.json', {})
    run_id = 'fixture-pilot40'
    calls = []
    monkeypatch.setattr(finish,'verify_pilot40',lambda *args: calls.append(('proof',args)))
    monkeypatch.setattr(quota_session_guard,'register',lambda *args: None)
    monkeypatch.setattr(finish,'verify_base',lambda *args: {'status':'fixture'})
    monkeypatch.setattr(finish,'process_start',lambda pid:1)
    def fake_run(record, argv, **kwargs):
        calls.append((kwargs['name'],argv))
        if kwargs['name']=='paired-grpo-evaluation':
            assert len(list((session/'evaluation-chat-v5').glob('*/sft/*.json'))) == 96
            shutil.copyfile(HIST/'summary.json',session/'evaluation-chat-v5/summary.json')
    class FakeService:
        def __init__(self,argv,**kwargs):
            self.pid=123
            finish.save(Path(argv[argv.index('--load-receipt')+1]),{})
            calls.append(('service',argv))
        def poll(self):
            return 0
    class FixtureRecord:
        def __init__(self, **kwargs): pass
        run = fake_run
        def transition(self, *args): pass
        def artifact(self, *args): pass
    monkeypatch.setitem(sys.modules,'run_control',SimpleNamespace(RunRecord=FixtureRecord))
    monkeypatch.setattr(finish.subprocess,'Popen',FakeService)
    monkeypatch.setattr(sys,'argv',['finish_pilot_session.py','--project',str(tmp_path),'--bundle',str(BUNDLE),
                         '--eval-bundle',str(BUNDLE),'--control',str(control),'--session',str(session),
                         '--run-id',run_id,'--training-proof',str(session/'v9-run.json'),'--execute'])
    finish.main()
    argv=dict(calls)
    assert Path(argv['official-export'][argv['official-export'].index('--checkpoint')+1]).parts[-2:]==('global_step_40','actor')
    reg=argv['register-grpo40-files']
    assert reg[reg.index('--required-updates')+1]=='40'
    for command in ('service','paired-grpo-evaluation'):
        assert '-P' in argv[command] and str(session/'grpo40-model-receipt.json') in argv[command]
    assert str(PROTOCOL) in argv['paired-grpo-evaluation']
    assert finish.read(session/'postprocess.json')['status']=='EXPORTED_AND_EVALUATION_ENTRY_COMPLETED'
