"""Real pinned config/SDK delivery and explicitly synthetic sampling integration."""
from collections import Counter
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import types
from unittest.mock import patch

import pytest

import build_quota_bundle as builder
import launch
import quota_ablation as runner
from quota_postprocess import prepare_baseline
from shopping_grpo.training.grpo.group_quota import BalancedFamilySampler, family, quota_settings, select_quota_groups
from shopping_grpo.training.grpo.dynamic_sampling import select_reward_varying_groups

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]/'upstream'
BUNDLE=Path(os.environ.get('SHOPPING_QUOTA_TEST_BUNDLE',str(HERE/'ready-quota-v7-final'))).resolve()


def plan():return launch.read(BUNDLE/'plan.json')


@pytest.mark.parametrize('mode,updates,cap',[('smoke',2,12),('pilot',20,120)])
def test_actual_pinned_hydra_config_and_native_command_preserve_learning_contract(monkeypatch,mode,updates,cap):
    from scripts.check_grpo_config import compose_training_config
    from scripts.check_grpo_runtime import validate_non_thinking,validate_training_memory_budget,validate_recovery_protocol
    from omegaconf import OmegaConf
    trainer=launch.module(REPO,'train_grpo')
    argv=runner.cli(REPO,BUNDLE,plan(),'quota-中文-空格-path-test',1500,mode)
    native,env,blockers=trainer.plan_command(trainer.parse_args(argv))
    for key,value in env.items():monkeypatch.setenv(key,value)
    composed=compose_training_config(native[5:])
    c=OmegaConf.to_container(composed,resolve=True)
    assert not any(name in sys.modules for name in ('vllm','transformers'))
    validate_non_thinking(c);validate_training_memory_budget(composed);validate_recovery_protocol(composed)
    q=quota_settings(c)
    assert q['targets']=={'ordinary':1,'recovery':1} and q['max_total_generation_batches']==cap
    assert c['trainer']['total_training_steps']==updates and c['trainer']['resume_mode']=='disable'
    assert c['shopping_dynamic_sampling']['max_num_gen_batches']==3
    assert c['shopping_dynamic_sampling']['max_consecutive_skipped_updates']==10
    assert c['actor_rollout_ref']['actor']['optim']['lr']==1e-6
    assert c['algorithm']['norm_adv_by_std_in_grpo'] is False
    assert c['actor_rollout_ref']['actor']['loss_agg_mode']=='token-mean'
    assert c['actor_rollout_ref']['actor']['kl_loss_coef']==.01
    assert c['actor_rollout_ref']['rollout']['n']==4
    assert c['actor_rollout_ref']['rollout']['temperature']==1.
    assert c['data']['max_prompt_length']+c['data']['max_response_length']==12288
    assert Path(c['data']['train_files'])==BUNDLE/'data/train.parquet'
    assert Path(c['actor_rollout_ref']['model']['path']).resolve()==Path(plan()['model']['model_path']).resolve()
    assert any('merged model' in s for s in blockers) # local planning has no real weights


def test_bundle_data_reward_protocol_and_sft_rows_are_exactly_parent(monkeypatch):
    from eval_protocol import load
    p=plan();launch.verify_payload(BUNDLE,p)
    parent=HERE/'ready-metadata-v6'
    old=launch.read(parent/'plan.json')
    for name in builder.HELPERS:assert (BUNDLE/name).read_bytes()==(HERE/name).read_bytes()
    assert p['parent_plan_sha256']==launch.sha(parent/'plan.json')
    assert p['model']==old['model'] and p['data_counts']==old['data_counts']
    for name in old['files']:
        if name.startswith('data/'):
            assert launch.sha(BUNDLE/name)==launch.sha(parent/name)
    protocol=load(HERE/'evaluation/protocol-v5.json',HERE.parents[1])
    assert p['evaluation_protocol_ids']=={k:v['protocol_id'] for k,v in protocol['panels'].items()}
    frozen=BUNDLE/'eval_workspace/experiments/grpo_recovery/evaluation/protocol.json'
    assert frozen.read_bytes()==(HERE/'eval-v5/eval_workspace/experiments/grpo_recovery/evaluation/protocol.json').read_bytes()
    baseline=launch.read(BUNDLE/'baseline-manifest.json')
    assert len(baseline['files'])==192
    for name,value in baseline['files'].items():assert launch.sha(BUNDLE/'baseline'/name)==value
    lock=launch.read(BUNDLE/'ablation-lock.json')
    for name,value in lock['reward_sources_sha256'].items():assert launch.sha(HERE.parents[1]/name)==value
    for name,spec in old['updates'].items():
        if name not in builder.CHANGED:assert p['updates'][name]['after']==spec['after']


def test_archive_excludes_dependency_files_weights_and_credentials_and_checks_all_members():
    archive=BUNDLE/(builder.NAME+'.tar.gz');p=plan()
    with tarfile.open(archive) as tar:
        members=tar.getmembers();assert all(m.isfile() for m in members)
        for member in members:
            name=Path(member.name)
            assert not name.is_absolute() and '..' not in name.parts
            assert name.name not in {'uv.lock','pyproject.toml','id_rsa','id_rsa_autodl_shopping'}
            assert '.venv' not in name.parts and not str(name).endswith(('.safetensors','.bundle'))
            rel='/'.join(name.parts[1:])
            if rel!='plan.json':assert __import__('hashlib').sha256(tar.extractfile(member).read()).hexdigest()==p['files'][rel]


@pytest.mark.parametrize('mode',['smoke','pilot'])
def test_help_and_plan_do_not_import_engines_connect_or_run_training(tmp_path,mode):
    code='''
import importlib.abc,runpy,socket,subprocess,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,*args):
  if fullname.split('.')[0] in {'torch','vllm','transformers','ray','verl'}:raise AssertionError('engine import in planning: '+fullname)
sys.meta_path.insert(0,Block())
socket.create_connection=lambda *a,**k:(_ for _ in ()).throw(AssertionError('network'))
subprocess.Popen=lambda *a,**k:(_ for _ in ()).throw(AssertionError('subprocess'))
sys.path.insert(0,sys.argv[1]);sys.argv=sys.argv[2:]
runpy.run_path(sys.argv[0],run_name='__main__')
'''
    entry=HERE/'quota_ablation.py'
    for args in ([str(entry),'--help'],[str(entry),'run','--project',str(tmp_path/'中文 项目'),
                    '--bundle',str(BUNDLE),'--mode',mode,'--run-id','plan-only']):
        r=subprocess.run([sys.executable,'-c',code,str(HERE),*args],capture_output=True,text=True,encoding='utf-8',
                         env=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8'))
        assert r.returncode==0,r.stderr
        if '--help' not in args:
            value=json.loads(r.stdout);assert value['status']=='PLANNED' and value['execution']=='NOT_RUN'


def test_path_arguments_preserve_spaces_and_chinese_without_shell_splitting(tmp_path):
    bundle=tmp_path/'中文 部署';project=tmp_path/'项目 空格'
    argv=runner.cli(project,bundle,plan(),'safe-run',1500,'pilot')
    assert argv[argv.index('--train-data')+1]==str(bundle/'data/train.parquet')
    assert argv[argv.index('--output')+1]==str(project/'outputs/pilots/grpo-recovery/safe-run')


def test_real_quota_proof_is_separate_from_fixtures_and_stale_sources():
    p=plan();proof={'synthetic':False,'status':'REAL_QUOTA_SMOKE_VERIFIED',
        'updates':{'optimizer_updates':2},'quota':{'status':'ACTUAL_EFFECTIVE_QUOTAS_VERIFIED',
        'optimized_groups':{'ordinary':2,'recovery':2}},'plan_sha256':launch.sha(BUNDLE/'plan.json'),
        'model_sha256':p['model']['weight_sha256']}
    runner.validate_smoke_proof(proof,BUNDLE,p)
    for key,value in [('synthetic',True),('status','PLANNED'),('plan_sha256','x'),('model_sha256','x')]:
        bad=deepcopy(proof);bad[key]=value
        with pytest.raises(ValueError):runner.validate_smoke_proof(bad,BUNDLE,p)


def test_actual_update_verifier_rejects_wrong_families_even_with_optimizer_events(tmp_path):
    events=[]
    for step in range(1,3):
        rows=[{'uid':str(step)+'-o','task_id':1,'task_contract':None} for _ in range(4)]
        rows += [{'uid':str(step)+'-r','task_id':24001,'task_contract':{'case_id':'pair/switch'}} for _ in range(4)]
        events.append({'event':'optimizer_step','global_step':step,'rollouts':rows,
                       'metrics':{'quota/trained_ordinary':1,'quota/trained_recovery':1}})
    file=tmp_path/'training_diagnostics.jsonl'
    def write():file.write_text(''.join(json.dumps(e)+'\n' for e in events),encoding='utf-8')
    write();proof=runner.verify_quota(tmp_path,2)
    assert proof['recovery_cells']=={'switch':2}
    events[0]['rollouts'][4]['task_contract']=None;write()
    with pytest.raises(ValueError):runner.verify_quota(tmp_path,2)


def test_baseline_copy_is_immutable_and_does_not_mix_historical_grpo(tmp_path):
    root=prepare_baseline(BUNDLE,tmp_path)
    assert len(list(root.rglob('*.json')))==96 and len(list(root.rglob('*.gz')))==96
    assert not list(root.glob('*/grpo'))
    changed=next(root.rglob('*.json'));changed.write_text('{}',encoding='utf-8')
    with pytest.raises(ValueError,match='overwrite'):prepare_baseline(BUNDLE,tmp_path)


def test_explicitly_synthetic_config_to_proposal_filter_quota_fixture(tmp_path):
    # This fixture never writes native optimizer-step events or real smoke proof.
    import pyarrow.parquet as pq
    metadata=pq.read_table(BUNDLE/'data/train.parquet',columns=['extra_info']).column(0).to_pylist()
    sampler=BalancedFamilySampler(metadata,{'ordinary':1,'recovery':1},42)
    proposed=list(sampler)[:12]
    counts={'ordinary':0,'recovery':0};pending=[];updates=0;events=[];window=0
    for generation in range(6):
        selected=proposed[2*generation:2*generation+2]
        uids=[f'g{generation}-t{index}' for index in selected for _ in range(4)]
        infos=[metadata[index] for index in selected for _ in range(4)]
        # First window never supplies recovery variation; it must be discarded.
        values=[v for index in selected for v in ([0,0,0,0] if generation<3 and family(metadata[index])=='recovery' else [0,1,0,1])]
        _,stats=select_reward_varying_groups(uids,values)
        accepted,counts,diag=select_quota_groups(stats,infos,{'ordinary':1,'recovery':1},counts,4)
        pending.extend(accepted);window+=1
        events.append({'event':'fixture_generation','synthetic':True,'diagnostic':diag})
        if counts=={'ordinary':1,'recovery':1}:
            updates+=1;events.append({'event':'fixture_update','synthetic':True,'counts':counts.copy()})
            counts={'ordinary':0,'recovery':0};pending=[];window=0
        elif window==3:
            events.append({'event':'fixture_skipped','synthetic':True,'discarded':pending[:]})
            counts={'ordinary':0,'recovery':0};pending=[];window=0
    assert updates==3 and sum(e['event']=='fixture_skipped' for e in events)==1
    result={'status':'SYNTHETIC_SAMPLING_INTEGRATION_PASSED','synthetic':True,'real_training':'NOT_RUN',
            'real_model_scores':None,'fake_optimizer_calls':updates,'events':events}
    out=tmp_path/'fixture-only.json';out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    with pytest.raises(ValueError):runner.validate_smoke_proof(result,BUNDLE,plan())


@pytest.mark.parametrize('exception,status',[(RuntimeError('owned subprocess failed'),'FAILED'),(KeyboardInterrupt(),'CANCELLED')])
def test_quota_entry_propagates_failures_cancellation_and_never_writes_success(tmp_path,monkeypatch,exception,status):
    calls=[]
    fixture_bundle=tmp_path/'bundle';fixture_bundle.mkdir()
    (fixture_bundle/'plan.json').write_bytes((BUNDLE/'plan.json').read_bytes())
    launch.save(fixture_bundle/'cpu-ready.json',{'plan_sha256':launch.sha(fixture_bundle/'plan.json')})
    def failed(*args,**kwargs):
        try:raise exception
        finally:calls.append('owned-environment-cleanup')
    fake=types.SimpleNamespace(
        frozen_sources=lambda *a:None,read=lambda *a:{'plan_sha256':launch.sha(BUNDLE/'plan.json')},
        environment_variables=lambda *a:{'PYTHONPATH':'fixture-only'},smoke=failed)
    spec=types.SimpleNamespace(loader=types.SimpleNamespace(exec_module=lambda module:None))
    monkeypatch.setattr(runner.importlib.util,'spec_from_file_location',lambda *a:spec)
    monkeypatch.setattr(runner.importlib.util,'module_from_spec',lambda *a:fake)
    monkeypatch.setattr(runner.sys,'platform','linux')
    monkeypatch.setattr(runner,'device_sampler',lambda *a:None)
    monkeypatch.setattr(runner.shutil,'copyfile',lambda *a:None)
    import quota_session_guard
    monkeypatch.setattr(quota_session_guard,'register',lambda *a:3600)
    args=types.SimpleNamespace(project=tmp_path/'project',bundle=fixture_bundle,session=tmp_path/'new-session',
        mode='smoke',run_id='fixture-execution-failure',timeout_seconds=30,port=5700,smoke_proof=None,control=tmp_path/'control')
    with patch.dict(os.environ,{},clear=False):
        with pytest.raises(type(exception)):runner.execute(args,plan())
    record=launch.read(args.session/'quota-run.json')
    assert record['status']==status and 'updates' not in record and calls==['owned-environment-cleanup']
    assert record['wall_seconds_including_startup']>=0


def test_quota_entry_refuses_pilot_before_any_model_or_service_without_real_smoke(tmp_path,monkeypatch):
    monkeypatch.setattr(runner.sys,'platform','linux')
    args=types.SimpleNamespace(project=tmp_path/'project',bundle=BUNDLE,session=tmp_path/'new-session',
        mode='pilot',run_id='quota20',timeout_seconds=30,port=5700,smoke_proof=None)
    with pytest.raises(ValueError,match='proof'):runner.execute(args,plan())
    assert not args.session.exists()


def test_partial_collector_backs_up_failure_without_claiming_success_or_shards(tmp_path):
    from collect_quota_results import collect
    project=tmp_path/'project';session=tmp_path/'session';session.mkdir()
    output=project/'outputs/pilots/grpo-recovery/failed-quota';output.mkdir(parents=True)
    launch.save(session/'quota-run.json',{'status':'FAILED','synthetic':False,'error':'no valid recovery signal'})
    (output/'training_diagnostics.jsonl').write_text('{"event":"skipped_update"}\n',encoding='utf-8')
    (output/'global_step_5/actor').mkdir(parents=True)
    (output/'global_step_5/actor/model_world_size_1_rank_0.pt').write_bytes(b'shard fixture excluded')
    receipt=collect(project,BUNDLE,session,'failed-quota',tmp_path/'backup')
    with tarfile.open(receipt['evidence']['file']) as tar:
        names=tar.getnames()
        assert not any(name.endswith('.pt') for name in names)
        record=json.load(tar.extractfile('collection.json'))
        assert record['status']=='PARTIAL_OR_FAILURE_EVIDENCE_BACKUP'
        assert record['training_proof']['status']=='FAILED' and record['checkpoint_inventory']
    assert receipt['adapter'] is None


def test_session_register_rejects_expired_or_reused_pid_and_keeps_other_jobs(tmp_path):
    from quota_session_guard import register
    control=tmp_path/'control';control.mkdir()
    launch.save(control/'session.json',{'plan_sha256':launch.sha(BUNDLE/'plan.json'),'hard_deadline_unix':5000})
    launch.save(control/'owned-jobs.json',{'8':{'start_ticks':80}})
    launch.save(control/'guard-process.json',{'pid':3,'start_ticks':30})
    identity=lambda pid:{'ppid':1,'start_ticks':pid*10}
    assert register(control,BUNDLE,now=100,pid=4,identity=identity)==4000
    assert set(launch.read(control/'owned-jobs.json'))=={'8','4'}
    with pytest.raises(ValueError):register(control,BUNDLE,now=4500,pid=4,identity=identity)
    with pytest.raises(ValueError):register(control,BUNDLE,now=100,pid=4,identity=lambda pid:{'start_ticks':0})
