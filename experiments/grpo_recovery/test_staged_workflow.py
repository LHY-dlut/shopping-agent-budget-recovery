"""Tiny, explicitly synthetic filesystem/transport fixtures; no SSH or training."""
from copy import deepcopy
import json
from pathlib import Path
import shlex
import subprocess
import tempfile
import types

import pytest

import full_checkpoint as full
import checkpoint_backup_client as client
import staged_gpu_smoke as gpu


@pytest.fixture
def saved(tmp_path):
    project=(tmp_path/'server').resolve();run='quota-smoke-fixture'
    checkpoint=full.checked_root(project,run)
    for name in full.REQUIRED:
        p=checkpoint/name;p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(b'{}' if name.endswith('.json') else b'TINY_SYNTHETIC_NOT_MODEL:'+name.encode())
    session=project/'outputs/audit/quota-stage-fixture';smoke=session/'smoke';(smoke/'optimizer-probe').mkdir(parents=True)
    events=[]
    for step in (1,2):
        rows=[{'uid':str(step)+'-o','task_id':1,'task_contract':None} for _ in range(4)]
        rows += [{'uid':str(step)+'-r','task_id':23421,'task_contract':{'case_id':'fixture/switch'}} for _ in range(4)]
        events.append({'event':'optimizer_step','global_step':step,'rollouts':rows,
                       'metrics':{'actor/grad_norm':.1,'actor/lr':1e-6,'quota/trained_ordinary':1,'quota/trained_recovery':1}})
    (checkpoint.parent/'training_diagnostics.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in events),encoding='utf-8')
    probes=[{'unix_time':step,'sample_parameters_finite':True,'sample_gradients_finite':True,'sample_delta_l2':.01,
             'before_sha256':str(step),'after_sha256':str(step+1)} for step in (1,2)]
    (smoke/'optimizer-probe/optimizer-fixture.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in probes),encoding='utf-8')
    proof={'synthetic':False,'fixture_notice':'unit test only; never an experiment artifact',
           'status':'REAL_QUOTA_SMOKE_VERIFIED','run_id':run,'plan_sha256':'a'*64,'model_sha256':'b'*64,
           'updates':{'optimizer_updates':2,'adamw_measurements':2},'quota':{'optimized_groups':{'ordinary':2,'recovery':2}}}
    full.save(smoke/'quota-run.json',proof)
    ticket={'schema':'quota-smoke-full-backup-ticket-v1','status':'REAL_TWO_UPDATE_SMOKE_CHECKPOINT_SAVED',
            'synthetic':False,'fixture_notice':'tiny files only','run_id':run,'checkpoint':str(checkpoint),
            'proof':str(smoke/'quota-run.json'),'proof_sha256':full.sha(smoke/'quota-run.json'),
            'plan_sha256':'a'*64,'base_weight_sha256':'b'*64}
    full.save(session/'backup-ticket.json',ticket)
    manifest=full.make_manifest(project,session/'backup-ticket.json')
    return types.SimpleNamespace(project=project,root=checkpoint,run=run,session=session,manifest=manifest)


def network_manifest(saved):
    manifest=deepcopy(saved.manifest)
    expected='/root/autodl-tmp/shopping-agent/outputs/pilots/grpo-recovery/'+saved.run+'/global_step_2'
    manifest['checkpoint']=manifest['ticket']['checkpoint']=expected
    manifest['ticket']['proof']='/root/autodl-tmp/shopping-agent/outputs/audit/quota-stage-fixture/smoke/quota-run.json'
    manifest['manifest_id']=full.fingerprint({k:v for k,v in manifest.items() if k!='manifest_id'})
    return manifest


@pytest.fixture
def ssh_files():
    with tempfile.TemporaryDirectory(prefix='checkpoint-protocol-fixture-') as temp:
        root=Path(temp);key=root/'key';known=root/'known_hosts'
        key.write_text('fixture_not_a_real_private_key');known.write_text('fixture_public_host_key')
        yield key,known


def test_manifest_has_every_full_component_and_hash_without_loading_model(saved):
    m=saved.manifest;full.validate_manifest(m)
    assert set(full.REQUIRED)==set(m['files']) and m['file_count']==12
    assert m['total_bytes']==sum((saved.root/n).stat().st_size for n in full.REQUIRED)
    assert m['torch_load']==m['full_state_resume']=='NOT_RUN'


@pytest.mark.parametrize('member',['data.pt','actor/optim_world_size_1_rank_0.pt','actor/extra_state_world_size_1_rank_0.pt',
                                  'actor/model_world_size_1_rank_0.pt','actor/huggingface/tokenizer.json'])
def test_missing_component_is_not_an_adapter_only_full_backup(saved,member):
    (saved.root/member).unlink()
    with pytest.raises(ValueError,match='incomplete'):full.inventory(saved.root)


@pytest.mark.parametrize('name',['../outside','/absolute','C:/key','actor/../model','actor\\model','actor/evil\nfile','actor/x:stream'])
def test_nonportable_paths_rejected(name):
    with pytest.raises(ValueError):full.safe_relative(name)


def test_manifest_corruption_or_fixture_ticket_cannot_pass(saved):
    m=deepcopy(saved.manifest);m['files']['data.pt']['sha256']='c'*64
    with pytest.raises(ValueError,match='fingerprint'):full.validate_manifest(m)
    m=deepcopy(saved.manifest);m['ticket']['synthetic']=True
    m['manifest_id']=full.fingerprint({k:v for k,v in m.items() if k!='manifest_id'})
    with pytest.raises(ValueError,match='fixture'):full.validate_manifest(m)


def test_old_smoke_or_pilot_checkpoint_cannot_be_released(tmp_path):
    for run in ('grpo-smoke-20261126-2108','grpo20-20261128T043453-metadatafix','../../outside'):
        with pytest.raises(ValueError):full.checked_root(tmp_path,run)


def test_plan_backup_does_not_connect(saved,ssh_files,tmp_path):
    key,known=ssh_files
    def forbidden(*a,**k):raise AssertionError('unexpected network')
    result=client.download(network_manifest(saved),tmp_path/'本地 完整备份','example.invalid',22,key,known,runner=forbidden)
    assert result['status']=='PLANNED' and result['source_deletion']=='NEVER_DONE_BY_DOWNLOAD'
    assert not (tmp_path/'本地 完整备份').exists()


def sftp_runner(saved,*,interrupt=False,corrupt=False):
    calls=[]
    def runner(argv,**kwargs):
        assert argv[0]=='sftp' and '-oStrictHostKeyChecking=yes' in argv
        batch=Path(argv[argv.index('-b')+1]).read_text(encoding='utf-8')
        command,source,destination=shlex.split(batch)
        assert command=='reget' and not Path(destination).is_absolute() and destination.isascii()
        relative=source.split('/global_step_2/',1)[1];data=(saved.root/relative).read_bytes()
        target=Path(kwargs['cwd'])/destination;target.parent.mkdir(parents=True,exist_ok=True)
        offset=target.stat().st_size if target.exists() else 0;calls.append((relative,offset))
        if interrupt and len(calls)==1:
            target.write_bytes(data[:max(1,len(data)//2)])
            raise subprocess.TimeoutExpired(argv,1)
        if corrupt:target.write_bytes(b'x'*len(data))
        else:
            with target.open('ab') as stream:stream.write(data[offset:])
        return types.SimpleNamespace(returncode=0,stderr='')
    return runner,calls


def test_full_backup_resume_unicode_paths_atomic_commit_and_hashes(saved,ssh_files,tmp_path):
    key,known=ssh_files;runner,calls=sftp_runner(saved,interrupt=True)
    destination=tmp_path/'中文 空格'/'full backups'
    m=network_manifest(saved)
    result=client.download(m,destination,'example.invalid',22,key,known,execute=True,file_timeout=1,runner=runner)
    assert result['status']=='LOCAL_FULL_CHECKPOINT_VERIFIED' and result['files_verified']==12
    assert calls[0][1]==0 and calls[1][1]>0
    final=destination/saved.run;assert final.is_dir() and not final.with_name(saved.run+'.partial').exists()
    assert full.verify_local(final,m)['bytes_verified']==m['total_bytes']
    assert saved.root.exists() # download never releases the remote source
    progress=full.read(final/'transfer-progress.json')
    assert progress['attempts'][0]['status']=='TIMEOUT_PARTIAL_RETAINED'
    def forbidden(*a,**k):raise AssertionError('completed files should not transfer again')
    again=client.download(m,destination,'example.invalid',22,key,known,execute=True,runner=forbidden)
    assert again['download_state']=='ALREADY_PRESENT_REVERIFIED'


def test_corrupt_transfer_is_retained_but_never_committed(saved,ssh_files,tmp_path):
    key,known=ssh_files;runner,_=sftp_runner(saved,corrupt=True);destination=tmp_path/'backups'
    with pytest.raises(ValueError,match='hash/size'):
        client.download(network_manifest(saved),destination,'example.invalid',22,key,known,execute=True,runner=runner)
    assert not (destination/saved.run).exists()
    stage=destination/(saved.run+'.partial');assert list(stage.rglob('*.partial'))
    assert full.read(stage/'transfer-progress.json')['status']=='HASH_FAILED_PARTIAL_RETAINED'
    assert saved.root.exists()


def local_copy(saved,tmp_path):
    import shutil
    backup=tmp_path/saved.run;shutil.copytree(saved.root,backup/'files')
    full.save(backup/'manifest.json',saved.manifest)
    ack=full.verify_local(backup,saved.manifest);full.save(backup/'local-backup-receipt.json',ack)
    return backup,ack


def test_release_default_plans_and_requires_complete_local_ack(saved,tmp_path):
    backup,ack=local_copy(saved,tmp_path/'local')
    output=saved.project/'outputs/audit/release'
    result=full.release_source(saved.project,saved.manifest,ack,output)
    assert result['status']=='RELEASE_PLANNED' and saved.root.exists()
    bad=dict(ack,bytes_verified=1)
    with pytest.raises(ValueError):full.release_source(saved.project,saved.manifest,bad,output,execute=True)
    assert saved.root.exists()


def test_only_new_source_released_after_full_backup_and_old_checkpoints_survive(saved,tmp_path):
    backup,ack=local_copy(saved,tmp_path/'local')
    old=saved.project/'outputs/pilots/grpo-recovery/old-run/global_step_20/actor/model.pt'
    old.parent.mkdir(parents=True);old.write_bytes(b'protected historical checkpoint')
    result=full.release_source(saved.project,saved.manifest,ack,saved.project/'outputs/audit/release',execute=True)
    assert result['status']=='NEW_SMOKE_REMOTE_COPY_RELEASED_LOCAL_FULL_BACKUP_RETAINED'
    assert not saved.root.exists() and old.read_bytes()==b'protected historical checkpoint'
    assert full.verify_local(backup,saved.manifest)['files_verified']==12


def test_source_mutation_after_backup_prevents_release(saved,tmp_path):
    _,ack=local_copy(saved,tmp_path/'local');(saved.root/'data.pt').write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed'):
        full.release_source(saved.project,saved.manifest,ack,saved.project/'outputs/audit/release',execute=True)
    assert saved.root.exists()


def test_guard_control_contains_pid_identity_and45_minute_deadline(tmp_path,monkeypatch):
    bundle=tmp_path/'bundle';bundle.mkdir();(bundle/'plan.json').write_text('{}')
    monkeypatch.setattr(gpu.subprocess,'Popen',lambda *a,**k:types.SimpleNamespace(pid=42,poll=lambda:None))
    monkeypatch.setattr(gpu,'process_identity',lambda pid:{'ppid':1,'start_ticks':123})
    monkeypatch.setattr(gpu.time,'sleep',lambda _:None)
    control=tmp_path/'control';assert gpu.arm_guard(bundle,control,2700)==42
    state=full.read(control/'session.json')
    assert state['guard_pid']==42 and state['hard_deadline_unix']==2700
    assert full.read(control/'guard-process.json')['start_ticks']==123


def test_controller_command_is_two_update_only_not_pilot(tmp_path):
    argv=gpu.commands(tmp_path,tmp_path,tmp_path,tmp_path,'quota-smoke-fixture')
    assert argv[argv.index('--mode')+1]=='smoke' and argv[argv.index('--timeout-seconds')+1]=='1500'
    assert '--smoke-proof' not in argv
    assert gpu.HARD_SECONDS==2700 and gpu.TRAIN_SECONDS==1500 and gpu.OUTER_SECONDS==1800


def test_local_recheck_prevents_source_release_when_backup_changed(saved,ssh_files,tmp_path):
    key,known=ssh_files;runner,_=sftp_runner(saved);destination=tmp_path/'backups'
    m=network_manifest(saved);client.download(m,destination,'example.invalid',22,key,known,execute=True,runner=runner)
    final=destination/saved.run;(final/'files/data.pt').write_bytes(b'corrupt after prior green receipt')
    def forbidden(*a,**k):raise AssertionError('no network after local corruption')
    with pytest.raises(ValueError,match='mismatch'):
        client.release_verified(final,'example.invalid',22,key,known,execute=True,runner=forbidden)
    assert saved.root.exists()


@pytest.mark.parametrize('outcome', ['failure','cancel'])
def test_smoke_failure_or_cancel_records_evidence_shuts_down_and_never_runs_pilot(tmp_path,monkeypatch,outcome):
    import launch,quota_session_guard
    project=tmp_path/'project';bundle=tmp_path/'bundle';bundle.mkdir();project.mkdir()
    base=project/'base';base.mkdir();(base/'model.safetensors').write_bytes(b'tiny fixture, no real GPU')
    full.save(bundle/'plan.json',{'model':{'model_path':str(base),'weight_sha256':full.sha(base/'model.safetensors')}})
    parent=full.sha(bundle/'plan.json');full.save(bundle/'cpu-ready.json',{'plan_sha256':parent})
    monkeypatch.setattr(gpu,'PARENT_PLAN',parent);monkeypatch.setattr(gpu.sys,'platform','linux')
    monkeypatch.setattr(launch,'verify_payload',lambda *a:None);monkeypatch.setattr(launch,'frozen_sources',lambda *a:None)
    monkeypatch.setattr(quota_session_guard,'register',lambda *a:3600)
    monkeypatch.setattr(gpu.shutil,'disk_usage',lambda *a:types.SimpleNamespace(free=25*1024**3))
    def arm(bundle,control,deadline):control.mkdir(parents=True);return 42
    monkeypatch.setattr(gpu,'arm_guard',arm)
    monkeypatch.setattr(gpu.subprocess,'run',lambda *a,**k:types.SimpleNamespace(stdout='NVIDIA RTX PRO 6000, 97887 MiB\n'))
    calls=[]
    class Child:
        pid=123
        def wait(self,timeout):
            if outcome=='cancel':raise KeyboardInterrupt()
            return 1
        def poll(self):return 1
    def popen(argv,**kwargs):calls.append(argv);return Child()
    monkeypatch.setattr(gpu.subprocess,'Popen',popen)
    cleanup=[];shutdown=[]
    monkeypatch.setattr(gpu,'owned_cleanup',lambda *a:cleanup.append(True))
    monkeypatch.setattr(gpu,'shutdown',lambda *a:shutdown.append(a))
    def archive(project,bundle,session,run_id,status):
        full.save(session/'small-evidence-downloaded.json',{'sha256':'a'*64})
        return {'sha256':'a'*64,'status':status}
    monkeypatch.setattr(gpu,'archive_small',archive)
    args=types.SimpleNamespace(project=project,bundle=bundle,session=project/'outputs/audit/stage',
                               run_id='quota-smoke-fixture',deadline_unix=None)
    with pytest.raises(SystemExit):gpu.execute(args)
    state=full.read(args.session/'stage.json')
    assert state['run_status']==('CANCELLED' if outcome=='cancel' else 'FAILED')
    assert state['pilot']==state['export']==state['evaluation']=='NOT_RUN'
    assert len(calls)==len(cleanup)==len(shutdown)==1
    assert calls[0][calls[0].index('--mode')+1]=='smoke'
    assert not (args.session/'backup-ticket.json').exists()


@pytest.mark.parametrize('entry,args',[
    ('staged_gpu_smoke.py',['--project','missing','--bundle','missing','--session','missing','--run-id','quota-smoke-fixture']),
    ('checkpoint_backup_server.py',['manifest','--output','missing']),
])
def test_planning_imports_no_model_engines_and_runs_no_subprocess(entry,args):
    import os,sys
    here=Path(__file__).resolve().parent
    code='''
import importlib.abc,runpy,subprocess,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,*a):
  if fullname.split('.')[0] in {'torch','vllm','verl','transformers','ray'}:raise AssertionError('engine '+fullname)
sys.meta_path.insert(0,Block());subprocess.Popen=lambda *a,**k:(_ for _ in ()).throw(AssertionError('subprocess'))
sys.path.insert(0,sys.argv[1]);sys.argv=sys.argv[2:];runpy.run_path(sys.argv[0],run_name='__main__')
'''
    r=subprocess.run([sys.executable,'-c',code,str(here),str(here/entry),*args],capture_output=True,text=True,
                     encoding='utf-8',env=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8'))
    assert r.returncode==0,r.stderr
    assert json.loads(r.stdout)['status']=='PLANNED'
