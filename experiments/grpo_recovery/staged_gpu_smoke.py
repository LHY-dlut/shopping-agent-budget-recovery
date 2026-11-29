"""One bounded quota smoke, small evidence, shutdown; full backup is no-card work.

Planning is the default. No pilot, export, evaluation or full-checkpoint hash /
transfer is started here. The independent guard is armed before model work.
"""
import argparse
from datetime import datetime,timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time

from full_checkpoint import inventory,checked_root,read,save,sha
from gpu_session_guard import process_identity,shutdown

PARENT_PLAN='c8dbf7a90533f7e52bbd59f355ea8efadb8e4da37ae9de42f482e0b36ebb72df'
HARD_SECONDS=2700
TRAIN_SECONDS=1500
OUTER_SECONDS=1800


def commands(project,bundle,session,control,run_id):
    return [str(project/'.venv/bin/python'),str(bundle/'quota_ablation.py'),'run','--project',str(project),
        '--bundle',str(bundle),'--mode','smoke','--run-id',run_id,'--session',str(session/'smoke'),
        '--control',str(control),'--timeout-seconds',str(TRAIN_SECONDS),'--execute']


def arm_guard(bundle,control,deadline):
    control.mkdir(parents=True)
    info={'plan_sha256':sha(bundle/'plan.json'),'started_unix':time.time(),'hard_deadline_unix':deadline,
          'copy_deadline_unix':deadline,'deadline_reason':'authorized45-minute quota-smoke-only deadline','billing':'NOT_QUERIED'}
    save(control/'session.json',info);save(control/'owned-jobs.json',{})
    save(control/'workload-ready.json',{'scope':'controller starts from deployed CPU_READY; GPU prechecks follow'})
    with (control/'guard.log').open('wb') as log:
        guard=subprocess.Popen([sys.executable,str(Path(__file__).with_name('gpu_session_guard.py')),'--session',str(control)],
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    time.sleep(.2)
    if guard.poll() is not None:raise RuntimeError('independent deadline guard failed to start')
    identity=process_identity(guard.pid);save(control/'guard-process.json',{'pid':guard.pid,**identity})
    info['guard_pid']=guard.pid;save(control/'session.json',info)
    return guard.pid


def owned_cleanup(bundle,control):
    # Existing implementation checks start_ticks and protects this driver,
    # its parent and guard. It never uses a global pkill pattern.
    spec=importlib.util.spec_from_file_location('staged_owned_cleanup',bundle/'finish_pilot_session.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.cleanup_owned(control)


def create_ticket(project,bundle,session,run_id):
    from run_pilot_session import verify_updates
    from quota_ablation import verify_quota,validate_smoke_proof
    plan=read(bundle/'plan.json');proof=read(session/'smoke/quota-run.json')
    validate_smoke_proof(proof,bundle,plan)
    output=project/'outputs/pilots/grpo-recovery'/run_id
    verify_updates(output,session/'smoke/optimizer-probe',required_updates=2);verify_quota(output,2)
    checkpoint=checked_root(project,run_id);files=inventory(checkpoint)
    ticket={'schema':'quota-smoke-full-backup-ticket-v1','status':'REAL_TWO_UPDATE_SMOKE_CHECKPOINT_SAVED',
        'synthetic':False,'run_id':run_id,'checkpoint':str(checkpoint),'proof':str(session/'smoke/quota-run.json'),
        'proof_sha256':sha(session/'smoke/quota-run.json'),'plan_sha256':sha(bundle/'plan.json'),
        'base_weight_sha256':plan['model']['weight_sha256'],'files_saved_inventory':files,
        'bytes_to_backup':sum(row['bytes'] for row in files.values()),'full_file_hash':'DEFERRED_TO_NO_CARD',
        'checkpoint_reload':'NOT_RUN','full_state_resume':'NOT_RUN','pilot':'NOT_RUN'}
    save(session/'backup-ticket.json',ticket)
    return ticket


def archive_small(project,bundle,session,run_id,status):
    files={}
    for path in session.rglob('*'):
        if path.is_file() and not path.is_symlink() and path.suffix in {'.json','.jsonl','.log','.py'} and path.stat().st_size<8*1024**2:
            files['session/'+path.relative_to(session).as_posix()]=path
    output=project/'outputs/pilots/grpo-recovery'/run_id
    for name in ('training_diagnostics.jsonl','entry-result.json'):
        if (output/name).is_file():files['training/'+name]=output/name
    for record in (project/'outputs/runs').glob('*/run.json'):
        if read(record).get('config',{}).get('output')==str(output):
            for path in record.parent.rglob('*'):
                if path.is_file() and path.suffix in {'.json','.log'} and path.stat().st_size<8*1024**2:
                    files['native/'+record.parent.name+'/'+path.relative_to(record.parent).as_posix()]=path
    for name in ('plan.json','cpu-ready.json'):files['deployment/'+name]=bundle/name
    archive=session/'gpu-smoke-small-evidence.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for name,path in sorted(files.items()):tar.add(path,arcname=name,recursive=False)
    receipt={'status':status,'file':str(archive),'sha256':sha(archive),'bytes':archive.stat().st_size,'members':len(files),
             'full_checkpoint_transfer':'DEFERRED_TO_NO_CARD','pilot':'NOT_RUN'}
    save(session/'small-evidence-receipt.json',receipt)
    return receipt


def execute(a):
    if not sys.platform.startswith('linux'):raise ValueError('execution requires the reviewed GPU instance')
    project,bundle,session=a.project.resolve(),a.bundle.resolve(),a.session.resolve()
    if not session.is_relative_to(project/'outputs/audit'):raise ValueError('smoke controller must stay in project outputs/audit')
    if a.deadline_unix is not None and not math.isfinite(a.deadline_unix):raise ValueError('finite absolute deadline required')
    if session.exists():raise ValueError('new smoke controller session required')
    session.mkdir(parents=True);control=session/'control'
    start=time.time();deadline=min(a.deadline_unix or start+HARD_SECONDS,start+HARD_SECONDS)
    if deadline-start<TRAIN_SECONDS+1020:raise ValueError('less than42 minutes available for declared smoke/closeout bounds')
    state={'schema':'staged-quota-smoke-controller-v1','status':'STARTING','run_id':a.run_id,
           'run_status':'RUNNING',
           'started_utc':datetime.now(timezone.utc).isoformat(),'hard_deadline_unix':deadline,
           'pilot':'NOT_RUN','export':'NOT_RUN','evaluation':'NOT_RUN','full_checkpoint_backup':'DEFERRED_TO_NO_CARD'}
    save(session/'stage.json',state)
    armed=False
    previous_handler=signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        arm_guard(bundle,control,deadline);armed=True
        sys.path.insert(0,str(bundle))
        from launch import verify_payload,frozen_sources
        from quota_session_guard import register
        register(control,bundle)
        if sha(bundle/'plan.json')!=PARENT_PLAN:raise ValueError('wrong reviewed quota-v7 plan')
        plan=read(bundle/'plan.json');verify_payload(bundle,plan);frozen_sources(project,plan)
        ready=read(bundle/'cpu-ready.json')
        if ready['plan_sha256']!=PARENT_PLAN:raise ValueError('CPU_READY stale')
        if shutil.disk_usage(project).free<20*1024**3:raise ValueError('less than20GiB for standalone smoke')
        hardware=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],
                                capture_output=True,text=True,timeout=15,check=True)
        state['gpu']=hardware.stdout.strip()
        if len(hardware.stdout.strip().splitlines())!=1:raise ValueError('this recipe requires the reviewed single GPU')
        if 'RTX PRO 6000' not in state['gpu']:raise ValueError('GPU differs from the reviewed96GB RTX PRO6000 recipe')
        memory=re.search(r',\s*(\d+)\s*MiB',state['gpu'])
        if not memory or int(memory[1])<90000:raise ValueError('the reviewed96GB GPU capacity is required')
        if sha(Path(plan['model']['model_path'])/'model.safetensors')!=plan['model']['weight_sha256']:
            raise ValueError('canonical mixed-SFT start differs')
        state['status']='RUNNING_TWO_UPDATE_SMOKE';save(session/'stage.json',state)
        argv=commands(project,bundle,session,control,a.run_id);state['command']=argv
        env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',UV_OFFLINE='1',PYTHONUTF8='1',
                 PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1',RAY_USAGE_STATS_ENABLED='0')
        with (session/'smoke-controller.log').open('wb') as log:
            child=subprocess.Popen(argv,cwd=project,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            state['child_pid']=child.pid;save(session/'stage.json',state)
            try:code=child.wait(timeout=min(OUTER_SECONDS,deadline-time.time()-900))
            except BaseException:
                if child.poll() is None:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=5)
                raise
        if code:raise RuntimeError('two-update entry exited '+str(code))
        ticket=create_ticket(project,bundle,session,a.run_id)
        state.update(status='REAL_TWO_UPDATE_SMOKE_PASSED_FULL_BACKUP_PENDING',run_status='SUCCEEDED',checkpoint=ticket['checkpoint'],
                     checkpoint_bytes=ticket['bytes_to_backup'])
    except KeyboardInterrupt:
        state.update(status='CANCELLED_NO_AUTOMATIC_RETRY',run_status='CANCELLED',error='user/session cancellation')
    except BaseException as exc:
        import traceback
        traceback.print_exc();state.update(status='FAILED_NO_AUTOMATIC_RETRY',
            run_status='FAILED' if 'command' in state else 'BLOCKED',error=repr(exc))
    finally:
        if armed:
            try:owned_cleanup(bundle,control)
            except Exception as exc:state['owned_cleanup_error']=repr(exc)
        state['finished_utc']=datetime.now(timezone.utc).isoformat();save(session/'stage.json',state)
        try:
            receipt=archive_small(project,bundle,session,a.run_id,state['status'])
            print(json.dumps(receipt),flush=True)
            # Normal orchestration downloads the small archive immediately and
            # acknowledges its SHA. If disconnected, wait at most60s then stop
            # GPU anyway; full checkpoint/evidence remain on the data disk.
            until=min(time.time()+60,deadline-30)
            while time.time()<until:
                ack=session/'small-evidence-downloaded.json'
                if ack.exists() and read(ack).get('sha256')==receipt['sha256']:break
                time.sleep(2)
        finally:
            try:shutdown(control,'two-step-only GPU phase complete; full backup deferred to no-card')
            finally:signal.signal(signal.SIGTERM,previous_handler)
    if state['run_status']!='SUCCEEDED':raise SystemExit(1)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('project','bundle','session'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--run-id',required=True);parser.add_argument('--deadline-unix',type=float)
    parser.add_argument('--execute',action='store_true');a=parser.parse_args()
    if not re.fullmatch(r'quota-smoke-[A-Za-z0-9_-]+',a.run_id):parser.error('new quota-smoke run ID required')
    if not a.execute:
        print(json.dumps({'status':'PLANNED','hard_cap_minutes':45,'training_timeout_minutes':25,
            'outer_entry_cap_minutes':30,'mode':'TWO_UPDATES_ONLY','pilot':'NOT_RUN','full_backup':'NO_CARD_NEXT_PHASE',
            'argv':commands(a.project,a.bundle,a.session,a.session/'control',a.run_id)},indent=2))
    else:execute(a)
