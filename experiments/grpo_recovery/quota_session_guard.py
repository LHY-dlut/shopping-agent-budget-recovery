"""Arm an explicit bounded GPU deadline and register only this session's jobs."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from gpu_session_guard import process_identity
from launch import read,save,sha,verify_payload,frozen_sources


def register(control,bundle,*,now=None,pid=None,identity=process_identity):
    control=Path(control).resolve();info=read(control/'session.json')
    now=time.time() if now is None else now
    if info.get('plan_sha256')!=sha(Path(bundle)/'plan.json') or now>=info['hard_deadline_unix']-900:
        raise ValueError('session guard stale/different bundle or closeout reserve reached')
    guard=read(control/'guard-process.json')
    if identity(guard['pid'])['start_ticks']!=guard['start_ticks']:
        raise ValueError('session deadline guard is no longer the registered process')
    pid=os.getpid() if pid is None else pid
    row=identity(pid)
    jobs=read(control/'owned-jobs.json');jobs[str(pid)]=row
    # Stage controllers run sequentially; use atomic replacement for guard reads.
    temp=control/'owned-jobs.tmp'
    save(temp,jobs);temp.replace(control/'owned-jobs.json')
    return info['hard_deadline_unix']-now-900


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('project','bundle','control'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--minutes',type=int,default=120);p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    if not 30<=a.minutes<=180:p.error('GPU deadline must be within30..180 minutes')
    project,bundle,control=a.project.resolve(),a.bundle.resolve(),a.control.resolve()
    plan=read(bundle/'plan.json');verify_payload(bundle,plan)
    if not a.execute:
        print(json.dumps({'status':'PLANNED','minutes':a.minutes,'guard':'NOT_ARMED','cloud_shutdown':'NOT_REQUESTED'}));return
    if not sys.platform.startswith('linux'):raise ValueError('deadline arming requires reviewed Linux instance')
    frozen_sources(project,plan)
    ready=read(bundle/'cpu-ready.json')
    if ready.get('plan_sha256')!=sha(bundle/'plan.json'):raise ValueError('new bundle CPU_READY missing')
    if shutil.disk_usage(project).free<20*1024**3:raise ValueError('less than20GiB free; do not start GPU work')
    if control.exists():raise ValueError('use a fresh session control directory')
    control.mkdir(parents=True)
    now=time.time()
    save(control/'session.json',{'plan_sha256':sha(bundle/'plan.json'),'started_unix':now,
        'hard_deadline_unix':now+a.minutes*60,'copy_deadline_unix':now+a.minutes*60,
        'deadline_reason':f'authorized {a.minutes}-minute hard deadline','billing':'NOT_QUERIED'})
    save(control/'owned-jobs.json',{})
    save(control/'workload-ready.json',{'cpu_ready_plan_sha256':ready['plan_sha256']})
    with (control/'guard.log').open('wb') as log:
        process=subprocess.Popen([sys.executable,str(bundle/'gpu_session_guard.py'),'--session',str(control)],
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    time.sleep(.2)
    if process.poll() is not None:raise RuntimeError('deadline guard exited during startup')
    save(control/'guard-process.json',{'pid':process.pid,**process_identity(process.pid)})
    print(json.dumps({'status':'DEADLINE_GUARD_ARMED','minutes':a.minutes,'control':str(control),
                      'hard_deadline_unix':now+a.minutes*60,'training':'NOT_STARTED'}))


if __name__=='__main__':main()
