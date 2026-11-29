"""Resumable per-file SFTP full-checkpoint backup; default plans without network."""
import argparse
import json
import math
import os
from pathlib import Path,PurePosixPath
import re
import shutil
import shlex
import subprocess
import tempfile

from full_checkpoint import read,save,sha,validate_manifest,verify_local


def quote(value):
    value=str(value).replace('\\','/')
    if any(c in value for c in ('\n','\r','\0','"')):raise ValueError('unsafe SFTP path')
    return '"'+value+'"'


def ssh_options(host,port,identity,known_hosts):
    if not re.fullmatch(r'[A-Za-z0-9.-]+',host) or not 0<int(port)<65536:raise ValueError('invalid SSH endpoint')
    # OpenSSH option parser needs an ASCII path without spaces. The caller can
    # copy the public known_hosts file into the standard temporary directory.
    known=Path(known_hosts).resolve()
    if not str(known).isascii() or any(c.isspace() for c in str(known)):
        raise ValueError('use an ASCII no-space public known_hosts path')
    return ['-oBatchMode=yes','-oIdentitiesOnly=yes','-oStrictHostKeyChecking=yes',
            '-oUserKnownHostsFile='+known.as_posix(),'-oConnectTimeout=15',
            '-oServerAliveInterval=15','-oServerAliveCountMax=2','-i',str(Path(identity))]


def remote_root(manifest):
    run=manifest['run_id']
    if not re.fullmatch(r'quota-smoke-[A-Za-z0-9_-]+',run):raise ValueError('not a new quota smoke')
    expected='/root/autodl-tmp/shopping-agent/outputs/pilots/grpo-recovery/'+run+'/global_step_2'
    if manifest['checkpoint']!=expected or manifest['ticket']['checkpoint']!=expected:
        raise ValueError('full backup is limited to the exact new smoke checkpoint')
    return expected


def download(manifest,destination,host,port,identity,known_hosts,*,execute=False,
             file_timeout=1800,attempts=3,runner=subprocess.run):
    validate_manifest(manifest);source=remote_root(manifest)
    if not 0<file_timeout<=3600 or attempts not in (1,2,3):raise ValueError('bounded transfer timeout/attempts required')
    destination=Path(destination).resolve();final=destination/manifest['run_id'];stage=destination/(manifest['run_id']+'.partial')
    options=ssh_options(host,port,identity,known_hosts)
    result={'status':'PLANNED','source':source,'destination':str(final),'files':manifest['file_count'],
            'bytes':manifest['total_bytes'],'resume':'per-file .partial/reget','network':'NOT_RUN',
            'model_load':'NOT_RUN','training':'NOT_RUN','source_deletion':'NEVER_DONE_BY_DOWNLOAD'}
    if not execute:return result
    if not Path(identity).is_file() or not Path(known_hosts).is_file():raise ValueError('existing SSH key and pinned known_hosts required')
    destination.mkdir(parents=True,exist_ok=True)
    if final.exists():
        saved=read(final/'manifest.json')
        if saved['manifest_id']!=manifest['manifest_id']:raise ValueError('existing backup belongs to a different manifest')
        receipt=verify_local(final,manifest);save(final/'local-backup-receipt.json',receipt)
        return dict(receipt,download_state='ALREADY_PRESENT_REVERIFIED')
    if stage.exists():
        if stage.is_symlink() or read(stage/'manifest.json')['manifest_id']!=manifest['manifest_id']:
            raise ValueError('staging backup belongs to a different source')
    else:
        stage.mkdir();save(stage/'manifest.json',manifest)
    if stage.resolve()!=stage or not stage.is_relative_to(destination) or not final.is_relative_to(destination):
        raise ValueError('local checkpoint backup paths escape destination')
    files=stage/'files';files.mkdir(exist_ok=True)
    existing=0
    for name,spec in manifest['files'].items():
        path=files/name;partial=path.with_suffix(path.suffix+'.partial')
        if path.is_symlink() or partial.is_symlink() or path.resolve()!=path or partial.resolve()!=partial:
            raise ValueError('local checkpoint symlink')
        if path.exists():
            if path.stat().st_size!=spec['bytes'] or sha(path)!=spec['sha256']:raise ValueError('existing completed file differs')
            existing+=path.stat().st_size
        elif partial.exists():
            if partial.stat().st_size>spec['bytes']:raise ValueError('partial file exceeds source size')
            existing+=partial.stat().st_size
    needed=max(0,manifest['total_bytes']-existing)+2*1024**3
    if shutil.disk_usage(destination).free<needed:raise ValueError('local disk lacks remaining full backup plus2GiB reserve')
    state={'status':'DOWNLOADING','manifest_id':manifest['manifest_id'],'completed':[],'attempts':[],
           'network':'EXECUTED_SFTP_ONLY','training':'NOT_RUN'}
    save(stage/'transfer-progress.json',state)
    for name,spec in sorted(manifest['files'].items()):
        path=files/name;path.parent.mkdir(parents=True,exist_ok=True)
        if path.resolve()!=path:raise ValueError('local checkpoint parent changed')
        if path.exists():
            state['completed'].append(name);save(stage/'transfer-progress.json',state);continue
        partial=path.with_suffix(path.suffix+'.partial')
        # Relative ASCII SFTP destination + cwd set by CreateProcessW avoids
        # passing a Chinese/space-containing workspace path through OpenSSH.
        relative=partial.relative_to(stage).as_posix()
        batch='reget '+quote(source+'/'+name)+' '+quote(relative)+'\n'
        last_error=None
        for attempt in range(1,attempts+1):
            with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',newline='\n',suffix='.sftp',delete=False) as f:
                f.write(batch);batch_file=Path(f.name)
            entry={'file':name,'attempt':attempt};state['attempts'].append(entry)
            try:
                command=['sftp',*options,'-P',str(port),'-b',str(batch_file),'root@'+host]
                p=runner(command,cwd=stage,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=file_timeout,check=False)
                entry.update(exit_code=p.returncode,stderr=p.stderr[-1500:])
                if p.returncode:last_error=RuntimeError('SFTP failed for '+name)
                else:last_error=None
            except subprocess.TimeoutExpired as exc:
                entry['status']='TIMEOUT_PARTIAL_RETAINED';last_error=exc
            finally:
                batch_file.unlink(missing_ok=True);save(stage/'transfer-progress.json',state)
            if last_error is None:break
        if last_error is not None:
            state['status']='TRANSFER_FAILED_PARTIAL_RETAINED';save(stage/'transfer-progress.json',state);raise last_error
        if not partial.is_file() or partial.stat().st_size!=spec['bytes'] or sha(partial)!=spec['sha256']:
            state['status']='HASH_FAILED_PARTIAL_RETAINED';save(stage/'transfer-progress.json',state)
            raise ValueError('checkpoint transfer hash/size mismatch: '+name)
        partial.replace(path);state['completed'].append(name);save(stage/'transfer-progress.json',state)
    # This reads every complete file again; source removal is a distinct phase.
    receipt=verify_local(stage,manifest);save(stage/'local-backup-receipt.json',receipt)
    state['status']='FULL_LOCAL_FILES_VERIFIED';save(stage/'transfer-progress.json',state)
    if not stage.resolve().is_relative_to(destination) or final.exists():raise ValueError('local commit path changed')
    stage.rename(final)
    receipt=verify_local(final,manifest);save(final/'local-backup-receipt.json',receipt)
    return receipt


def release_verified(backup,host,port,identity,known_hosts,*,tools='/root/autodl-tmp/quota-staged-smoke-v1',
                     execute=False,runner=subprocess.run):
    backup=Path(backup).resolve();manifest=read(backup/'manifest.json');validate_manifest(manifest)
    if backup.name!=manifest['run_id'] or read(backup/'local-backup-receipt.json').get('status')!='LOCAL_FULL_CHECKPOINT_VERIFIED':
        raise ValueError('a committed full-backup directory/receipt is required before release')
    remote_root(manifest);options=ssh_options(host,port,identity,known_hosts)
    if not re.fullmatch(r'/[A-Za-z0-9_./-]+',tools) or '..' in PurePosixPath(tools).parts:raise ValueError('unsafe tools path')
    proof=PurePosixPath(manifest['ticket']['proof'])
    if not str(proof).startswith('/root/autodl-tmp/shopping-agent/outputs/audit/') or '..' in proof.parts:
        raise ValueError('source proof must remain in the new experiment audit tree')
    root=str(proof.parent.parent)
    tag=manifest['manifest_id'][:16]
    remote_manifest=root+'/full-backup-release-manifest-'+tag+'.json'
    remote_ack=root+'/local-full-backup-ack-'+tag+'.json'
    remote_output=root+'/full-backup-release-'+tag
    argv=['/root/miniconda3/bin/python3.12',tools+'/checkpoint_backup_server.py','release',
          '--manifest',remote_manifest,'--ack',remote_ack,'--output',remote_output,'--execute']
    result={'status':'PLANNED','action':'RELEASE_ONLY_NEW_SMOKE_REMOTE_COPY',
            'checkpoint':manifest['checkpoint'],'local_backup':str(backup),
            'manifest_id':manifest['manifest_id'],'argv':argv,'network':'NOT_RUN','training':'NOT_RUN'}
    if not execute:return result
    # Re-read every local byte immediately before authorizing removal remotely.
    ack=verify_local(backup,manifest);save(backup/'local-backup-receipt.json',ack)
    with tempfile.TemporaryDirectory(prefix='checkpoint-release-') as temp:
        temp=Path(temp);save(temp/'manifest.json',manifest);save(temp/'ack.json',ack)
        batch='put "manifest.json" '+quote(remote_manifest)+'\nput "ack.json" '+quote(remote_ack)+'\n'
        (temp/'batch.sftp').write_text(batch,encoding='utf-8')
        p=runner(['sftp',*options,'-P',str(port),'-b',str(temp/'batch.sftp'),'root@'+host],cwd=temp,
                 capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=120,check=False)
        if p.returncode:raise RuntimeError('full-backup acknowledgment upload failed: '+p.stderr[-1000:])
    command=' '.join(shlex.quote(value) for value in argv)
    p=runner(['ssh',*options,'-p',str(port),'root@'+host,command],capture_output=True,text=True,
             encoding='utf-8',errors='replace',timeout=1800,check=False)
    if p.returncode:raise RuntimeError('source release failed or incomplete: '+p.stderr[-1500:])
    q=runner(['ssh',*options,'-p',str(port),'root@'+host,'cat '+shlex.quote(remote_output+'/release-receipt.json')],
             capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=30,check=False)
    if q.returncode:raise RuntimeError('source release receipt download failed')
    receipt=json.loads(q.stdout)
    if receipt.get('status')!='NEW_SMOKE_REMOTE_COPY_RELEASED_LOCAL_FULL_BACKUP_RETAINED' or receipt.get('manifest_id')!=manifest['manifest_id']:
        raise ValueError('source release receipt does not match the complete backup')
    save(backup/'remote-release-receipt.json',receipt)
    return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('download','release'),nargs='?',default='download')
    parser.add_argument('--manifest',type=Path);parser.add_argument('--destination',type=Path,required=True)
    parser.add_argument('--host',required=True);parser.add_argument('--port',type=int,required=True)
    parser.add_argument('--identity',type=Path,required=True);parser.add_argument('--known-hosts',type=Path,required=True)
    parser.add_argument('--execute',action='store_true');parser.add_argument('--file-timeout',type=int,default=1800)
    args=parser.parse_args()
    if args.action=='download':
        if not args.manifest:parser.error('download requires --manifest')
        result=download(read(args.manifest),args.destination,args.host,args.port,args.identity,args.known_hosts,
                        execute=args.execute,file_timeout=args.file_timeout)
    else:
        result=release_verified(args.destination,args.host,args.port,args.identity,args.known_hosts,execute=args.execute)
    print(json.dumps(result,ensure_ascii=False,indent=2))
