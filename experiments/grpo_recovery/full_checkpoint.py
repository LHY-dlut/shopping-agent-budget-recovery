"""Full files-only checkpoint inventory/backup protocol; never torch.load()."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path,PurePosixPath
import re
import shutil

REQUIRED=(
    'data.pt','actor/model_world_size_1_rank_0.pt','actor/optim_world_size_1_rank_0.pt',
    'actor/extra_state_world_size_1_rank_0.pt','actor/fsdp_config.json','actor/lora_train_meta.json',
    'actor/huggingface/config.json','actor/huggingface/generation_config.json',
    'actor/huggingface/chat_template.jinja','actor/huggingface/tokenizer_config.json',
    'actor/huggingface/tokenizer.json','actor/huggingface/processor_config.json',
)


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def save(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.pending')
    with temporary.open('w',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    temporary.replace(path)


def safe_relative(name):
    if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*',name):
        raise ValueError('unsafe/nonportable checkpoint member')
    path=PurePosixPath(name)
    if path.is_absolute() or any(part in {'.','..'} for part in path.parts):raise ValueError('checkpoint path traversal')
    return name


def checked_root(project,run_id):
    if not re.fullmatch(r'quota-smoke-[A-Za-z0-9_-]+',run_id):
        raise ValueError('only a newly created quota-smoke run is eligible; no historical runs')
    project=Path(project).resolve();root=project/'outputs/pilots/grpo-recovery'/run_id/'global_step_2'
    if root.resolve()!=root or not root.resolve().is_relative_to(project/'outputs/pilots/grpo-recovery'):
        raise ValueError('checkpoint root escapes project or follows a symlink')
    return root


def inventory(root,*,hash_files=False):
    root=Path(root).resolve()
    if not root.is_dir():raise ValueError('completed checkpoint directory missing')
    files={}
    for path in sorted(root.rglob('*')):
        if path.is_symlink() or path.resolve()!=path:raise ValueError('checkpoint symlink is not permitted')
        if not path.is_file():continue
        relative=safe_relative(path.relative_to(root).as_posix());before=path.stat()
        if before.st_size<=0:raise ValueError('empty checkpoint member: '+relative)
        row={'bytes':before.st_size}
        if hash_files:
            row['sha256']=sha(path);after=path.stat()
            if (before.st_ino,before.st_size,before.st_mtime_ns)!=(after.st_ino,after.st_size,after.st_mtime_ns):
                raise ValueError('checkpoint changed during hashing')
        files[relative]=row
    if not set(REQUIRED)<=set(files):raise ValueError('incomplete full-state checkpoint: '+str(sorted(set(REQUIRED)-set(files))))
    for name in REQUIRED:
        if name.endswith('.json'):read(root/name)
    return files


def validate_ticket(ticket,project):
    if (ticket.get('schema')!='quota-smoke-full-backup-ticket-v1' or ticket.get('synthetic') is not False
        or ticket.get('status')!='REAL_TWO_UPDATE_SMOKE_CHECKPOINT_SAVED'):
        raise ValueError('a real completed two-update checkpoint ticket is required')
    root=checked_root(project,ticket['run_id'])
    if ticket.get('checkpoint')!=str(root):raise ValueError('ticket checkpoint path differs')
    for key in ('plan_sha256','proof_sha256','base_weight_sha256'):
        if not re.fullmatch('[0-9a-f]{64}',str(ticket.get(key,''))):raise ValueError('unresolved ticket hash: '+key)
    return root


def make_manifest(project,ticket_path):
    """Run in no-card mode after a GPU-generated ticket; hash every saved byte."""
    project=Path(project).resolve();ticket_path=Path(ticket_path).resolve();ticket=read(ticket_path)
    root=validate_ticket(ticket,project)
    proof_path=Path(ticket['proof'])
    if proof_path.resolve()!=proof_path or not proof_path.is_relative_to(project/'outputs/audit'):
        raise ValueError('proof path is outside this experiment audit tree')
    if sha(proof_path)!=ticket['proof_sha256']:raise ValueError('smoke proof changed')
    proof=read(proof_path)
    if (proof.get('synthetic') is not False or proof.get('status')!='REAL_QUOTA_SMOKE_VERIFIED'
        or proof.get('run_id')!=ticket['run_id'] or proof.get('plan_sha256')!=ticket['plan_sha256']
        or proof.get('model_sha256')!=ticket['base_weight_sha256']
        or proof.get('updates',{}).get('optimizer_updates')!=2
        or proof.get('updates',{}).get('adamw_measurements')!=2
        or proof.get('quota',{}).get('optimized_groups')!={'ordinary':2,'recovery':2}):
        raise ValueError('source proof is incomplete or belongs to another run')
    # The GPU controller already independently checked native events/AdamW.
    # Recompute their gates using stdlib-only existing helpers when available.
    from run_pilot_session import verify_updates
    from quota_ablation import verify_quota
    session=proof_path.parent;output=root.parent
    verify_updates(output,session/'optimizer-probe',required_updates=2);verify_quota(output,2)
    before=inventory(root)
    identities={n:(p.stat().st_ino,p.stat().st_size,p.stat().st_mtime_ns) for n in before for p in [root/n]}
    files=inventory(root,hash_files=True)
    if before!={n:{'bytes':v['bytes']} for n,v in files.items()}:raise ValueError('checkpoint inventory changed')
    if set(inventory(root))!=set(files) or any((p.stat().st_ino,p.stat().st_size,p.stat().st_mtime_ns)!=identities[n]
                                             for n in files for p in [root/n]):
        raise ValueError('checkpoint changed after individual file hashing')
    value={'schema':'full-checkpoint-file-manifest-v1','status':'FULL_FILE_HASHES_VERIFIED',
        'run_id':ticket['run_id'],'checkpoint':str(root),'ticket':ticket,'ticket_sha256':sha(ticket_path),
        'files':files,'total_bytes':sum(v['bytes'] for v in files.values()),'file_count':len(files),
        'total_allocated_bytes':sum(getattr((root/n).stat(),'st_blocks',0)*512 or ((v['bytes']+4095)//4096)*4096
                                    for n,v in files.items()),
        'created_utc':datetime.now(timezone.utc).isoformat(),'torch_load':'NOT_RUN','full_state_resume':'NOT_RUN'}
    value['manifest_id']=fingerprint(value)
    return value


def validate_manifest(manifest):
    if manifest.get('schema')!='full-checkpoint-file-manifest-v1' or manifest.get('status')!='FULL_FILE_HASHES_VERIFIED':
        raise ValueError('full checkpoint manifest missing')
    body={k:v for k,v in manifest.items() if k!='manifest_id'}
    if fingerprint(body)!=manifest.get('manifest_id'):raise ValueError('manifest fingerprint differs')
    files=manifest['files']
    if not set(REQUIRED)<=set(files) or len(files)!=manifest['file_count']:raise ValueError('incomplete manifest')
    for name,row in files.items():
        safe_relative(name)
        if type(row.get('bytes')) is not int or row['bytes']<=0 or not re.fullmatch('[0-9a-f]{64}',row.get('sha256','')):
            raise ValueError('invalid full-file hash or size')
    if sum(row['bytes'] for row in files.values())!=manifest['total_bytes']:raise ValueError('manifest total differs')
    ticket=manifest['ticket']
    if (ticket.get('synthetic') is not False or ticket.get('run_id')!=manifest['run_id']
        or not re.fullmatch(r'quota-smoke-[A-Za-z0-9_-]+',manifest['run_id'])
        or ticket.get('checkpoint')!=manifest.get('checkpoint')):
        raise ValueError('fixture or wrong-run manifest')
    return manifest


def verify_local(backup,manifest):
    backup=Path(backup).resolve();validate_manifest(manifest);root=backup/'files'
    expected=set(manifest['files']);actual=set()
    for path in root.rglob('*'):
        if path.is_symlink() or path.resolve()!=path:raise ValueError('local backup symlink')
        if path.is_file():actual.add(path.relative_to(root).as_posix())
    if actual!=expected:raise ValueError('local full checkpoint member set differs')
    for name,row in manifest['files'].items():
        path=root/name
        if path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:
            raise ValueError('local checkpoint byte mismatch: '+name)
    return {'status':'LOCAL_FULL_CHECKPOINT_VERIFIED','run_id':manifest['run_id'],
        'manifest_id':manifest['manifest_id'],'files_verified':len(expected),'bytes_verified':manifest['total_bytes'],
        'backup':str(backup),'created_utc':datetime.now(timezone.utc).isoformat(),'full_state_resume':'NOT_RUN'}


def release_source(project,manifest,ack,audit_dir,*,execute=False):
    """Explicit later stage: only the new smoke's remotely duplicated checkpoint."""
    project=Path(project).resolve();validate_manifest(manifest)
    root=validate_ticket(manifest['ticket'],project)
    if (ack.get('status')!='LOCAL_FULL_CHECKPOINT_VERIFIED' or ack.get('manifest_id')!=manifest['manifest_id']
        or ack.get('run_id')!=manifest['run_id'] or ack.get('files_verified')!=manifest['file_count']
        or ack.get('bytes_verified')!=manifest['total_bytes']):raise ValueError('verified local full-backup acknowledgment required')
    current=inventory(root,hash_files=True)
    if current!=manifest['files']:raise ValueError('remote checkpoint changed since full backup')
    result={'status':'RELEASE_PLANNED','checkpoint':str(root),'run_id':manifest['run_id'],
        'manifest_id':manifest['manifest_id'],'local_full_backup':ack,'training':'NOT_RUN',
        'historical_checkpoints':'UNTOUCHED','disk_before':shutil.disk_usage(project)._asdict()}
    if not execute:return result
    audit_dir=Path(audit_dir).resolve()
    if not audit_dir.is_relative_to(project/'outputs/audit') or audit_dir.exists():raise ValueError('new release audit directory required')
    audit_dir.mkdir(parents=True);receipt=audit_dir/'release-receipt.json';save(receipt,result)
    # Final resolved target is the exact new run/global_step_2, never its parent.
    if root!=checked_root(project,manifest['run_id']) or root.name!='global_step_2':raise ValueError('release target changed')
    try:
        shutil.rmtree(root)
        result['status']='NEW_SMOKE_REMOTE_COPY_RELEASED_LOCAL_FULL_BACKUP_RETAINED'
    except BaseException as exc:
        result.update(status='RELEASE_FAILED_OR_PARTIAL_LOCAL_BACKUP_RETAINED',error=repr(exc));raise
    finally:
        result['disk_after']=shutil.disk_usage(project)._asdict();save(receipt,result)
    return result
