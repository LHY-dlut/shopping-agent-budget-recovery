"""Remove only the two explicitly authorized duplicate base files after rechecks.

Default is a read-only plan. LoRA, canonical SFT, full checkpoints, original
weights/data, dependency configuration and environments are never cleanup targets.
"""
import argparse
from datetime import datetime, timezone
import glob
import hashlib
import json
import os
from pathlib import Path
import stat

BASE_SHA = 'f10d85456bc92256211778351fd1b9b4e3ccd054883797c7327ee9618b759262'
BASE_BYTES = 4426558864
CANONICAL = 'outputs/pilots/budget-recovery/mix-20261125-1856/control/merged/model.safetensors'
TARGETS = (
    'outputs/pilots/grpo-recovery/grpo20-20261128T043453-metadatafix/exported/model.safetensors',
    'outputs/smoke/grpo-recovery/grpo-smoke-20261126-2108/exported/model.safetensors',
)


def identity(path):
    value=path.lstat()
    return {'inode':value.st_ino,'device':value.st_dev,'bytes':value.st_size,
            'mtime_ns':value.st_mtime_ns,'mode':value.st_mode,'hardlinks':value.st_nlink,
            'allocated_bytes':getattr(value,'st_blocks',0)*512}


def checked_path(project,relative):
    path=project/relative
    if not path.resolve().is_relative_to(project) or path.resolve()!=path:
        raise ValueError('path escapes project or follows a symlink: '+relative)
    if any(p.is_symlink() for p in (path,*path.parents) if p==project or p.is_relative_to(project)):
        raise ValueError('symlink in cleanup path: '+relative)
    if not stat.S_ISREG(path.lstat().st_mode):raise ValueError('expected a regular file: '+relative)
    return path


def verified_file(path,expected_sha,expected_bytes):
    before=identity(path)
    if before['bytes']!=expected_bytes:raise ValueError('file size differs: '+str(path))
    with path.open('rb') as handle:value=hashlib.file_digest(handle,'sha256').hexdigest()
    if value!=expected_sha:raise ValueError('file SHA differs: '+str(path))
    if identity(path)!=before:raise ValueError('file changed during hashing: '+str(path))
    return dict(before,sha256=value)


def protected_snapshot(project):
    """Record preserved model/adapter/checkpoint files, excluding only two targets."""
    result={}
    for root in (project/'outputs/pilots',project/'outputs/smoke',project/'outputs/models'):
        if not root.exists():continue
        for path in root.rglob('*'):
            if path.is_symlink():raise ValueError('review model-tree symlink before cleanup: '+str(path))
            if not path.is_file():continue
            relative=path.relative_to(project).as_posix()
            if relative in TARGETS:continue
            parts=path.relative_to(project).parts
            if (path.suffix in {'.safetensors','.pt'} or any(p.startswith('global_step_') for p in parts)
                    or 'adapter' in parts or 'lora_adapter' in parts or path.parent==project/Path(CANONICAL).parent):
                result[relative]=identity(path)
    return result


def save(path,value):
    temporary=path.with_suffix('.json.pending')
    with temporary.open('w',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    temporary.replace(path)


def cleanup(project,audit_dir,*,execute=False,expected_sha=BASE_SHA,expected_bytes=BASE_BYTES):
    import shutil
    project=Path(project).resolve();audit_dir=Path(audit_dir).resolve()
    paths=[checked_path(project,name) for name in TARGETS]
    canonical=checked_path(project,CANONICAL)
    preserved=protected_snapshot(project)
    source=verified_file(canonical,expected_sha,expected_bytes)
    verified={name:verified_file(path,expected_sha,expected_bytes) for name,path in zip(TARGETS,paths)}
    for value in verified.values():
        if (value['device'],value['inode'])==(source['device'],source['inode']) or value['hardlinks']!=1:
            raise ValueError('target is already linked/shared; inspect actual reclaimable allocation')
    if protected_snapshot(project)!=preserved:raise ValueError('protected model tree changed during verification')
    result={'schema':'authorized-exact-duplicate-base-cleanup-v1','status':'VERIFIED_READ_ONLY_PLAN',
        'created_utc':datetime.now(timezone.utc).isoformat(),'project':str(project),
        'authorization':'user authorized only these two verified duplicate bases; preserve SFT, LoRA and full checkpoints',
        'canonical':{'path':str(canonical),**source},'verified_targets':verified,'deleted':[],
        'protected_before':preserved,'disk_before':shutil.disk_usage(project)._asdict(),'training':'NOT_RUN'}
    if not execute:return result
    audit_root=project/'outputs/audit'
    if not audit_dir.is_relative_to(audit_root) or audit_dir==audit_root:
        raise ValueError('cleanup evidence must use a new child of project outputs/audit')
    if audit_dir.exists():raise ValueError('use a new audit directory; never overwrite cleanup evidence')
    audit_dir.mkdir(parents=True)
    receipt=audit_dir/'cleanup-receipt.json'
    result['status']='VERIFIED_BEFORE_UNLINK';save(receipt,result)
    try:
        for relative,path in zip(TARGETS,paths):
            checked_path(project,relative)
            if identity(path)!={k:v for k,v in verified[relative].items() if k!='sha256'}:
                raise ValueError('target changed after verification: '+relative)
            if identity(canonical)!={k:v for k,v in source.items() if k!='sha256'}:
                raise ValueError('canonical SFT changed after verification')
            # One exact regular file, never a recursive/glob directory deletion.
            path.unlink()
            result['deleted'].append(relative);result['status']='PARTIAL_CLEANUP_RECORDED';save(receipt,result)
        if any(path.exists() or path.is_symlink() for path in paths):raise ValueError('a target reappeared')
        result['protected_after']=protected_snapshot(project)
        if result['protected_after']!=preserved:raise ValueError('a protected model/adapter/checkpoint file changed')
        result['canonical_after']=verified_file(canonical,expected_sha,expected_bytes)
        if result['canonical_after']!=source:raise ValueError('canonical SFT identity changed')
        result['status']='ONLY_TWO_DUPLICATE_BASES_REMOVED_PROTECTED_FILES_UNCHANGED'
    except BaseException as exc:
        result.update(status='FAILED_OR_PARTIAL_CLEANUP_RECORDED',error=repr(exc));raise
    finally:
        result['disk_after']=shutil.disk_usage(project)._asdict()
        result['observed_freed_bytes']=result['disk_after']['free']-result['disk_before']['free']
        save(receipt,result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=Path('/root/autodl-tmp/shopping-agent'))
    parser.add_argument('--audit-dir',type=Path,required=True)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if args.execute and (os.name!='posix' or glob.glob('/dev/nvidia*')):
        parser.error('execution is limited to the reviewed Linux no-card instance')
    print(json.dumps(cleanup(args.project,args.audit_dir,execute=args.execute),ensure_ascii=False,indent=2))
