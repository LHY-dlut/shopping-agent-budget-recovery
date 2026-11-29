"""Freeze tools alongside the immutable deployed quota-v7; never connect or train."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile

from full_checkpoint import sha,save

HERE=Path(__file__).resolve().parent
NAME='quota-staged-smoke-v1'
FILES=('staged_gpu_smoke.py','full_checkpoint.py','checkpoint_backup_server.py','checkpoint_backup_client.py','verify_staged_tools.py','space_plan.py')


def build(destination):
    destination=Path(destination).resolve();workspace=HERE.parents[1]
    if not destination.is_relative_to(workspace) or destination.exists():raise ValueError('new workspace bundle directory required')
    parent=HERE/'ready-quota-v7-final'
    if sha(parent/'plan.json')!='c8dbf7a90533f7e52bbd59f355ea8efadb8e4da37ae9de42f482e0b36ebb72df':raise ValueError('deployed parent changed')
    if sha(HERE/'gpu_session_guard.py')!=sha(parent/'gpu_session_guard.py'):raise ValueError('reuse the exact verified guard')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='staged-tools-',dir=destination.parent) as temp:
        dest=Path(temp)/NAME;dest.mkdir()
        for name in FILES:shutil.copyfile(HERE/name,dest/name)
        shutil.copyfile(parent/'gpu_session_guard.py',dest/'gpu_session_guard.py')
        shutil.copyfile(HERE/'STAGED_SMOKE_AND_BACKUP.md',dest/'README.md')
        manifest={'schema':NAME,'status':'LOCAL_PREPARED_NOT_DEPLOYED','parent_plan_sha256':sha(parent/'plan.json'),
            'parent_archive_sha256':sha(parent/'grpo-recovery-quota-v7.tar.gz'),
            'gpu_hard_cap_seconds':2700,'real_training_timeout_seconds':1500,'outer_entry_seconds':1800,
            'required_optimizer_updates':2,'generation_batches_cap':12,'auto_start_pilot':False,
            'full_backup_phase':'NO_CARD_ONLY_FULL_FILES_WITH_PER_FILE_HASHES_AND_REGET',
            'source_release':'explicit phase after local rehash and server rehash; new smoke checkpoint only',
            'files':{p.name:sha(p) for p in sorted(dest.iterdir()) if p.is_file()}}
        save(dest/'manifest.json',manifest)
        files={p.name:p for p in dest.iterdir() if p.is_file()}
        archive=dest/(NAME+'.tar.gz')
        with archive.open('wb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',filename='',mtime=0) as gz:
            with tarfile.open(fileobj=gz,mode='w') as tar:
                for name,p in sorted(files.items()):
                    entry=tarfile.TarInfo(NAME+'/'+name);entry.mode=0o644;entry.size=p.stat().st_size
                    with p.open('rb') as stream:tar.addfile(entry,stream)
        with tarfile.open(archive) as tar:
            if set(tar.getnames())!={NAME+'/'+n for n in files}:raise ValueError('tools archive members differ')
            for name,p in files.items():
                if hashlib.file_digest(tar.extractfile(NAME+'/'+name),'sha256').hexdigest()!=sha(p):raise ValueError('tools archive hash mismatch')
        result={'status':'LOCAL_TOOLS_BUNDLE_VERIFIED_NOT_DEPLOYED','members':len(files),'bytes':archive.stat().st_size,
                'archive_sha256':sha(archive),'manifest_sha256':sha(dest/'manifest.json'),
                'server_connection':'NOT_RUN','gpu_training':'NOT_RUN','real_checkpoint_backup':'NOT_RUN'}
        save(dest/'bundle-check.json',result)
        archive.with_suffix(archive.suffix+'.sha256').write_text(result['archive_sha256']+'  '+archive.name+'\n',encoding='utf-8')
        dest.rename(destination)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=HERE/'ready-staged-smoke-v1')
    print(json.dumps(build(p.parse_args().output),indent=2))
