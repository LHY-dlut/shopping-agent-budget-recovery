"""V8 source/config overlay on immutable V7; same data/reward/evaluation/budgets."""
import gzip,json,hashlib,shutil,tarfile,tempfile
from pathlib import Path
from full_checkpoint import sha,save,read
from launch import verify_payload
from waiting_patch_source import build_sources,digest

HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]/'upstream'
NAME='grpo-recovery-quota-wait-v8'
CHANGED={'src/shopping_grpo/training/grpo/group_quota.py','scripts/apply_verl_dynamic_sampling_patch.py',
         'scripts/check_grpo_runtime.py','patches/verl-0.8.0-shopping-dynamic-sampling.patch'}


def build():
    parent=HERE/'ready-quota-v7-final';old=read(parent/'plan.json');verify_payload(parent,old)
    output=HERE/'ready-wait-v8'
    if output.exists():raise ValueError('preserve previous bundle; choose a new version')
    with tempfile.TemporaryDirectory(dir=HERE,prefix='wait-bundle-') as temp:
        root=Path(temp)/NAME;root.mkdir()
        for name in old['files']:
            dst=root/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(parent/name,dst)
        plan={k:v for k,v in old.items() if k not in {'files','updates'}}
        plan.update(schema='approved-grpo-same-policy-wait-v8',status='LOCAL_PREPARED_NOT_DEPLOYED',
                    parent_plan_sha256=sha(parent/'plan.json'),parent_archive_sha256=sha(parent/'grpo-recovery-quota-v7.tar.gz'),
                    deployment_revision='same-policy-pending-deficit-only-v8',updates={})
        for name,spec in old['updates'].items():
            if name in CHANGED:shutil.copyfile(REPO/name,root/'patches'/name)
            elif sha(REPO/name)!=spec['after']:raise ValueError('unrelated source changed: '+name)
            plan['updates'][name]={'before':spec['after'],'after':sha(root/'patches'/name)}
        config=root/'configs/quota20.yaml'
        config.write_text(config.read_text(encoding='utf-8').replace('    enable: true\n','    enable: true\n    retain_same_policy_pending: true\n    deficit_only_generation: true\n'),encoding='utf-8',newline='\n')
        plan['sampling_ablation']=dict(old['sampling_ablation'],
            quota_unmet='keep bounded pending only within unchanged optimizer version; generate missing families only',
            policy_version_guard=True,budget_changed=False)
        lock=read(root/'ablation-lock.json');lock.update(sampling=plan['sampling_ablation'],sdk_patched_sha256=digest(build_sources()[2]))
        save(root/'ablation-lock.json',lock)
        shutil.copyfile(HERE/'prepare_waiting_v8.py',root/'prepare_waiting_v8.py')
        shutil.copyfile(HERE/'WAITING_V8_DELIVERY.md',root/'README.md')
        plan['files']={p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob('*')) if p.is_file()}
        save(root/'plan.json',plan);verify_payload(root,plan)
        files={p.relative_to(root).as_posix():p for p in root.rglob('*') if p.is_file()}
        archive=root/(NAME+'.tar.gz')
        with archive.open('wb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',filename='',mtime=0) as gz:
            with tarfile.open(fileobj=gz,mode='w') as tar:
                for name,p in sorted(files.items()):
                    entry=tarfile.TarInfo(NAME+'/'+name);entry.mode=0o644;entry.size=p.stat().st_size
                    with p.open('rb') as f:tar.addfile(entry,f)
        with tarfile.open(archive) as tar:
            assert set(tar.getnames())=={NAME+'/'+n for n in files}
            for name,p in files.items():assert hashlib.file_digest(tar.extractfile(NAME+'/'+name),'sha256').hexdigest()==sha(p)
        result={'status':'LOCAL_VERIFIED_NOT_DEPLOYED','members':len(files),'bytes':archive.stat().st_size,
                'archive_sha256':sha(archive),'plan_sha256':sha(root/'plan.json'),'gpu_training':'NOT_RUN'}
        save(root/'bundle-check.json',result);root.rename(output)
    return result


if __name__=='__main__':print(json.dumps(build(),indent=2))
