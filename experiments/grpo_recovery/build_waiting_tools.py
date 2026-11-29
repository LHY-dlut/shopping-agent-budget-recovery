"""Retarget immutable staged tools to V8; leave all wall-clock/training limits fixed."""
import gzip,hashlib,tarfile,tempfile
from pathlib import Path
from full_checkpoint import read,save,sha
HERE=Path(__file__).resolve().parent


def build():
    old=HERE/'ready-staged-smoke-v1';parent=HERE/'ready-wait-v8';out=HERE/'ready-staged-smoke-v2';name='quota-staged-smoke-v2'
    if out.exists():raise ValueError('preserve immutable tools version')
    manifest=read(old/'manifest.json');oldsha=manifest['parent_plan_sha256'];newsha=sha(parent/'plan.json')
    with tempfile.TemporaryDirectory(dir=HERE,prefix='wait-tools-') as temp:
        root=Path(temp)/name;root.mkdir()
        for file,value in manifest['files'].items():
            if sha(old/file)!=value:raise ValueError('old tools changed')
            text=(old/file).read_text(encoding='utf-8').replace(oldsha,newsha).replace('grpo-recovery-quota-v7','grpo-recovery-quota-wait-v8').replace('quota-staged-smoke-v1','quota-staged-smoke-v2').replace('ready-staged-smoke-v1','ready-staged-smoke-v2')
            if file=='README.md':text='# V8同策略等待版本\n\n'+(HERE/'WAITING_V8_DELIVERY.md').read_text(encoding='utf-8')+'\n\n'+text
            (root/file).write_text(text,encoding='utf-8',newline='\n')
        manifest.update(schema='quota-staged-smoke-v2-waiting',parent_plan_sha256=newsha,
            parent_archive_sha256=sha(parent/'grpo-recovery-quota-wait-v8.tar.gz'),status='LOCAL_PREPARED_NOT_DEPLOYED',
            files={p.name:sha(p) for p in root.iterdir()})
        save(root/'manifest.json',manifest);files={p.name:p for p in root.iterdir()}
        archive=root/(name+'.tar.gz')
        with archive.open('wb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',filename='',mtime=0) as gz:
            with tarfile.open(fileobj=gz,mode='w') as tar:
                for file,p in sorted(files.items()):
                    entry=tarfile.TarInfo(name+'/'+file);entry.mode=0o644;entry.size=p.stat().st_size
                    with p.open('rb') as f:tar.addfile(entry,f)
        with tarfile.open(archive) as tar:
            for file,p in files.items():assert hashlib.file_digest(tar.extractfile(name+'/'+file),'sha256').hexdigest()==sha(p)
        result={'status':'LOCAL_VERIFIED_NOT_DEPLOYED','members':len(files),'bytes':archive.stat().st_size,
                'archive_sha256':sha(archive),'parent_plan_sha256':newsha,'gpu_training':'NOT_RUN'}
        save(root/'bundle-check.json',result);root.rename(out)
    return result

if __name__=='__main__':
    import json
    print(json.dumps(build(),indent=2))
