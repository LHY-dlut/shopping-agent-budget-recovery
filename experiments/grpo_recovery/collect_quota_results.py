"""Collect success OR failure evidence and the trained adapter, never large shards."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

from launch import read, save, sha, verify_payload


def collect(project,bundle,session,run_id,destination):
    project,bundle,session,destination=map(lambda p:Path(p).resolve(),(project,bundle,session,destination))
    plan=read(bundle/'plan.json');verify_payload(bundle,plan)
    if destination.exists():raise ValueError('use a new collection directory; preserve prior evidence')
    output=project/'outputs/pilots/grpo-recovery'/run_id
    if not output.resolve().is_relative_to((project/'outputs/pilots/grpo-recovery').resolve()):
        raise ValueError('run_id escapes pilot outputs')
    destination.mkdir(parents=True)
    files={}
    def add(path,name):
        if path.is_symlink():raise ValueError('do not follow symlinks into evidence')
        if path.is_file():files[name]=path
    for source in session.rglob('*'):
        if source.is_file() and source.suffix.lower() in {'.json','.jsonl','.log','.gz','.csv','.md','.py','.txt'}:
            add(source,'session/'+source.relative_to(session).as_posix())
    add(output/'training_diagnostics.jsonl','training/training_diagnostics.jsonl')
    add(output/'entry-result.json','training/entry-result.json')
    # Only native jobs belonging to this exact output path are admitted.
    native_jobs=[]
    for record in (project/'outputs/runs').glob('*/run.json'):
        row=read(record)
        if row.get('config',{}).get('output')==str(output):
            native_jobs.append(record.parent.name)
            for source in record.parent.rglob('*'):
                if source.is_file():add(source,'native/'+record.parent.name+'/'+source.relative_to(record.parent).as_posix())
    add(bundle/'plan.json','delivery/plan.json');add(bundle/'ablation-lock.json','delivery/ablation-lock.json')
    add(bundle/'baseline-manifest.json','delivery/baseline-manifest.json')
    for name in plan['files']:
        if name.startswith(('patches/','configs/','eval_workspace/')) or name.endswith('.py'):
            add(bundle/name,'delivery/'+name)
    checkpoints=[]
    for source in sorted(output.glob('global_step_*/*')):
        if source.is_file():checkpoints.append({'path':str(source),'bytes':source.stat().st_size})
        elif source.is_dir():
            checkpoints += [{'path':str(p),'bytes':p.stat().st_size} for p in sorted(source.rglob('*')) if p.is_file()]
    proof=read(session/'quota-run.json') if (session/'quota-run.json').is_file() else None
    summary=read(session/'evaluation-chat-v5/summary.json') if (session/'evaluation-chat-v5/summary.json').is_file() else None
    loaded=read(session/'grpo20-v5-loaded.json') if (session/'grpo20-v5-loaded.json').is_file() else None
    complete=False
    if proof and proof.get('synthetic') is False and proof.get('status')=='REAL_QUOTA20_UPDATES_VERIFIED' and summary and loaded:
        from quota_ablation import verify_quota
        from run_pilot_session import verify_updates
        verify_updates(output,session/'optimizer-probe');verify_quota(output,20)
        receipt=read(session/'grpo20-model-receipt.json')
        if proof.get('run_id')!=run_id or proof.get('plan_sha256')!=sha(bundle/'plan.json'):
            raise ValueError('training proof belongs to another run or bundle')
        adapter=output/'exported/lora_adapter/adapter_model.safetensors'
        if (loaded.get('adapter_applied') is not True or loaded.get('verified_adapter_tensors')!=568
            or loaded.get('adapter_weight_sha256')!=receipt['adapter']['weight_sha256']
            or sha(adapter)!=receipt['adapter']['weight_sha256']):
            raise ValueError('actual loaded adapter identity differs')
        baseline=read(bundle/'baseline-manifest.json')
        for name,value in baseline['files'].items():
            if sha(session/'evaluation-chat-v5'/name)!=value:raise ValueError('immutable SFT results changed')
        panels=summary.get('panels',{})
        complete=summary.get('scope')=='REAL_DEVELOPMENT_ATTEMPTS' and all(
            panels.get(name,{}).get('protocol_id')==plan['evaluation_protocol_ids'][name]
            and panels.get(name,{}).get('arms',{}).get(arm,{}).get('all',{}).get('coverage_complete') is True
            for name in plan['evaluation_protocol_ids'] for arm in ('sft','grpo'))
    result={'schema':'quota-results-collection-v1',
            'status':'REAL_QUOTA_PAIRED_COMPLETE_BACKUP' if complete else 'PARTIAL_OR_FAILURE_EVIDENCE_BACKUP',
            'run_id':run_id,'native_jobs':native_jobs,'plan_sha256':sha(bundle/'plan.json'),
            'training_proof':proof,'evaluation':summary,'actual_loaded_identity':loaded,
            'checkpoint_inventory':checkpoints,'full_state_resume':'NOT_RUN',
            'shutdown':'NOT_REQUESTED_BY_COLLECTOR','billing':'NOT_QUERIED',
            'files':{name:sha(path) for name,path in sorted(files.items())}}
    save(destination/'collection.json',result);add(destination/'collection.json','collection.json')
    archive=destination/'quota-evidence.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for name,path in sorted(files.items()):tar.add(path,arcname=name,recursive=False)
    with tarfile.open(archive) as tar:
        for member in tar:
            if hashlib.file_digest(tar.extractfile(member),'sha256').hexdigest()!=sha(files[member.name]):
                raise ValueError('evidence archive member differs')
    receipt={'evidence':{'file':str(archive),'sha256':sha(archive),'bytes':archive.stat().st_size},'adapter':None}
    adapter=output/'exported/lora_adapter'
    if adapter.is_dir():
        payload={p.name:p for p in adapter.iterdir() if p.is_file() and p.name in {
            'adapter_model.safetensors','adapter_config.json','README.md','export_lineage.json','model_lineage.json'}}
        if 'adapter_model.safetensors' in payload and 'adapter_config.json' in payload:
            backup=destination/'quota-adapter.tar.gz'
            with tarfile.open(backup,'w:gz') as tar:
                for name,path in sorted(payload.items()):tar.add(path,arcname='adapter/'+name,recursive=False)
            receipt['adapter']={'file':str(backup),'sha256':sha(backup),'bytes':backup.stat().st_size,
                                'weight_sha256':sha(payload['adapter_model.safetensors'])}
    save(destination/'backup-receipt.json',receipt)
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('project','bundle','session','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--run-id',required=True);a=p.parse_args()
    print(json.dumps(collect(a.project,a.bundle,a.session,a.run_id,a.output),indent=2))
