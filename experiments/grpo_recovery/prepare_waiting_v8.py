"""Short CPU-only source/SDK/config revalidation, reuse hash-identical HTTP/index evidence."""
import argparse,json,os,subprocess,sys
from pathlib import Path
from launch import read,save,sha,verify_payload,apply_updates,frozen_sources,module


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,required=True);p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--parent',type=Path,default=Path('/root/autodl-tmp/grpo-recovery-quota-v7'))
    p.add_argument('--execute',action='store_true');a=p.parse_args()
    if not a.execute:print(json.dumps({'status':'PLANNED','model_load':'NOT_RUN','training':'NOT_RUN'}));return
    project,bundle=a.project.resolve(),a.bundle.resolve();plan=read(bundle/'plan.json');verify_payload(bundle,plan)
    if sha(a.parent/'plan.json')!=plan['parent_plan_sha256']:raise ValueError('wrong deployed parent')
    old=read(a.parent/'cpu-ready.json')
    if old['plan_sha256']!=plan['parent_plan_sha256'] or old['project']!=str(project):raise ValueError('stale parent CPU proof')
    if sha(bundle/'data/manifest.json')!=old['data_sha256']:raise ValueError('training data changed')
    if sha(Path(old['assets'])/'products.sqlite3')!=old['index_sha256']:raise ValueError('index changed')
    if sha(Path(plan['model']['model_path'])/'model.safetensors')!=plan['model']['weight_sha256']:raise ValueError('SFT changed')
    apply_updates(project,bundle,plan);frozen_sources(project,plan)
    env=dict(os.environ,UV_OFFLINE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUTF8='1')
    py=str(project/'.venv/bin/python')
    subprocess.run([py,str(project/'scripts/apply_verl_dynamic_sampling_patch.py')],env=env,check=True,timeout=60)
    trainer=module(project,'train_grpo');quota_path=bundle/'quota_ablation.py'
    for mode in ('smoke','pilot'):
        subprocess.run([py,str(quota_path),'check-config','--project',str(project),'--bundle',str(bundle),'--mode',mode],
                       env=env,check=True,timeout=180)
    sys.path.insert(0,str(bundle/'eval_workspace/experiments/grpo_recovery'))
    from eval_protocol import load
    workspace=bundle/'eval_workspace';link=workspace/'upstream'
    if not link.exists():link.symlink_to(project,target_is_directory=True)
    load(workspace/'experiments/grpo_recovery/evaluation/protocol.json',workspace)
    ready=dict(old,status='CPU_REVALIDATED_V8_MODEL_NOT_LOADED',plan_sha256=sha(bundle/'plan.json'),
        inherited_http_evidence='same frozen source/data/registry as accepted V7; not rerun',new_sdk_and_configs='CHECKED',grpo_training='NOT_RUN')
    save(bundle/'cpu-ready.json',ready);print(json.dumps(ready,indent=2))


if __name__=='__main__':main()
