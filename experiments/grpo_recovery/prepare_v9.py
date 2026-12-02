"""Short CPU-only source/SDK/config revalidation for V9, reusing hash-identical HTTP/index evidence."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from launch import apply_updates, frozen_sources, read, save, sha, verify_payload


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--parent', type=Path)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    if not a.execute:
        print(json.dumps({'status': 'PLANNED', 'model_load': 'NOT_RUN', 'training': 'NOT_RUN'}))
        return
    project, bundle = a.project.resolve(), a.bundle.resolve()
    plan = read(bundle / 'plan.json')
    verify_payload(bundle, plan)
    parent = a.parent or bundle.parent / plan.get('parent_bundle_name', 'grpo-recovery-quota-wait-v8')
    if sha(parent / 'plan.json') != plan['parent_plan_sha256']:
        raise ValueError('wrong deployed parent')
    old = read(parent / 'cpu-ready.json')
    if old['plan_sha256'] != plan['parent_plan_sha256'] or old['project'] != str(project):
        raise ValueError('stale parent CPU proof')
    if sha(bundle / 'data/manifest.json') != old['data_sha256']:
        raise ValueError('training data changed')
    if sha(Path(old['assets']) / 'products.sqlite3') != old['index_sha256']:
        raise ValueError('index changed')
    if sha(Path(plan['model']['model_path']) / 'model.safetensors') != plan['model']['weight_sha256']:
        raise ValueError('SFT changed')
    apply_updates(project, bundle, plan)
    frozen_sources(project, plan)
    env = dict(os.environ, UV_OFFLINE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONUTF8='1')
    py = str(project / '.venv/bin/python')
    subprocess.run([py, str(project / 'scripts/apply_verl_dynamic_sampling_patch.py')], env=env, check=True, timeout=60)
    runner = bundle / 'v9_ablation.py'
    for mode in ('smoke', 'pilot'):
        subprocess.run(
            [py, str(runner), 'check-config', '--project', str(project), '--bundle', str(bundle), '--mode', mode],
            env=env, check=True, timeout=180,
        )
    sys.path.insert(0, str(bundle / 'eval_workspace/experiments/grpo_recovery'))
    from eval_protocol import load
    workspace = bundle / 'eval_workspace'
    link = workspace / 'upstream'
    if not link.exists():
        link.symlink_to(project, target_is_directory=True)
    protocol_path = workspace / 'experiments/grpo_recovery/evaluation/protocol.json'
    if sha(protocol_path) != plan['evaluation_protocol_sha256']:
        raise ValueError('frozen ChatV5 evaluation protocol checksum mismatch')
    load(protocol_path, workspace)
    ready = dict(
        old,
        status='CPU_REVALIDATED_V9_MODEL_NOT_LOADED',
        plan_sha256=sha(bundle / 'plan.json'),
        inherited_http_evidence='same frozen source/data/registry as accepted V7/V8; not rerun',
        new_sdk_and_configs='CHECKED',
        grpo_training='NOT_RUN',
    )
    save(bundle / 'cpu-ready.json', ready)
    print(json.dumps(ready, indent=2))


if __name__ == '__main__':
    main()
