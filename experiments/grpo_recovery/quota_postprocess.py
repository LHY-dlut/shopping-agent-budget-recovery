"""Reuse immutable SFT results, then official export + actual LoRA + Chat V5.

Default plans only. This entry never trains, changes the grader or selects a
checkpoint based on a development score. It reuses the existing GPU controller.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from launch import read, sha, verify_payload
from eval_protocol import load


def prepare_baseline(bundle, session):
    plan = read(bundle/'plan.json'); verify_payload(bundle, plan)
    manifest = read(bundle/'baseline-manifest.json')
    if manifest['protocol_ids'] != plan['evaluation_protocol_ids'] or manifest['model_sha256'] != plan['model']['weight_sha256']:
        raise ValueError('frozen SFT baseline belongs to a different model/protocol')
    root = session/'evaluation-chat-v5'
    for name, expected in manifest['files'].items():
        source, target = (bundle/'baseline'/name).resolve(), (root/name).resolve()
        if not source.is_relative_to((bundle/'baseline').resolve()) or not target.is_relative_to(root.resolve()):
            raise ValueError('baseline path escapes expected directory')
        if sha(source) != expected: raise ValueError('baseline source differs')
        if target.exists() and sha(target) != expected: raise ValueError('refusing to overwrite different SFT result')
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists(): shutil.copyfile(source,target)
    return root


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('project','bundle','session','control'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--run-id',required=True); p.add_argument('--execute',action='store_true')
    a=p.parse_args(); bundle=a.bundle.resolve(); plan=read(bundle/'plan.json'); verify_payload(bundle,plan)
    argv=[str(a.project/'.venv/bin/python'),str(bundle/'finish_pilot_session.py'),
          '--project',str(a.project),'--bundle',str(bundle),'--eval-bundle',str(bundle),
          '--session',str(a.session),'--control',str(a.control),'--run-id',a.run_id,
          '--training-proof',str(a.session/'quota-run.json')]
    if not a.execute:
        print(json.dumps({'status':'PLANNED','export':'NOT_RUN','evaluation':'NOT_RUN','training':'NEVER_STARTED_BY_THIS_ENTRY',
                          'reuse_sft':96,'new_quota_evaluations':96,'protocol_ids':plan['evaluation_protocol_ids'],
                          'argv':argv},indent=2));return
    if not sys.platform.startswith('linux'):raise ValueError('explicit GPU postprocess needs reviewed Linux environment')
    from quota_session_guard import register
    register(a.control,bundle)
    # Exact fixed protocol sources are validated before copying or exporting.
    workspace=bundle/'eval_workspace'
    link=workspace/'upstream'
    if not link.exists(): link.symlink_to(a.project.resolve(),target_is_directory=True)
    if not link.is_symlink() or link.resolve()!=a.project.resolve():raise ValueError('evaluation upstream link differs')
    load(workspace/'experiments/grpo_recovery/evaluation/protocol.json',workspace)
    prepare_baseline(bundle,a.session)
    raise SystemExit(subprocess.call([*argv,'--execute']))


if __name__=='__main__':main()
