"""Plan/check or explicitly execute the one frozen effective-group quota ablation.

No remote connection, downloads, dependency installation, model merge or second
training run is started automatically. Two-update admission is a separate fresh
run; the twenty-update experiment always restarts from the same SFT weights.
"""
import argparse
from collections import Counter, defaultdict
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time

from launch import read, save, sha, verify_payload
from run_pilot_session import add_measurement, verify_updates


def cli(project, bundle, plan, run_id, timeout, mode, port=5700):
    if mode not in {'smoke', 'pilot'}:
        raise ValueError('only separate smoke/pilot stages are supported')
    count = 2 if mode == 'smoke' else 20
    config = bundle / 'configs' / ('quota_smoke.yaml' if mode == 'smoke' else 'quota20.yaml')
    return ['--profile', 'baseline', '--model', plan['model']['model_path'],
            '--model-revision', plan['model']['base_revision'], '--config', str(config),
            '--train-data', str(bundle/'data/train.parquet'), '--val-data', str(bundle/'data/validation.parquet'),
            '--task-registry', str(bundle/'data/task-registry.json'), '--tool-config', str(bundle/'data/tools.json'),
            '--environment-manifest', str(bundle/'environment.json'), '--runtime-evidence', str(bundle/'runtime-evidence.json'),
            '--required-updates', str(count), '--timeout-seconds', str(timeout),
            '--output', str(project/'outputs/pilots/grpo-recovery'/run_id), '--env-url', f'http://127.0.0.1:{port}']


def verify_quota(output, required_updates):
    events = [json.loads(s) for s in (output/'training_diagnostics.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    steps = [e for e in events if e['event'] == 'optimizer_step']
    if len(steps) != required_updates:
        raise ValueError('actual optimizer count differs from the frozen quota stage')
    breakdown, unique = Counter(), defaultdict(set)
    for event in steps:
        groups = defaultdict(list)
        for rollout in event['rollouts']:
            groups[rollout['uid']].append(rollout)
        kinds = Counter()
        for rows in groups.values():
            if len(rows) != 4 or len({r['task_id'] for r in rows}) != 1:
                raise ValueError('optimizer received partial/misaligned groups')
            kind = 'recovery' if rows[0].get('task_contract') else 'ordinary'
            if len({bool(r.get('task_contract')) for r in rows}) != 1:
                raise ValueError('mixed family within an optimizer uid')
            kinds[kind] += 1
            unique[kind].add(rows[0]['task_id'])
            if kind == 'recovery':
                breakdown[rows[0]['task_contract']['case_id'].rsplit('/',1)[-1]] += 1
        if dict(kinds) != {'ordinary': 1, 'recovery': 1}:
            raise ValueError('an actual optimizer step violated 1+1 effective group quota')
        if event['metrics'].get('quota/trained_ordinary') != 1 or event['metrics'].get('quota/trained_recovery') != 1:
            raise ValueError('native quota metrics missing or inconsistent')
    return {'status': 'ACTUAL_EFFECTIVE_QUOTAS_VERIFIED', 'optimizer_updates': required_updates,
            'optimized_groups': {'ordinary': required_updates, 'recovery': required_updates},
            'unique_optimized_task_ids': {k: sorted(v) for k,v in unique.items()},
            'recovery_cells': dict(breakdown),
            'generation_batches': sum(e['event'] == 'generation_batch' for e in events),
            'skipped_updates': sum(e['event'] == 'skipped_update' for e in events),
            'model_correctness_improvement': 'NOT_EVALUATED_BY_THIS_CHECK'}


def validate_smoke_proof(proof, bundle, plan):
    if (proof.get('synthetic') is not False or proof.get('status') != 'REAL_QUOTA_SMOKE_VERIFIED'
        or proof.get('updates', {}).get('optimizer_updates') != 2
        or proof.get('quota', {}).get('status') != 'ACTUAL_EFFECTIVE_QUOTAS_VERIFIED'
        or proof.get('quota', {}).get('optimized_groups') != {'ordinary': 2, 'recovery': 2}
        or proof.get('plan_sha256') != sha(bundle/'plan.json')
        or proof.get('model_sha256') != plan['model']['weight_sha256']):
        raise ValueError('pilot requires a real two-update quota proof for this exact data/config/model bundle')


def device_sampler(session, stopped):
    with (session/'device.jsonl').open('a',encoding='utf-8') as stream:
        while not stopped.is_set():
            try:
                query=subprocess.run(['nvidia-smi','--query-gpu=timestamp,memory.used,memory.total,utilization.gpu',
                                      '--format=csv,noheader'],capture_output=True,text=True,timeout=5)
                row={'unix_time':time.time(),'exit_code':query.returncode,'device':query.stdout.strip(),
                     'scope':'5s sampled device usage; not exact instantaneous peak'}
            except Exception as exc:
                row={'unix_time':time.time(),'sampling_error':repr(exc)}
            stream.write(json.dumps(row)+'\n');stream.flush();stopped.wait(5)


def execute(args, plan):
    if not sys.platform.startswith('linux'):
        raise ValueError('execution requires reviewed Linux/CUDA environment; local planning is available')
    project, bundle, session = args.project.resolve(), args.bundle.resolve(), args.session.resolve()
    if args.mode == 'pilot':
        if not args.smoke_proof:
            raise ValueError('separate real quota smoke proof required before pilot')
        validate_smoke_proof(read(args.smoke_proof), bundle, plan)
    if not args.control:
        raise ValueError('arm a bounded session deadline before training')
    from quota_session_guard import register
    remaining=register(args.control,bundle)
    if args.timeout_seconds+120>remaining:
        raise ValueError('stage timeout exceeds remaining work budget after closeout reserve')
    if session.exists() and any(session.iterdir()):
        raise ValueError('use a new session directory; no overwrite or implicit resume')
    spec = importlib.util.spec_from_file_location('quota_frozen_launcher', bundle/'launch.py')
    launch = importlib.util.module_from_spec(spec); spec.loader.exec_module(launch)
    launch.frozen_sources(project, plan)
    ready = read(bundle/'cpu-ready.json')
    if ready.get('plan_sha256') != sha(bundle/'plan.json'):
        raise ValueError('prepare this exact bundle in CPU mode before using the GPU')
    session.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(bundle/'grpo_smoke_probe.py', session/'grpo_smoke_probe.py')
    env = launch.environment_variables(project, bundle, ready)
    os.environ.update(env)
    os.environ['PYTHONPATH'] = os.pathsep.join((str(session), '/root/autodl-tmp/cv2guard', env['PYTHONPATH']))
    os.environ.update(PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1', RAY_USAGE_STATS_ENABLED='0',
                      RAY_TMPDIR=str(project.parent/('rq-'+args.run_id[-12:])), OMP_NUM_THREADS='4')
    def measured(project, folder, plan, run_id, timeout, port, mode='pilot'):
        return add_measurement(cli(project, folder, plan, run_id, timeout, args.mode, port), session, os.environ['PYTHONPATH'])
    launch.training_arguments = measured
    record = {'schema': 'quota-ablation-run-v1', 'status': 'RUNNING', 'synthetic': False,
              'mode': args.mode, 'run_id': args.run_id, 'plan_sha256': sha(bundle/'plan.json'),
              'model_sha256': plan['model']['weight_sha256'], 'pilot_started_automatically': False}
    save(session/'quota-run.json', record)
    stopped=threading.Event()
    sampler=threading.Thread(target=device_sampler,args=(session,stopped),daemon=True);sampler.start()
    started=time.monotonic()
    try:
        launch.smoke(project, bundle, plan, args.run_id, args.timeout_seconds, args.port, mode='pilot')
        output = project/'outputs/pilots/grpo-recovery'/args.run_id
        required = 2 if args.mode == 'smoke' else 20
        record['updates'] = verify_updates(output, session/'optimizer-probe', required_updates=required)
        record['quota'] = verify_quota(output, required)
        record['status'] = 'REAL_QUOTA_SMOKE_VERIFIED' if args.mode == 'smoke' else 'REAL_QUOTA20_UPDATES_VERIFIED'
        record['export'] = record['evaluation'] = record['full_state_resume'] = 'NOT_RUN'
        save(session/'quota-run.json', record)
        if args.mode == 'pilot': save(session/'pilot-verification.json', record['updates'])
    except KeyboardInterrupt:
        record['status'] = 'CANCELLED'; save(session/'quota-run.json', record); raise
    except BaseException as exc:
        record.update(status='FAILED', error=repr(exc)); save(session/'quota-run.json', record); raise
    finally:
        stopped.set();sampler.join(timeout=7)
        record['wall_seconds_including_startup']=time.monotonic()-started
        save(session/'quota-run.json',record)
    print(json.dumps(record, ensure_ascii=False, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('plan', 'check-config', 'run'))
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--mode', choices=('smoke', 'pilot'), default='smoke')
    p.add_argument('--run-id', default='quota-smoke-unique-id')
    p.add_argument('--session', type=Path)
    p.add_argument('--smoke-proof', type=Path)
    p.add_argument('--control',type=Path,help='armed absolute-deadline/owned-process directory, required for execution')
    p.add_argument('--port', type=int, default=5700)
    p.add_argument('--timeout-seconds', type=int, default=1500)
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.run_id): p.error('run_id must be a simple unique name')
    if not 0 < args.timeout_seconds <= (1800 if args.mode == 'smoke' else 3600): p.error('stage timeout is out of bounds')
    project, bundle = args.project.resolve(), args.bundle.resolve()
    plan = read(bundle/'plan.json'); verify_payload(bundle, plan)
    command = cli(project, bundle, plan, args.run_id, args.timeout_seconds, args.mode, args.port)
    if args.action == 'check-config':
        trainer = __import__('launch').module(project, 'train_grpo')
        native, environment, blockers = trainer.plan_command(trainer.parse_args(command))
        result = subprocess.run([sys.executable, str(project/'scripts/check_grpo_config.py'), *native[5:]],
                                env=environment, cwd=project, timeout=180)
        raise SystemExit(result.returncode)
    if args.action == 'plan' or not args.execute:
        print(json.dumps({'status': 'PLANNED', 'mode': args.mode, 'argv': command, 'model': plan['model'],
                          'effective_group_quota': plan['sampling_ablation'], 'execution': 'NOT_RUN',
                          'prerequisites': ['protected dependencies unchanged', 'exact bundle CPU_READY',
                                            'at least 20 GiB free', 'GPU and session deadline authorized',
                                            'pilot additionally requires a separate real quota smoke proof']}, ensure_ascii=False, indent=2))
        return
    if not args.session: p.error('execution requires a new --session directory')
    execute(args, plan)


if __name__ == '__main__': main()
