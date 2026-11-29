"""Bounded 20-update entry plus the already-tested, math-preserving AdamW probe."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time


def add_measurement(cli, session, pythonpath):
    separator = [] if '--' in cli else ['--']
    return [*cli, *separator, 'ray_kwargs.ray_init.runtime_env.worker_process_setup_hook=grpo_smoke_probe.install',
            '++ray_kwargs.ray_init.runtime_env.env_vars.SHOPPING_SMOKE_PROBE_DIR=' + json.dumps(str(session / 'optimizer-probe')),
            '++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=' + json.dumps(pythonpath)]


def verify_updates(output, probe_dir, required_updates=20):
    if required_updates not in (2, 20, 40):
        raise ValueError('expected a target of 2, 20 or 40 optimizer updates')
    events = [json.loads(s) for s in (output / 'training_diagnostics.jsonl').read_text().splitlines() if s.strip()]
    native = [e for e in events if e.get('event') == 'optimizer_step']
    probes = [json.loads(s) for p in sorted(probe_dir.glob('optimizer-*.jsonl')) for s in p.read_text().splitlines() if s.strip()]
    probes.sort(key=lambda p: p['unix_time'])
    if len(native) != required_updates or len(probes) != required_updates:
        raise ValueError(f'expected{required_updates} native/AdamW updates, got{len(native)}/{len(probes)}')
    if [event.get('global_step') for event in native] != list(range(1, required_updates + 1)):
        raise ValueError('native optimizer counters must be unique consecutive fresh-run updates')
    for e in native:
        gradient = e['metrics']['actor/grad_norm']; lr = e['metrics']['actor/lr']
        if not math.isfinite(gradient) or gradient <= 0 or not math.isfinite(lr) or lr <= 0:
            raise ValueError('invalid/zero update gradient or learning rate')
    for i, row in enumerate(probes):
        if not row['sample_parameters_finite'] or not row['sample_gradients_finite'] or not math.isfinite(row['sample_delta_l2']) or row['sample_delta_l2'] <= 0:
            raise ValueError('nonfinite/zero sampled parameter change')
        if i and probes[i - 1]['after_sha256'] != row['before_sha256']:
            raise ValueError('parameter sample chain is discontinuous')
    return {'status': 'TWENTY_UPDATES_AND_SAMPLED_CHANGES_VERIFIED' if required_updates == 20 else 'BOUNDED_UPDATES_AND_SAMPLED_CHANGES_VERIFIED', 'optimizer_updates': len(native),
            'adamw_measurements': len(probes), 'generation_batches': sum(e.get('event') == 'generation_batch' for e in events),
            'skipped_updates': sum(e.get('event') == 'skipped_update' for e in events),
            'grad_norms': [e['metrics']['actor/grad_norm'] for e in native],
            'sample_parameter_delta_l2': [p['sample_delta_l2'] for p in probes],
            'scope': '32 deterministic positions per local trainable tensor; not full-parameter L2',
            'model_performance': 'NOT_RUN', 'full_state_resume': 'NOT_RUN', 'independent_rollout_hash_check': 'NOT_RUN'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--session', type=Path, required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--timeout-seconds', type=int, default=3300)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    if not 0 < a.timeout_seconds <= 3600: p.error('training timeout must be in(0,3600]')
    if not a.execute:
        print(json.dumps({'status': 'PLANNED', 'updates': 20, 'training': 'NOT_RUN', 'timeout_seconds': a.timeout_seconds}))
        return
    project, bundle, session = a.project.resolve(), a.bundle.resolve(), a.session.resolve()
    session.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name('grpo_smoke_probe.py')
    target = session / 'grpo_smoke_probe.py'
    if target.exists() and target.read_bytes() != source.read_bytes():
        raise ValueError('existing probe source differs')
    if not target.exists(): shutil.copyfile(source, target)
    spec = importlib.util.spec_from_file_location('bounded_pilot_launch', bundle / 'launch.py')
    launch = importlib.util.module_from_spec(spec); spec.loader.exec_module(launch)
    ready = launch.read(bundle / 'cpu-ready.json')
    os.environ.update(launch.environment_variables(project, bundle, ready))
    guard = '/root/autodl-tmp/cv2guard'
    os.environ['PYTHONPATH'] = os.pathsep.join((str(session), guard, os.environ['PYTHONPATH']))
    os.environ.update(RAY_USAGE_STATS_ENABLED='0', RAY_TMPDIR=str(project.parent / ('rg-' + a.run_id[-12:])),
                      PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4')
    original = launch.training_arguments
    def measured(*args, **kw):
        return add_measurement(original(*args, **kw), session, os.environ['PYTHONPATH'])
    launch.training_arguments = measured
    sys.argv = [str(bundle / 'launch.py'), 'pilot', '--project', str(project), '--bundle', str(bundle),
                '--run-id', a.run_id, '--timeout-seconds', str(a.timeout_seconds), '--execute']
    stopped = threading.Event()
    def sample_device():
        with (session / 'device.jsonl').open('a', encoding='utf-8') as stream:
            while not stopped.is_set():
                try:
                    q = subprocess.run(['nvidia-smi', '--query-gpu=timestamp,memory.used,memory.total,utilization.gpu',
                                        '--format=csv,noheader'], capture_output=True, text=True, timeout=5)
                    row = {'unix_time': time.time(), 'exit_code': q.returncode, 'device': q.stdout.strip(), 'scope': '5s sampled device usage; not exact peak'}
                except Exception as exc:
                    row = {'unix_time': time.time(), 'sampling_error': repr(exc)}
                stream.write(json.dumps(row) + '\n'); stream.flush()
                stopped.wait(5)
    sampler = threading.Thread(target=sample_device, daemon=True); sampler.start()
    try:
        launch.main()
    finally:
        stopped.set(); sampler.join(timeout=7)
    output = project / 'outputs/pilots/grpo-recovery' / a.run_id
    result = verify_updates(output, session / 'optimizer-probe')
    (session / 'pilot-verification.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
