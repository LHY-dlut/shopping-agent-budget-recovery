"""Plan/check or explicitly execute the V9 nonblocking GRPO recovery run.

V9 changes over V8 (all scoped via V9 config/bundle; V8 and frozen evaluation untouched):
1. Nonblocking family-preference admission with balanced proposals (no hard ordinary gate).
2. Native nonterminal policy failures (guard exhaustion / max_steps / assistant stop without
   env done) scored as valid 0.0 instead of infrastructure_invalid; unverifiable prices stay dropped.
3. LoRA GRPO learning rate raised from 1e-6 to 1e-5, 40 pilot updates, rollout concurrency 4.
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

# P1/P2 实验预设：全部基于冻结 ready-v9 包增量覆写，不修改历史 V9 包或评测协议。
ARM_PRESETS = {
    'v9': {
        'description': 'Frozen V9 baseline: nonblocking admission + native policy failure as 0.0 + lr=1e-5 + 40 steps + seed=42',
        'overrides': (),
        'expect_quota_metrics': True,
    },
    'p1_lr40_fifo': {
        'description': 'P1 primary causal ablation: same lr=1e-5, warmup=0, 40 steps, concurrency=4, seed=42, but disable effective_quota (random FIFO) and native policy failure as 0.0',
        'overrides': (
            'shopping_dynamic_sampling.effective_quota.enable=false',
            'ray_kwargs.ray_init.runtime_env.env_vars.SHOPPING_NATIVE_POLICY_FAILURE_AS_ZERO="false"',
        ),
        'expect_quota_metrics': False,
    },
    'p1_no_policy_zero': {
        'description': 'P1 secondary ablation: keep V9 nonblocking admission + lr=1e-5 + 40 steps + seed=42, only disable native policy failure as 0.0',
        'overrides': (
            'ray_kwargs.ray_init.runtime_env.env_vars.SHOPPING_NATIVE_POLICY_FAILURE_AS_ZERO="false"',
        ),
        'expect_quota_metrics': True,
    },
    'p2_seed43': {
        'description': 'P2 second-seed stability replication: identical V9 40-step recipe with data.seed=43',
        'overrides': (
            'data.seed=43',
        ),
        'expect_quota_metrics': True,
    },
    'v10_gigpo': {
        'description': (
            'V10 GiGPO (arXiv:2505.10978): identical V9 nonblocking 40-step seed=42 recipe '
            'with epistemic-state step-level anchor advantage (gamma=0.95, step_weight=1.0, '
            'mean-centered matching Dr.GRPO norm_adv_by_std_in_grpo=false)'
        ),
        'overrides': (
            '++ray_kwargs.ray_init.runtime_env.env_vars.SHOPPING_GIGPO_ENABLE="true"',
            '++ray_kwargs.ray_init.runtime_env.env_vars.SHOPPING_GIGPO_GAMMA="0.95"',
            '++ray_kwargs.ray_init.runtime_env.env_vars.SHOPPING_GIGPO_STEP_WEIGHT="1.0"',
            '++ray_kwargs.ray_init.runtime_env.env_vars.SHOPPING_GIGPO_NORM_BY_STD="false"',
            '++ray_kwargs.ray_init.runtime_env.env_vars.SHOPPING_GIGPO_EXCLUDE_STEP0="false"',
        ),
        'expect_quota_metrics': True,
        'gigpo_enabled': True,
    },
}


def cli(project, bundle, plan, run_id, timeout, mode, port=5700, arm_preset='v9'):
    if mode not in {'smoke', 'pilot'}:
        raise ValueError('only separate smoke/pilot stages are supported')
    if arm_preset not in ARM_PRESETS:
        raise ValueError(f'unknown arm_preset: {arm_preset!r}')
    count = 2 if mode == 'smoke' else int(plan['pilot']['required_optimizer_updates'])
    config = bundle / 'configs' / ('v9_smoke.yaml' if mode == 'smoke' else 'v9_pilot.yaml')
    command = [
        '--profile', 'baseline',
        '--model', plan['model']['model_path'],
        '--model-revision', plan['model']['base_revision'],
        '--config', str(config),
        '--train-data', str(bundle / 'data/train.parquet'),
        '--val-data', str(bundle / 'data/validation.parquet'),
        '--task-registry', str(bundle / 'data/task-registry.json'),
        '--tool-config', str(bundle / 'data/tools.json'),
        '--environment-manifest', str(bundle / 'environment.json'),
        '--runtime-evidence', str(bundle / 'runtime-evidence.json'),
        '--required-updates', str(count),
        '--timeout-seconds', str(timeout),
        '--output', str(project / 'outputs/pilots/grpo-recovery' / run_id),
        '--env-url', f'http://127.0.0.1:{port}',
    ]
    overrides = []
    if mode == 'pilot':
        # 同一覆写进入配置检查与实际训练，原 V9 包仍可用于验证 smoke 凭据。
        overrides.append('actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.0')
    overrides.extend(ARM_PRESETS[arm_preset]['overrides'])
    if overrides:
        command.extend(['--', *overrides])
    return command


def verify_nonblocking_updates(
    output, required_updates, *, target_groups=2, rollout_n=4, expect_quota_metrics=True
):
    events = [
        json.loads(s)
        for s in (output / 'training_diagnostics.jsonl').read_text(encoding='utf-8').splitlines()
        if s.strip()
    ]
    steps = [e for e in events if e['event'] == 'optimizer_step']
    if len(steps) != required_updates:
        raise ValueError('actual optimizer count differs from the frozen V9 stage')
    totals = Counter()
    breakdown = Counter()
    unique = defaultdict(set)
    policy_failure_rollouts = 0
    for event in steps:
        groups = defaultdict(list)
        for rollout in event['rollouts']:
            groups[rollout['uid']].append(rollout)
            if (rollout.get('reward') or {}).get('native_policy_failure'):
                policy_failure_rollouts += 1
        kinds = Counter()
        for rows in groups.values():
            if len(rows) != rollout_n or len({r['task_id'] for r in rows}) != 1:
                raise ValueError('optimizer received partial/misaligned groups')
            kind = 'recovery' if rows[0].get('task_contract') else 'ordinary'
            if len({bool(r.get('task_contract')) for r in rows}) != 1:
                raise ValueError('mixed family within an optimizer uid')
            kinds[kind] += 1
            totals[kind] += 1
            unique[kind].add(rows[0]['task_id'])
            if kind == 'recovery':
                breakdown[rows[0]['task_contract']['case_id'].rsplit('/', 1)[-1]] += 1
        if sum(kinds.values()) != target_groups:
            raise ValueError('an actual optimizer step did not receive the exact target group total')
        metrics = event.get('metrics') or {}
        if expect_quota_metrics:
            if (
                metrics.get('quota/trained_ordinary', 0) != kinds['ordinary']
                or metrics.get('quota/trained_recovery', 0) != kinds['recovery']
            ):
                raise ValueError('native nonblocking quota metrics missing or inconsistent')
        elif 'quota/trained_ordinary' in metrics or 'quota/trained_recovery' in metrics:
            raise ValueError('unexpected quota metrics present in FIFO ablation run')
    return {
        'status': 'ACTUAL_NONBLOCKING_UPDATES_VERIFIED' if expect_quota_metrics else 'ACTUAL_FIFO_UPDATES_VERIFIED',
        'optimizer_updates': required_updates,
        'optimized_groups': {'ordinary': totals['ordinary'], 'recovery': totals['recovery']},
        'unique_optimized_task_ids': {k: sorted(v) for k, v in unique.items()},
        'recovery_cells': dict(breakdown),
        'native_policy_failure_zero_rollouts_trained': policy_failure_rollouts,
        'generation_batches': sum(e['event'] == 'generation_batch' for e in events),
        'skipped_updates': sum(e['event'] == 'skipped_update' for e in events),
        'model_correctness_improvement': 'NOT_EVALUATED_BY_THIS_CHECK',
    }


def verify_gigpo_diagnostics(log_path, required_updates):
    path = Path(log_path)
    if not path.is_file():
        raise ValueError(f'missing GiGPO diagnostics log: {path}')
    rows = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]
    steps = [r for r in rows if r.get('event') == 'gigpo_advantage_step']
    if len(steps) != required_updates:
        raise ValueError(f'expected {required_updates} GiGPO advantage steps, got {len(steps)}')
    if [r.get('step') for r in steps] != list(range(1, required_updates + 1)):
        raise ValueError('GiGPO advantage step counters are not consecutive 1..N')
    total_nonhome_anchors = 0
    total_step0_anchors = 0
    total_active_turns = 0
    total_nonhome_active_turns = 0
    total_turns = 0
    total_sign_flips = 0
    step_abs_means = []
    for row in steps:
        m = row.get('metrics') or {}
        if m.get('gigpo/alignment_mismatches', -1) != 0.0:
            raise ValueError(f'GiGPO alignment mismatch at step {row.get("step")}: {m}')
        if m.get('gigpo/rows_missing_anchors', -1) != 0.0:
            raise ValueError(f'GiGPO missing turn_anchors at step {row.get("step")}: {m}')
        total_nonhome_anchors += int(m.get('gigpo/nonhome_anchor_groups', 0))
        total_step0_anchors += int(m.get('gigpo/step0_anchor_groups', 0))
        total_active_turns += int(m.get('gigpo/active_turns', 0))
        total_nonhome_active_turns += int(m.get('gigpo/nonhome_active_turns', 0))
        total_turns += int(m.get('gigpo/total_turns', 0))
        total_sign_flips += int(m.get('gigpo/sign_flips', 0))
        step_abs_means.append(float(m.get('gigpo/step_adv_abs_mean', 0.0)))
    if total_active_turns <= 0:
        raise ValueError('GiGPO activated zero turns across the entire run')
    return {
        'status': 'GIGPO_STEP_ADVANTAGE_VERIFIED',
        'steps_verified': len(steps),
        'total_step0_anchor_groups': total_step0_anchors,
        'total_nonhome_anchor_groups': total_nonhome_anchors,
        'total_active_turns': total_active_turns,
        'total_nonhome_active_turns': total_nonhome_active_turns,
        'total_turns': total_turns,
        'total_sign_flips': total_sign_flips,
        'mean_step_adv_abs': sum(step_abs_means) / len(step_abs_means),
        'alignment_mismatches': 0,
        'rows_missing_anchors': 0,
    }


def validate_smoke_proof(proof, bundle, plan):
    quota = proof.get('quota') or {}
    groups = quota.get('optimized_groups') or {}
    if (
        proof.get('synthetic') is not False
        or proof.get('status') != 'REAL_V9_SMOKE_VERIFIED'
        or proof.get('updates', {}).get('optimizer_updates') != 2
        or quota.get('status') != 'ACTUAL_NONBLOCKING_UPDATES_VERIFIED'
        or sum(groups.values()) != 4
        or proof.get('plan_sha256') != sha(bundle / 'plan.json')
        or proof.get('model_sha256') != plan['model']['weight_sha256']
    ):
        raise ValueError('pilot requires a real two-update V9 smoke proof for this exact bundle')


def device_sampler(session, stopped):
    with (session / 'device.jsonl').open('a', encoding='utf-8') as stream:
        while not stopped.is_set():
            try:
                query = subprocess.run(
                    ['nvidia-smi', '--query-gpu=timestamp,memory.used,memory.total,utilization.gpu', '--format=csv,noheader'],
                    capture_output=True, text=True, timeout=5,
                )
                row = {'unix_time': time.time(), 'exit_code': query.returncode, 'device': query.stdout.strip()}
            except Exception as exc:
                row = {'unix_time': time.time(), 'sampling_error': repr(exc)}
            stream.write(json.dumps(row) + '\n')
            stream.flush()
            stopped.wait(5)


def execute(args, plan):
    if plan['sampling_ablation'].get('price_unverifiable_policy') != 'native_v3_invalid_drops_uid_before_contract':
        raise ValueError('training requires the native-price filter revision; build it with build_v9_bundle.py')
    if not sys.platform.startswith('linux'):
        raise ValueError('execution requires reviewed Linux/CUDA environment; local planning is available')
    project, bundle, session = args.project.resolve(), args.bundle.resolve(), args.session.resolve()
    if args.mode == 'pilot' and not args.skip_smoke_proof:
        if not args.smoke_proof:
            raise ValueError('separate real V9 smoke proof required before pilot (or pass --skip-smoke-proof explicitly)')
        validate_smoke_proof(read(args.smoke_proof), bundle, plan)
    if args.control:
        from quota_session_guard import register
        remaining = register(args.control, bundle)
        if args.timeout_seconds + 120 > remaining:
            raise ValueError('stage timeout exceeds remaining work budget after closeout reserve')
    if session.exists() and any(session.iterdir()):
        raise ValueError('use a new session directory; no overwrite or implicit resume')
    spec = importlib.util.spec_from_file_location('v9_frozen_launcher', bundle / 'launch.py')
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    launch.frozen_sources(project, plan)
    ready = read(bundle / 'cpu-ready.json')
    if ready.get('plan_sha256') != sha(bundle / 'plan.json'):
        raise ValueError('prepare this exact bundle in CPU mode before using the GPU')
    session.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(bundle / 'grpo_smoke_probe.py', session / 'grpo_smoke_probe.py')
    arm_preset = getattr(args, 'arm_preset', 'v9')
    preset = ARM_PRESETS[arm_preset]
    gigpo_enabled = bool(preset.get('gigpo_enabled', False))
    gigpo_log = session / 'gigpo-diagnostics.jsonl'
    if gigpo_enabled:
        tools_dir = Path(__file__).resolve().parent
        for mod_name in ('gigpo_step_advantage.py', 'v10_gigpo_hook.py'):
            shutil.copyfile(tools_dir / mod_name, session / mod_name)
    env = launch.environment_variables(project, bundle, ready)
    os.environ.update(env)
    os.environ['PYTHONPATH'] = os.pathsep.join((str(session), '/root/autodl-tmp/cv2guard', env['PYTHONPATH']))
    os.environ.update(
        PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1',
        RAY_USAGE_STATS_ENABLED='0', RAY_TMPDIR=str(project.parent / ('rq-' + args.run_id[-12:])),
        OMP_NUM_THREADS='4',
    )

    def measured(project, folder, plan, run_id, timeout, port, mode='pilot'):
        argv = add_measurement(
            cli(project, folder, plan, run_id, timeout, args.mode, port, arm_preset=arm_preset),
            session,
            os.environ['PYTHONPATH'],
        )
        if gigpo_enabled:
            argv = [
                'ray_kwargs.ray_init.runtime_env.worker_process_setup_hook=v10_gigpo_hook.install'
                if item == 'ray_kwargs.ray_init.runtime_env.worker_process_setup_hook=grpo_smoke_probe.install'
                else item
                for item in argv
            ]
            argv.append(
                '++ray_kwargs.ray_init.runtime_env.env_vars.SHOPPING_GIGPO_LOG_PATH='
                + json.dumps(str(gigpo_log))
            )
        return argv

    launch.training_arguments = measured
    required = 2 if args.mode == 'smoke' else int(plan['pilot']['required_optimizer_updates'])
    record = {
        'schema': 'grpo-v9-run-v1', 'status': 'RUNNING', 'synthetic': False,
        'mode': args.mode, 'arm_preset': arm_preset,
        'arm_overrides': list(preset['overrides']),
        'run_id': args.run_id, 'required_updates': required,
        'plan_sha256': sha(bundle / 'plan.json'),
        'model_sha256': plan['model']['weight_sha256'],
        'pilot_started_automatically': False,
    }
    save(session / 'v9-run.json', record)
    stopped = threading.Event()
    sampler = threading.Thread(target=device_sampler, args=(session, stopped), daemon=True)
    sampler.start()
    started = time.monotonic()
    try:
        launch.smoke(project, bundle, plan, args.run_id, args.timeout_seconds, args.port, mode='pilot')
        output = project / 'outputs/pilots/grpo-recovery' / args.run_id
        record['updates'] = verify_updates(output, session / 'optimizer-probe', required_updates=required)
        record['quota'] = verify_nonblocking_updates(
            output, required, expect_quota_metrics=preset['expect_quota_metrics']
        )
        if gigpo_enabled:
            record['gigpo'] = verify_gigpo_diagnostics(gigpo_log, required)
        record['status'] = 'REAL_V9_SMOKE_VERIFIED' if args.mode == 'smoke' else f'REAL_V9_PILOT{required}_UPDATES_VERIFIED'
        record['export'] = record['evaluation'] = record['full_state_resume'] = 'NOT_RUN'
        save(session / 'v9-run.json', record)
        if args.mode == 'pilot':
            save(session / 'pilot-verification.json', record['updates'])
    except KeyboardInterrupt:
        record['status'] = 'CANCELLED'
        save(session / 'v9-run.json', record)
        raise
    except BaseException as exc:
        record.update(status='FAILED', error=repr(exc))
        save(session / 'v9-run.json', record)
        raise
    finally:
        stopped.set()
        sampler.join(timeout=7)
        record['wall_seconds_including_startup'] = time.monotonic() - started
        save(session / 'v9-run.json', record)
    print(json.dumps(record, ensure_ascii=False, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('plan', 'check-config', 'run'))
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--mode', choices=('smoke', 'pilot'), default='smoke')
    p.add_argument('--arm-preset', choices=tuple(ARM_PRESETS), default='v9')
    p.add_argument('--run-id', default='v9-smoke-unique-id')
    p.add_argument('--session', type=Path)
    p.add_argument('--smoke-proof', type=Path)
    p.add_argument('--skip-smoke-proof', action='store_true')
    p.add_argument('--control', type=Path, help='optional armed deadline/owned-process directory')
    p.add_argument('--port', type=int, default=5700)
    p.add_argument('--timeout-seconds', type=int, default=1500)
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.run_id):
        p.error('run_id must be a simple unique name')
    max_timeout = 1800 if args.mode == 'smoke' else 7200
    if not 0 < args.timeout_seconds <= max_timeout:
        p.error('stage timeout is out of bounds')
    project, bundle = args.project.resolve(), args.bundle.resolve()
    plan = read(bundle / 'plan.json')
    verify_payload(bundle, plan)
    command = cli(project, bundle, plan, args.run_id, args.timeout_seconds, args.mode, args.port, arm_preset=args.arm_preset)
    if args.action == 'check-config':
        trainer = __import__('launch').module(project, 'train_grpo')
        native, environment, _ = trainer.plan_command(trainer.parse_args(command))
        result = subprocess.run(
            [sys.executable, str(project / 'scripts/check_grpo_config.py'), *native[5:]],
            env=environment, cwd=project, timeout=180,
        )
        raise SystemExit(result.returncode)
    if args.action == 'plan' or not args.execute:
        preset = ARM_PRESETS[args.arm_preset]
        print(json.dumps({
            'status': 'PLANNED', 'mode': args.mode, 'arm_preset': args.arm_preset,
            'arm_description': preset['description'], 'arm_overrides': list(preset['overrides']),
            'argv': command, 'model': plan['model'], 'v9_intervention': plan['sampling_ablation'],
            'execution': 'NOT_RUN',
        }, ensure_ascii=False, indent=2))
        return
    if not args.session:
        p.error('execution requires a new --session directory')
    execute(args, plan)


if __name__ == '__main__':
    main()
