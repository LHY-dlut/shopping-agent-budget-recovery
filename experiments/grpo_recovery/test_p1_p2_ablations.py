"""CPU contract tests for P1 causal ablations and P2 second-seed replication.

Verifies real Hydra config composition (including Ray env var string typing),
FIFO vs nonblocking proof gating, and backward compatibility with frozen V9.
"""
import json
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
REPO = WORKSPACE / 'upstream'
V9 = HERE / 'ready-v9'

for candidate in (str(HERE), str(REPO), str(REPO / 'src'), str(REPO / 'scripts')):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

import finish_pilot_session as finish
from launch import read
from run_pilot_session import add_measurement, verify_updates
from shopping_grpo.training.grpo.group_quota import quota_settings
from v9_ablation import ARM_PRESETS, cli as v9_cli, verify_nonblocking_updates


@pytest.mark.parametrize(
    'preset,expected_seed,expected_quota_enabled,expected_policy_zero',
    [
        ('v9', 42, True, 'true'),
        ('p1_lr40_fifo', 42, False, 'false'),
        ('p1_no_policy_zero', 42, True, 'false'),
        ('p2_seed43', 43, True, 'true'),
    ],
)
def test_p1_p2_presets_compose_cleanly_with_real_hydra_and_probe(
    monkeypatch, tmp_path, preset, expected_seed, expected_quota_enabled, expected_policy_zero
):
    from omegaconf import OmegaConf
    from scripts import check_grpo_runtime, train_grpo
    from scripts.check_grpo_config import compose_training_config
    from shopping_grpo.training.grpo.profiles import validate_profile_config, validate_profile_environment

    plan = read(V9 / 'plan.json')
    raw_cli = v9_cli(REPO, V9, plan, f'plan-{preset}', 6600, 'pilot', arm_preset=preset)
    measured_cli = add_measurement(raw_cli, tmp_path / 'session', '/tmp/test-pypath')

    for argv in (raw_cli, measured_cli):
        command, env, _ = train_grpo.plan_command(train_grpo.parse_args(argv))
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        cfg = compose_training_config(command[5:])
        resolved = OmegaConf.to_container(cfg, resolve=True)

        check_grpo_runtime.validate_non_thinking(resolved)
        check_grpo_runtime.validate_training_memory_budget(cfg)
        validate_profile_config(resolved, 'baseline')
        validate_profile_environment(env, 'baseline')

        # Common controlled variables across V9, P1, and P2.
        assert resolved['trainer']['total_training_steps'] == 40
        assert resolved['trainer']['save_freq'] == 40
        assert resolved['trainer']['max_actor_ckpt_to_keep'] == 1
        assert resolved['actor_rollout_ref']['actor']['optim']['lr'] == 1.0e-5
        assert resolved['actor_rollout_ref']['actor']['optim']['lr_warmup_steps_ratio'] == 0.0
        assert resolved['actor_rollout_ref']['actor']['kl_loss_coef'] == 0.01
        assert resolved['actor_rollout_ref']['rollout']['n'] == 4
        assert resolved['actor_rollout_ref']['rollout']['max_num_seqs'] == 4
        assert resolved['actor_rollout_ref']['rollout']['agent']['num_workers'] == 4
        assert resolved['shopping_dynamic_sampling']['enable'] is True

        # Preset-specific controlled interventions.
        assert resolved['data']['seed'] == expected_seed
        q = quota_settings(resolved)
        if expected_quota_enabled:
            assert q is not None
            assert q['allow_flexible_fill'] is True
            assert q['retain_pending'] is True
            assert q['deficit_only'] is False
            assert q['max_total_generation_batches'] == 200
        else:
            assert q is None

        policy_zero = resolved['ray_kwargs']['ray_init']['runtime_env']['env_vars'][
            'SHOPPING_NATIVE_POLICY_FAILURE_AS_ZERO'
        ]
        # Ray runtime_env.env_vars requires string values, not Python booleans.
        assert type(policy_zero) is str
        assert policy_zero == expected_policy_zero


def test_p1_fifo_proof_verification_and_cross_mode_rejection(tmp_path):
    plan = finish.read(V9 / 'plan.json')
    output = tmp_path / 'p1-fifo-fixture'
    output.mkdir()
    probe = tmp_path / 'optimizer-probe'
    probe.mkdir()

    native, samples = [], []
    for step in range(1, 41):
        # Realistic FIFO stream: mostly ordinary groups, occasional recovery group, no quota/trained_* keys.
        rollouts = []
        for group in (0, 1):
            is_recovery = step in (4, 20) and group == 1
            for _ in range(4):
                rollouts.append({
                    'uid': f'{step}-{group}',
                    'task_id': step * 10 + group,
                    'task_contract': {'case_id': 'pair/neither'} if is_recovery else None,
                    'reward': {'native_policy_failure': False},
                })
        native.append({
            'event': 'optimizer_step',
            'global_step': step,
            'rollouts': rollouts,
            'metrics': {'actor/grad_norm': 0.25, 'actor/lr': 1e-5},
        })
        samples.append({
            'unix_time': step,
            'sample_parameters_finite': True,
            'sample_gradients_finite': True,
            'sample_delta_l2': 0.001,
            'before_sha256': str(step - 1),
            'after_sha256': str(step),
        })

    (output / 'training_diagnostics.jsonl').write_text('\n'.join(map(json.dumps, native)), encoding='utf-8')
    (probe / 'optimizer-1.jsonl').write_text('\n'.join(map(json.dumps, samples)), encoding='utf-8')

    fifo_quota = verify_nonblocking_updates(output, 40, expect_quota_metrics=False)
    assert fifo_quota['status'] == 'ACTUAL_FIFO_UPDATES_VERIFIED'
    assert fifo_quota['optimized_groups'] == {'ordinary': 78, 'recovery': 2}
    assert fifo_quota['native_policy_failure_zero_rollouts_trained'] == 0

    # Nonblocking verifier must reject FIFO logs lacking quota/trained_* metrics.
    with pytest.raises(ValueError, match='quota metrics missing'):
        verify_nonblocking_updates(output, 40, expect_quota_metrics=True)

    proof_path = tmp_path / 'v9-run.json'
    proof = dict(
        synthetic=False,
        status='REAL_V9_PILOT40_UPDATES_VERIFIED',
        mode='pilot',
        arm_preset='p1_lr40_fifo',
        arm_overrides=list(ARM_PRESETS['p1_lr40_fifo']['overrides']),
        required_updates=40,
        run_id=output.name,
        plan_sha256=finish.sha(V9 / 'plan.json'),
        model_sha256=plan['model']['weight_sha256'],
        updates=verify_updates(output, probe, 40),
        quota=fifo_quota,
    )
    finish.save(proof_path, proof)
    finish.verify_pilot40(V9, output, tmp_path, proof_path)

    # Disguising a FIFO run as V9 nonblocking must fail.
    finish.save(proof_path, dict(proof, arm_preset='v9'))
    with pytest.raises(ValueError, match='quota metrics missing'):
        finish.verify_pilot40(V9, output, tmp_path, proof_path)

    # Disguising a nonblocking run (with quota/trained_* metrics) as FIFO must also fail.
    native[0]['metrics']['quota/trained_ordinary'] = 2
    native[0]['metrics']['quota/trained_recovery'] = 0
    (output / 'training_diagnostics.jsonl').write_text('\n'.join(map(json.dumps, native)), encoding='utf-8')
    with pytest.raises(ValueError, match='unexpected quota metrics'):
        verify_nonblocking_updates(output, 40, expect_quota_metrics=False)
