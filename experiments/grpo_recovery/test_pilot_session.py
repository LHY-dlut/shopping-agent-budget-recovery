"""Evidence gates on small synthetic diagnostics, never fake model training."""
import json
from pathlib import Path
import pytest
from run_pilot_session import add_measurement, verify_updates


def evidence(tmp_path, count=20):
    output=tmp_path/'output'; probe=tmp_path/'probe'; output.mkdir(); probe.mkdir()
    rows=[{'event':'generation_batch'}]*27+[{'event':'skipped_update'}]*3+[
        {'event':'optimizer_step','global_step':i+1,'metrics':{'actor/grad_norm':.1,'actor/lr':1e-6}} for i in range(count)]
    (output/'training_diagnostics.jsonl').write_text('\n'.join(map(json.dumps,rows)))
    probes=[{'unix_time':i,'sample_parameters_finite':True,'sample_gradients_finite':True,'sample_delta_l2':1e-5,
             'before_sha256':str(i),'after_sha256':str(i+1)} for i in range(count)]
    (probe/'optimizer-1.jsonl').write_text('\n'.join(map(json.dumps,probes)))
    return output,probe


def test_measurement_does_not_change_training_or_sampling_arguments():
    cli=['--model','中文 模型','--required-updates','20']
    result=add_measurement(cli,Path('中文 会话'),'reviewed-path')
    assert result[:len(cli)]==cli and cli==['--model','中文 模型','--required-updates','20']
    assert result[len(cli)]=='--' and not any('temperature' in s or 'reward' in s for s in result[len(cli):])


def test_twenty_real_event_and_sample_records_are_distinct_from_generations(tmp_path):
    result=verify_updates(*evidence(tmp_path))
    assert result['optimizer_updates']==20 and result['adamw_measurements']==20
    assert result['generation_batches']==27 and result['skipped_updates']==3
    assert result['model_performance']=='NOT_RUN'


@pytest.mark.parametrize('count',[0,19,21])
def test_wrong_update_count_is_not_success(tmp_path,count):
    with pytest.raises(ValueError,match='expected20'):verify_updates(*evidence(tmp_path,count))


@pytest.mark.parametrize('field,value',[('sample_delta_l2',0),('sample_gradients_finite',False),('before_sha256','wrong')])
def test_invalid_parameter_measurement_is_rejected(tmp_path,field,value):
    output,probe=evidence(tmp_path);file=probe/'optimizer-1.jsonl';rows=[json.loads(s) for s in file.read_text().splitlines()]
    rows[4][field]=value;file.write_text('\n'.join(map(json.dumps,rows)))
    with pytest.raises(ValueError):verify_updates(output,probe)


def test_repeated_native_counter_is_not_twenty_updates(tmp_path):
    output,probe=evidence(tmp_path)
    file=output/'training_diagnostics.jsonl';rows=[json.loads(s) for s in file.read_text().splitlines()]
    for row in rows:
        if row['event']=='optimizer_step':row['global_step']=1
    file.write_text('\n'.join(map(json.dumps,rows)))
    with pytest.raises(ValueError,match='consecutive'):verify_updates(output,probe)


def test_empty_target_cannot_certify_an_update(tmp_path):
    with pytest.raises(ValueError):verify_updates(tmp_path,tmp_path,required_updates=0)


def test_forty_updates_require_both_the_last_optimizer_event_and_its_measurement(tmp_path):
    output, probe = evidence(tmp_path, count=40)
    result = verify_updates(output, probe, required_updates=40)
    assert result['adamw_measurements'] == result['optimizer_updates'] == 40
    assert result['generation_batches'] == 27 and result['skipped_updates'] == 3

    path = probe / 'optimizer-1.jsonl'
    path.write_text('\n'.join(path.read_text().splitlines()[:-1]))
    with pytest.raises(ValueError, match='got40/39'):
        verify_updates(output, probe, required_updates=40)


def test_pilot_override_reaches_native_trainer_with_measurement(tmp_path):
    from scripts import train_grpo
    from v9_ablation import cli
    from launch import read

    bundle = Path(__file__).resolve().parent / 'ready-v9'
    args = cli(bundle, bundle, read(bundle/'plan.json'), 'pilot40-test', 5400, 'pilot')
    measured = add_measurement(args, tmp_path, 'probe')
    assert measured.count('--') == 1
    parsed = train_grpo.parse_args(measured)
    assert parsed.timeout_seconds == 5400 and parsed.required_updates == 40
    native, _, _ = train_grpo.plan_command(parsed)
    assert native.count('actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.0') == 1
    assert 'ray_kwargs.ray_init.runtime_env.worker_process_setup_hook=grpo_smoke_probe.install' in native
