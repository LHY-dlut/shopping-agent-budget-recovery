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
