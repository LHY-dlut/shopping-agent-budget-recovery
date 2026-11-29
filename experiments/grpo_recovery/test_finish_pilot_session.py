import json
from pathlib import Path
import pytest
from finish_pilot_session import verified_training, verify_base


@pytest.mark.parametrize('count',[0,2,19,21])
def test_partial_or_smoke_training_cannot_enter_export_evaluation(count):
    with pytest.raises(ValueError):
        verified_training({'status':'TWENTY_UPDATES_AND_SAMPLED_CHANGES_VERIFIED','optimizer_updates':count,'adamw_measurements':count})


def test_verified_twenty_gate():
    verified_training({'status':'TWENTY_UPDATES_AND_SAMPLED_CHANGES_VERIFIED','optimizer_updates':20,'adamw_measurements':20})


def test_base_file_equality(tmp_path):
    a,b=tmp_path/'a',tmp_path/'b';a.write_bytes(b'fixture bytes');b.write_bytes(a.read_bytes())
    assert verify_base(a,b)['status']=='BYTE_IDENTICAL'


def test_equal_tensors_with_different_headers_are_verified_exactly(tmp_path):
    import torch
    from safetensors.torch import save_file
    a,b=tmp_path/'a',tmp_path/'b'
    values={'w':torch.tensor([1.,2.])}
    save_file(values,str(a),metadata={'origin':'a'});save_file(values,str(b),metadata={'origin':'b'})
    assert verify_base(a,b)['status']=='EXACT_TENSOR_EQUALITY_DIFFERENT_SERIALIZATION'
    save_file({'w':torch.tensor([1.,3.])},str(b))
    with pytest.raises(ValueError,match='tensor differs'):verify_base(a,b)
