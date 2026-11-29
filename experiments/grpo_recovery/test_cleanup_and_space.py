"""Tiny filesystem fixtures: never delete an actual model or contact AutoDL."""
import ast
import hashlib
import json
from pathlib import Path

import pytest

import cleanup_duplicate_bases as cleaner
from space_plan import plan,GIB


def fixture(tmp_path):
    root=(tmp_path/'中文 项目').resolve()
    payload=b'tiny synthetic base bytes; not a model'
    for relative in (cleaner.CANONICAL,*cleaner.TARGETS):
        path=root/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(payload)
    protected=[root/Path(cleaner.TARGETS[0]).parent/'lora_adapter/adapter_model.safetensors',
               root/Path(cleaner.TARGETS[1]).parent/'lora_adapter/adapter_config.json',
               root/'outputs/smoke/old/global_step_1/actor/model.pt',
               root/'outputs/pilots/old/global_step_20/actor/optim.pt']
    for path in protected:path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'protected fixture')
    return root,payload,protected


def invoke(root,payload,execute):
    return cleaner.cleanup(root,root/'outputs/audit/cleanup-test',execute=execute,
        expected_sha=hashlib.sha256(payload).hexdigest(),expected_bytes=len(payload))


def test_read_only_plan_never_unlinks_or_creates_journal(tmp_path):
    root,payload,protected=fixture(tmp_path)
    row=invoke(root,payload,False)
    assert row['status']=='VERIFIED_READ_ONLY_PLAN' and row['deleted']==[]
    assert all((root/path).exists() for path in cleaner.TARGETS)
    assert not (root/'outputs/audit/cleanup-test').exists()


def test_only_two_exact_files_unlinked_and_protected_files_preserved(tmp_path):
    root,payload,protected=fixture(tmp_path)
    row=invoke(root,payload,True)
    assert row['deleted']==list(cleaner.TARGETS)
    assert row['status']=='ONLY_TWO_DUPLICATE_BASES_REMOVED_PROTECTED_FILES_UNCHANGED'
    assert not any((root/path).exists() for path in cleaner.TARGETS)
    assert (root/cleaner.CANONICAL).read_bytes()==payload
    assert all(path.read_bytes()==b'protected fixture' for path in protected)
    assert row['protected_before']==row['protected_after']
    receipt=json.loads((root/'outputs/audit/cleanup-test/cleanup-receipt.json').read_text(encoding='utf-8'))
    assert receipt['deleted']==list(cleaner.TARGETS)


def test_wrong_second_file_blocks_all_deletions(tmp_path):
    root,payload,_=fixture(tmp_path)
    (root/cleaner.TARGETS[1]).write_bytes(b'x'*len(payload))
    with pytest.raises(ValueError,match='SHA'):invoke(root,payload,True)
    assert all((root/path).exists() for path in cleaner.TARGETS)


def test_missing_target_never_causes_other_cleanup(tmp_path):
    root,payload,_=fixture(tmp_path)
    (root/cleaner.TARGETS[1]).unlink()
    with pytest.raises(FileNotFoundError):invoke(root,payload,True)
    assert (root/cleaner.TARGETS[0]).exists() and (root/cleaner.CANONICAL).read_bytes()==payload


def test_hardlinked_target_rejected_as_different_reclaim_assumption(tmp_path):
    import os
    root,payload,_=fixture(tmp_path)
    target=root/cleaner.TARGETS[0]
    os.link(target,target.with_name('another-copy.safetensors'))
    with pytest.raises(ValueError,match='linked'):invoke(root,payload,True)
    assert all((root/path).exists() for path in cleaner.TARGETS)


def test_external_audit_path_cannot_receive_a_cleanup_journal(tmp_path):
    root,payload,_=fixture(tmp_path)
    with pytest.raises(ValueError,match='outputs/audit'):
        cleaner.cleanup(root,tmp_path/'outside',execute=True,
            expected_sha=hashlib.sha256(payload).hexdigest(),expected_bytes=len(payload))
    assert all((root/path).exists() for path in cleaner.TARGETS)


def test_target_mutation_after_hash_is_detected_before_unlink(tmp_path,monkeypatch):
    root,payload,_=fixture(tmp_path)
    original=cleaner.protected_snapshot;calls=[]
    def snapshot(project):
        calls.append(True)
        if len(calls)==2:(root/cleaner.TARGETS[0]).write_bytes(b'x'*len(payload))
        return original(project)
    monkeypatch.setattr(cleaner,'protected_snapshot',snapshot)
    with pytest.raises(ValueError,match='changed'):invoke(root,payload,True)
    assert all((root/path).exists() for path in cleaner.TARGETS)


def test_partial_unlink_failure_is_durable_and_not_success(tmp_path,monkeypatch):
    root,payload,protected=fixture(tmp_path)
    original=Path.unlink
    def fail_second(path,*args,**kwargs):
        if path==root/cleaner.TARGETS[1]:raise OSError('synthetic unlink failure')
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'unlink',fail_second)
    with pytest.raises(OSError,match='synthetic'):invoke(root,payload,True)
    row=json.loads((root/'outputs/audit/cleanup-test/cleanup-receipt.json').read_text(encoding='utf-8'))
    assert row['status']=='FAILED_OR_PARTIAL_CLEANUP_RECORDED' and row['deleted']==[cleaner.TARGETS[0]]
    assert (root/cleaner.TARGETS[1]).exists() and all(path.exists() for path in protected)


def test_combined_storage_is_not_just_one_checkpoint_or20_gib():
    after_two=25797447680
    row=plan(after_two)
    assert row['smoke_only_fits'] and row['pilot_only_fits']
    assert not row['combined_session_fits'] and row['extra_free_needed']==9916710912
    assert row['required_free_for_combined_session']==35714158592
    assert row['free_after_retaining_smoke']<20*GIB


def test_capacity_boundary_and_transfer_plan_keep_full_state_accounting():
    needed=plan(0)['required_free_for_combined_session']
    assert plan(needed)['combined_session_fits'] and not plan(needed-1)['combined_session_fits']
    after_two=25797447680
    assert plan(after_two)['after_smoke_transfer_and_explicit_remote_copy_removal_pilot_fits']


def test_actual_sdk_retains_old_checkpoint_until_successful_new_save():
    sdk=Path(__file__).resolve().parent/'.deps/verl/utils/checkpoint'
    tree=ast.parse((sdk/'checkpoint_manager.py').read_text(encoding='utf-8'))
    methods=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name in {'ensure_checkpoint_capacity','register_checkpoint'}]
    for method in methods:method.decorator_list=[]
    env={};exec(compile(ast.fix_missing_locations(ast.Module(body=methods,type_ignores=[])),'pinned-checkpoint-retention','exec'),env)
    removed=[]
    class State:
        previous_saved_paths=['owned-old']
        remove_previous_save_local_path=lambda self,paths:removed.extend(paths)
    state=State()
    env['ensure_checkpoint_capacity'](state,1)
    assert not removed and state.previous_saved_paths==['owned-old']
    env['register_checkpoint'](state,'owned-new',1)
    assert removed==['owned-old'] and state.previous_saved_paths==['owned-new']
    source=(sdk/'fsdp_checkpoint_manager.py').read_text(encoding='utf-8').split('    def save_checkpoint(',1)[1]
    assert source.rindex('self.register_checkpoint(')>source.index('torch.save(model_state_dict')
