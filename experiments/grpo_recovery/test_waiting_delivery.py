import ast,hashlib,importlib.util,json,os,shutil
from pathlib import Path
import pytest
from full_checkpoint import sha,read
from launch import verify_payload
from waiting_patch_source import build_sources

HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]/'upstream';B=HERE/'ready-wait-v8';OLD=HERE/'ready-quota-v7-final'


def test_v8_payload_only_changes_sampling_and_sdk_helpers():
    p=read(B/'plan.json');old=read(OLD/'plan.json');verify_payload(B,p)
    assert p['model']==old['model'] and p['data_counts']==old['data_counts']
    assert p['evaluation_protocol_ids']==old['evaluation_protocol_ids']
    for name,value in old['files'].items():
        if name.startswith(('data/','eval_workspace/','baseline/')):assert sha(B/name)==value
    assert read(B/'ablation-lock.json')['reward_sources_sha256']==read(OLD/'ablation-lock.json')['reward_sources_sha256']
    assert (B/'configs/quota_smoke.yaml').read_bytes()==(OLD/'configs/quota_smoke.yaml').read_bytes()


@pytest.mark.parametrize('mode,steps,cap',[('smoke',2,12),('pilot',20,120)])
def test_actual_v8_hydra_budget_reward_and_parent_model_unchanged(monkeypatch,mode,steps,cap):
    from scripts import train_grpo
    from scripts.check_grpo_config import compose_training_config
    from quota_ablation import cli
    from omegaconf import OmegaConf
    command,env,_=train_grpo.plan_command(train_grpo.parse_args(cli(REPO,B,read(B/'plan.json'),'planning-only',1500,mode)))
    for k,v in env.items():monkeypatch.setenv(k,v)
    c=OmegaConf.to_container(compose_training_config(command[5:]),resolve=True)
    q=c['shopping_dynamic_sampling']['effective_quota']
    assert q['retain_same_policy_pending'] and q['deficit_only_generation'] and q['max_total_generation_batches']==cap
    assert c['trainer']['total_training_steps']==steps and c['trainer']['max_actor_ckpt_to_keep']==1
    assert c['shopping_dynamic_sampling']['max_num_gen_batches']==3 and c['shopping_dynamic_sampling']['max_consecutive_skipped_updates']==10
    assert c['actor_rollout_ref']['rollout']['n']==4 and c['actor_rollout_ref']['rollout']['temperature']==1
    assert c['actor_rollout_ref']['actor']['optim']['lr']==1e-6 and c['actor_rollout_ref']['actor']['kl_loss_coef']==.01
    assert c['algorithm']['norm_adv_by_std_in_grpo'] is False and c['actor_rollout_ref']['actor']['loss_agg_mode']=='token-mean'


def test_real_v4_to_v5_upgrade_with_original_backup(tmp_path,monkeypatch):
    from quota_patch_source import build_sources as v4
    original,_,old=v4();_,_,new=build_sources()
    spec=importlib.util.spec_from_file_location('waiting_patch_guard',REPO/'scripts/apply_verl_dynamic_sampling_patch.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    git=Path('C:/Program Files/Git/usr/bin/patch.exe');program=str(git) if git.exists() else shutil.which('patch')
    if not program:pytest.skip('system patch unavailable')
    monkeypatch.setattr(module.shutil,'which',lambda _:program)
    p=tmp_path/'ray_trainer.py';p.write_text(old,encoding='utf-8',newline='\n')
    Path(str(p)+module.BACKUP_SUFFIX).write_text(original,encoding='utf-8',newline='\n')
    module.apply_patch(p);assert p.read_text(encoding='utf-8')==new
    module.restore_patch(p);assert p.read_text(encoding='utf-8')==original


def test_staged_tools_retarget_only_parent_and_keep_all_budgets():
    a=read(HERE/'ready-staged-smoke-v1/manifest.json');b=read(HERE/'ready-staged-smoke-v2/manifest.json')
    assert b['parent_plan_sha256']==sha(B/'plan.json')
    for key in ('gpu_hard_cap_seconds','real_training_timeout_seconds','outer_entry_seconds','required_optimizer_updates','generation_batches_cap','auto_start_pilot'):
        assert a[key]==b[key]
    assert sha(HERE/'ready-staged-smoke-v2/gpu_session_guard.py')==sha(HERE/'ready-staged-smoke-v1/gpu_session_guard.py')
    for name,digest in b['files'].items():assert sha(HERE/'ready-staged-smoke-v2'/name)==digest
