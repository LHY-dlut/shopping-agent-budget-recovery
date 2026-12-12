"""CPU checks for the released loss, action validation, and frozen role counts."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rescore_turns as rs
from csi_loss import CSIPOConfig, compute_combo_csi_loss, sequence_action_logprob
from run_fixed_prefix_probe import _generation_eos_ids
from train_csi_po import backward_combo_direct, backward_combo_two_pass
from verify_dev22 import verify


def test_fast_gathered_sequence_logprob_matches_naive_full_log_softmax():
    """验证仅抽取有效预测位置的 sequence_action_logprob 与全序列 FP32 log_softmax 逐元素等价。"""
    torch.manual_seed(7)
    logits_fast = torch.randn(1, 64, 128, dtype=torch.bfloat16, requires_grad=True)
    logits_naive = logits_fast.detach().clone().requires_grad_(True)
    labels = torch.full((1, 64), -100, dtype=torch.long)
    labels[0, 50:62] = torch.randint(0, 128, (12,))

    for length_norm in (False, True):
        logits_fast.grad = None
        logits_naive.grad = None
        logp_f, ce_f = sequence_action_logprob(logits_fast, labels, length_norm=length_norm)
        (logp_f + ce_f * 0.5).backward()

        # 朴素全序列参考实现
        shift_l = logits_naive[:, :-1, :].float()
        shift_y = labels[:, 1:]
        mask = shift_y != -100
        lp_all = F.log_softmax(shift_l, dim=-1).gather(-1, shift_y.masked_fill(~mask, 0).unsqueeze(-1)).squeeze(-1)
        sum_lp = (lp_all * mask).sum()
        mean_lp = sum_lp / mask.sum()
        logp_n = mean_lp if length_norm else sum_lp
        ce_n = -mean_lp
        (logp_n + ce_n * 0.5).backward()

        assert abs(float((logp_f - logp_n).item())) < 1e-5
        assert abs(float((ce_f - ce_n).item())) < 1e-5
        max_grad_diff = float((logits_fast.grad.float() - logits_naive.grad.float()).abs().max().item())
        assert max_grad_diff < 1e-4


# ---------------------------------------------------------------------------
# 2. 三臂严格公平归因（含 Arm B 同样有提前弃购负例、单来源权重不重复计权）
# ---------------------------------------------------------------------------

def _dummy_raw_ref_ces(has_fork2: bool = True):
    keys = [
        "fork1:within:buy", "fork1:within:rec", "fork1:within:stop",
        "fork1:switch:rec", "fork1:switch:buy", "fork1:switch:stop",
        "fork1:neither:rec", "fork1:neither:buy", "fork1:neither:stop",
    ]
    if has_fork2:
        keys += ["fork2:switch:buy", "fork2:switch:stop", "fork2:neither:stop", "fork2:neither:buy"]
    ref_vals = {k: -2.0 for k in keys}
    raw_vals = {
        "fork1:within:buy": -0.8, "fork1:within:rec": -1.6, "fork1:within:stop": -2.8,
        "fork1:switch:rec": -0.9, "fork1:switch:buy": -1.7, "fork1:switch:stop": -2.6,
        "fork1:neither:rec": -1.8, "fork1:neither:buy": -1.3, "fork1:neither:stop": -1.6,
        "fork2:switch:buy": -1.1, "fork2:switch:stop": -2.1,
        "fork2:neither:stop": -1.9, "fork2:neither:buy": -1.2,
    }
    raw = {k: torch.tensor(raw_vals[k], dtype=torch.float64, requires_grad=True) for k in keys}
    ce_keys = ["fork1:within:buy", "fork1:switch:rec", "fork1:neither:rec"] + (
        ["fork2:switch:buy", "fork2:neither:stop"] if has_fork2 else []
    )
    ces = {k: torch.tensor(1.5, dtype=torch.float64, requires_grad=True) for k in ce_keys}
    return raw, ref_vals, ces


@pytest.mark.parametrize("has_fork2", [True, False])
def test_three_arm_fair_attribution_exact_deltas(has_fork2: bool):
    """验证 B/C/D 三臂唯一增量精确对应 L_cross 与原始边际 L_inv，且 Arm B 同样包含提前弃购负例梯度。"""
    spec = {"has_fork2": has_fork2, "source_weight": 1.0}
    cfg_b = CSIPOConfig(arm="indep_pref", beta=0.2, w_ce=1.0, w_pref=0.5, w_cross=0.5, w_inv=0.25)
    cfg_c = CSIPOConfig(arm="cross_only", beta=0.2, w_ce=1.0, w_pref=0.5, w_cross=0.5, w_inv=0.25)
    cfg_d = CSIPOConfig(arm="csi_po", beta=0.2, w_ce=1.0, w_pref=0.5, w_cross=0.5, w_inv=0.25)

    r_b, ref_b, ce_b = _dummy_raw_ref_ces(has_fork2)
    loss_b, m_b = compute_combo_csi_loss(r_b, ref_b, ce_b, spec, cfg_b)
    g_sw_stop, g_ne_stop = torch.autograd.grad(loss_b, (r_b["fork1:switch:stop"], r_b["fork1:neither:stop"]))
    assert float(g_sw_stop.item()) > 0.0
    assert float(g_ne_stop.item()) > 0.0
    assert m_b["loss_cross_active"] == 0.0 and m_b["loss_inv_active"] == 0.0

    r_c, ref_c, ce_c = _dummy_raw_ref_ces(has_fork2)
    loss_c, m_c = compute_combo_csi_loss(r_c, ref_c, ce_c, spec, cfg_c)
    assert abs((float(loss_c.item()) - float(loss_b.item())) - (0.5 * m_c["loss_cross_raw"])) < 1e-12
    assert m_c["loss_inv_active"] == 0.0

    r_d, ref_d, ce_d = _dummy_raw_ref_ces(has_fork2)
    loss_d, m_d = compute_combo_csi_loss(r_d, ref_d, ce_d, spec, cfg_d)
    assert abs((float(loss_d.item()) - float(loss_c.item())) - (0.25 * m_d["loss_inv_raw"])) < 1e-12
    assert m_d["loss_inv_raw"] > 0.0 and m_d["inv_triggered_any"] == 1.0


@pytest.mark.parametrize("arm, w_pref", [
    ("indep_pref", 0.0), ("indep_pref", 0.5), ("cross_only", 0.5), ("csi_po", 0.5)
])
def test_two_pass_gradient_matches_direct(arm, w_pref):
    """A tiny deterministic CPU model checks the actual two-pass backward path."""
    torch.manual_seed(123)
    device = torch.device("cpu")
    cfg = CSIPOConfig(arm=arm, w_pref=w_pref)
    raw, ref, ces = _dummy_raw_ref_ces()
    candidates = {
        key: {"input_ids": [1, 2, i], "attention_mask": [1, 1, 1], "labels": [-100, -100, i]}
        for i, key in enumerate(raw, start=3)
    }
    combo = dict(candidates=candidates, witness_keys=list(ces), has_fork2=True, source_weight=1.0)

    class TinyLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scores = torch.nn.Embedding(16, 16)

        def forward(self, input_ids, attention_mask, use_cache):
            return SimpleNamespace(logits=self.scores(input_ids))

    model = TinyLM()
    loss = backward_combo_direct(model, combo, ref, cfg, device)["loss_total"]
    grad = model.scores.weight.grad.clone()
    model.zero_grad()
    actual = backward_combo_two_pass(model, combo, ref, cfg, device)["loss_total"]
    assert actual == pytest.approx(loss)
    torch.testing.assert_close(model.scores.weight.grad, grad, rtol=1e-5, atol=1e-6)


def test_dual_eos():
    tokenizer = SimpleNamespace(eos_token_id=248046)
    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=248044))
    assert _generation_eos_ids(tokenizer, model) == [248044, 248046]


BUY = "<tool_call>\n<function=buy_now>\n</function>\n</tool_call>"
TOOLS = {
    "buy_now": {"type": "object", "properties": {}, "additionalProperties": False},
    "open_product": {"type": "object", "properties": {"asin": {"type": "string"}},
                     "additionalProperties": False, "required": ["asin"]},
}


@pytest.mark.parametrize("eos", ["<|im_end|>", "<|endoftext|>"])
def test_first_frozen_eos_ends_turn_without_discarding_earlier_calls(eos):
    text = BUY + eos + "\n<|im_start|>assistant\n" + BUY
    assert rs.parse_first_turn(text, {}, TOOLS) == (BUY, eos, "buy", "buy_now", {})
    double = BUY + "\n" + text
    assert rs.parse_first_turn(double, {}, TOOLS)[2] == "invalid"


def test_no_eos_preserves_full_text_and_applies_tool_schema():
    assert rs.parse_first_turn(BUY, {}, TOOLS) == (BUY, None, "buy", "buy_now", {})
    assert rs.parse_first_turn(BUY + "\n" + BUY, {}, TOOLS)[2] == "invalid"
    assert rs.parse_first_turn(BUY[:-10], {}, TOOLS)[2] == "invalid"
    assert rs.parse_first_turn('{"name":"buy_now","arguments":[]}', {}, TOOLS)[2] == "invalid"
    assert rs.parse_first_turn('{"name":"open_product","arguments":{}}', {}, TOOLS)[2] == "invalid_args"


def test_dev22_action_gate(capsys):
    verify()
    output = capsys.readouterr().out
    assert "C pairwise ranking: 119/132" in output
    assert "stop ranked above buy 22/22, legal stop 2/22, prev_page 18/22" in output
    assert "STOP_AT_STAGE1_REEXAMINE" in output
