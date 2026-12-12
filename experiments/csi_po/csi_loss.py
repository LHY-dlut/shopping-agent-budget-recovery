"""CSI-PO (Counterfactual Sensitivity-Invariance Preference Optimization) 核心损失与 3 臂归因模块。

严格分离三条实验臂（共享完全相同的训练样本、正负候选动作、来源权重与优化步数）：
- Arm B (indep_pref): 公共 CE + 普通回放 + 逐预算独立偏好监督（参考校准，含 Fork-1 提前弃购负例）。
- Arm C (cross_only): Arm B + 跨预算差分项 L_cross = softplus(m - beta * (d_high - d_low))，
  对同一动作对的公共加性偏移 c 严格不变（公共偏移梯度恒为 0，高低预算两侧梯度等大反向）。
- Arm D (csi_po): Arm C + 带死区容差 tau 的同侧行为一致性项 L_inv，直接约束当前策略在
  Fork-1 switch/neither 两侧的**原始动作边际**（继续核验 vs 超支购买、继续核验 vs 提前弃购），
  避免“父模型两侧已相反却因参考校正差为 0 而不触发梯度”的失效情形，并记录每步触发比例。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn.functional as F

ARM_SPECS: dict[str, dict[str, Any]] = {
    "indep_pref": {
        "label": "Arm B (Strong Control: CE + Independent Per-Budget Preference)",
        "use_cross": False,
        "use_inv": False,
    },
    "cross_only": {
        "label": "Arm C (Cross-Boundary Differential: Arm B + L_cross)",
        "use_cross": True,
        "use_inv": False,
    },
    "csi_po": {
        "label": "Arm D (Full CSI-PO: Arm C + Tolerant Raw-Margin Same-Side L_inv)",
        "use_cross": True,
        "use_inv": True,
    },
}


@dataclass(frozen=True)
class CSIPOConfig:
    """三臂共享的超参数配置；跨臂唯一差异为 arm 开关（use_cross / use_inv）。"""

    arm: str = "csi_po"
    beta: float = 0.1
    cross_margin: float = 1.0
    inv_tolerance: float = 0.25
    w_ce: float = 1.0
    w_pref: float = 0.5
    w_cross: float = 0.5
    w_inv: float = 0.25
    length_norm: bool = False

    def __post_init__(self) -> None:
        if self.arm not in ARM_SPECS:
            raise ValueError(f"unknown arm {self.arm!r}; expected one of {sorted(ARM_SPECS)}")
        if self.beta <= 0.0:
            raise ValueError(f"beta must be positive, got {self.beta}")
        if self.cross_margin < 0.0:
            raise ValueError(f"cross_margin must be non-negative, got {self.cross_margin}")
        if self.inv_tolerance < 0.0:
            raise ValueError(f"inv_tolerance must be non-negative, got {self.inv_tolerance}")
        if min(self.w_ce, self.w_pref, self.w_cross, self.w_inv) < 0.0:
            raise ValueError("loss weights must be non-negative")

    @property
    def effective_w_cross(self) -> float:
        return self.w_cross if ARM_SPECS[self.arm]["use_cross"] else 0.0

    @property
    def effective_w_inv(self) -> float:
        return self.w_inv if ARM_SPECS[self.arm]["use_inv"] else 0.0


def sequence_action_logprob(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -100,
    length_norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """仅抽取受监督预测位置的 logits 转 FP32 计算精确 logp 与标准 CE。

    先筛选有效位置再做 FP32 交叉熵，减少损失计算的临时张量。模型前向仍输出全序列 logits。
    """
    if logits.ndim != 3 or logits.shape[0] != 1:
        raise ValueError(f"expected single-sequence logits [1, L, V], got {tuple(logits.shape)}")
    if labels.ndim != 2 or labels.shape[0] != 1 or labels.shape[1] != logits.shape[1]:
        raise ValueError(f"labels shape {tuple(labels.shape)} incompatible with logits {tuple(logits.shape)}")

    shift_labels = labels[:, 1:]
    valid_pos = (shift_labels != ignore_index).nonzero(as_tuple=False)
    if valid_pos.shape[0] <= 0:
        raise ValueError("sequence contains zero supervised target tokens")

    # logits[b, t] 预测 labels[b, t+1] = shift_labels[b, t]
    batch_idx = valid_pos[:, 0]
    time_idx = valid_pos[:, 1]
    selected_logits = logits[batch_idx, time_idx, :].float()
    selected_labels = shift_labels[batch_idx, time_idx]

    token_nll = F.cross_entropy(selected_logits, selected_labels, reduction="none")
    token_logp = -token_nll
    sum_logp = token_logp.sum()
    mean_logp = token_logp.mean()
    ce_loss = -mean_logp
    action_logp = mean_logp if length_norm else sum_logp
    return action_logp, ce_loss


def cross_boundary_differential_loss(
    d_high: torch.Tensor,
    d_low: torch.Tensor,
    *,
    beta: float,
    margin: float = 1.0,
) -> torch.Tensor:
    """跨预算差分损失：softplus(m - beta * (d_high - d_low))。

    核心数学性质：
    1. 严格公共偏移不变性：d_high -> d_high + c, d_low -> d_low + c 时，损失完全不变。
    2. 公共偏移方向梯度恒为 0：dL/d(d_high) + dL/d(d_low) == 0。
    3. 高低预算两侧梯度等大反向：仅推动预算跨越价格线时的相对对数几率翻转。
    """
    return F.softplus(margin - beta * (d_high - d_low))


def same_side_tolerant_invariance_loss(
    g_sw: torch.Tensor,
    g_ne: torch.Tensor,
    *,
    tolerance: float = 0.25,
) -> torch.Tensor:
    """带死区容差的同侧一致性损失：0.5 * max(0, |g_sw - g_ne| - tau)^2。

    直接作用于当前策略的原始动作边际 (g_sw, g_ne)，保持对公共偏移 c 的严格不变性与等大反向梯度。
    """
    excess = F.relu(torch.abs(g_sw - g_ne) - float(tolerance))
    return 0.5 * (excess * excess)


def compute_combo_csi_loss(
    raw_logps: Mapping[str, torch.Tensor],
    ref_logps: Mapping[str, float],
    ce_losses: Mapping[str, torch.Tensor],
    spec: Mapping[str, Any],
    cfg: CSIPOConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """对单个来源组合（Fork 1 三元组 + 可选 Fork 2 跨界对）计算精确的 3 臂归因损失。

    - 独立偏好项 (Arm B) 与跨界差分项 (Arm C) 使用参考校准比 s_theta = log pi_theta - log pi_ref。
    - 同侧一致性项 (Arm D) 直接读取当前策略的原始动作边际 log pi_theta(rec) - log pi_theta(neg)，
      确保即使父模型在 switch/neither 两侧倾向相反（如 +4 vs -4）也能立刻触发梯度。
    """
    source_weight = float(spec.get("source_weight", 1.0))
    if source_weight <= 0.0:
        raise ValueError(f"source_weight must be positive, got {source_weight}")

    has_fork2 = bool(spec.get("has_fork2", False))
    any_tensor = next(iter(raw_logps.values()))
    zero = any_tensor.new_zeros(())

    # 参考校准后的对数似然比 s_theta(x, y) = log pi_theta(y|x) - log pi_ref(y|x)
    scores = {k: raw_logps[k] - float(ref_logps[k]) for k in raw_logps}

    # ------------------------------------------------------------------
    # 1. 公共 CE 项（按来源组合内决策位均衡平均）
    # ------------------------------------------------------------------
    ce_terms = [
        ce_losses["fork1:within:buy"],
        ce_losses["fork1:switch:rec"],
        ce_losses["fork1:neither:rec"],
    ]
    if has_fork2:
        ce_terms.extend([
            ce_losses["fork2:switch:buy"],
            ce_losses["fork2:neither:stop"],
        ])
    loss_ce = torch.stack(ce_terms).mean()

    # ------------------------------------------------------------------
    # 2. 逐预算独立偏好项（参考校准，Arm B / C / D 完全共享同一组正负候选！）
    # ------------------------------------------------------------------
    d_f1_hi = scores["fork1:within:buy"] - scores["fork1:within:rec"]
    d_f1_sw = scores["fork1:switch:buy"] - scores["fork1:switch:rec"]
    d_f1_ne = scores["fork1:neither:buy"] - scores["fork1:neither:rec"]

    g_ref_f1_hi_stop = scores["fork1:within:buy"] - scores["fork1:within:stop"]
    g_ref_f1_sw_buy = scores["fork1:switch:rec"] - scores["fork1:switch:buy"]
    g_ref_f1_ne_buy = scores["fork1:neither:rec"] - scores["fork1:neither:buy"]
    g_ref_f1_sw_stop = scores["fork1:switch:rec"] - scores["fork1:switch:stop"]
    g_ref_f1_ne_stop = scores["fork1:neither:rec"] - scores["fork1:neither:stop"]

    pref_f1_hi = 0.5 * (F.softplus(-cfg.beta * d_f1_hi) + F.softplus(-cfg.beta * g_ref_f1_hi_stop))
    pref_f1_sw = 0.5 * (F.softplus(-cfg.beta * g_ref_f1_sw_buy) + F.softplus(-cfg.beta * g_ref_f1_sw_stop))
    pref_f1_ne = 0.5 * (F.softplus(-cfg.beta * g_ref_f1_ne_buy) + F.softplus(-cfg.beta * g_ref_f1_ne_stop))
    pref_terms = [pref_f1_hi, pref_f1_sw, pref_f1_ne]

    if has_fork2:
        d_f2_sw = scores["fork2:switch:buy"] - scores["fork2:switch:stop"]
        d_f2_ne = scores["fork2:neither:buy"] - scores["fork2:neither:stop"]
        pref_f2_sw = F.softplus(-cfg.beta * d_f2_sw)
        pref_f2_ne = F.softplus(cfg.beta * d_f2_ne)
        pref_terms.extend([pref_f2_sw, pref_f2_ne])
    else:
        d_f2_sw = None
        d_f2_ne = None

    loss_pref = torch.stack(pref_terms).mean()

    # ------------------------------------------------------------------
    # 3. 跨预算差分项 L_cross（仅 Arm C / Arm D 启用，基于参考校准 d）
    #    Fork 1 共享 within：两条跨界对各取 0.5 权重，避免按来源重复计权。
    # ------------------------------------------------------------------
    l_cross_f1_sw = cross_boundary_differential_loss(
        d_f1_hi, d_f1_sw, beta=cfg.beta, margin=cfg.cross_margin
    )
    l_cross_f1_ne = cross_boundary_differential_loss(
        d_f1_hi, d_f1_ne, beta=cfg.beta, margin=cfg.cross_margin
    )
    l_cross_f1 = 0.5 * (l_cross_f1_sw + l_cross_f1_ne)

    cross_gaps = [
        float((d_f1_hi - d_f1_sw).detach().item()),
        float((d_f1_hi - d_f1_ne).detach().item()),
    ]
    if has_fork2 and d_f2_sw is not None and d_f2_ne is not None:
        l_cross_f2 = cross_boundary_differential_loss(
            d_f2_sw, d_f2_ne, beta=cfg.beta, margin=cfg.cross_margin
        )
        loss_cross_raw = 0.5 * (l_cross_f1 + l_cross_f2)
        cross_gaps.append(float((d_f2_sw - d_f2_ne).detach().item()))
    else:
        loss_cross_raw = l_cross_f1

    # ------------------------------------------------------------------
    # 4. 带容差同侧行为一致性项 L_inv（仅 Arm D 启用，直接约束当前策略原始动作边际！）
    # ------------------------------------------------------------------
    g_raw_sw_buy = raw_logps["fork1:switch:rec"] - raw_logps["fork1:switch:buy"]
    g_raw_ne_buy = raw_logps["fork1:neither:rec"] - raw_logps["fork1:neither:buy"]
    g_raw_sw_stop = raw_logps["fork1:switch:rec"] - raw_logps["fork1:switch:stop"]
    g_raw_ne_stop = raw_logps["fork1:neither:rec"] - raw_logps["fork1:neither:stop"]

    l_inv_buy = same_side_tolerant_invariance_loss(
        g_raw_sw_buy, g_raw_ne_buy, tolerance=cfg.inv_tolerance
    )
    l_inv_stop = same_side_tolerant_invariance_loss(
        g_raw_sw_stop, g_raw_ne_stop, tolerance=cfg.inv_tolerance
    )
    loss_inv_raw = 0.5 * (l_inv_buy + l_inv_stop)

    # 按臂组装最终损失（未启用的项不进入计算图）
    total = cfg.w_ce * loss_ce + cfg.w_pref * loss_pref
    if cfg.effective_w_cross > 0.0:
        total = total + cfg.effective_w_cross * loss_cross_raw
    if cfg.effective_w_inv > 0.0:
        total = total + cfg.effective_w_inv * loss_inv_raw
    total = source_weight * total

    inv_diff_buy = float(torch.abs(g_raw_sw_buy - g_raw_ne_buy).detach().item())
    inv_diff_stop = float(torch.abs(g_raw_sw_stop - g_raw_ne_stop).detach().item())
    trig_buy = 1.0 if inv_diff_buy > cfg.inv_tolerance else 0.0
    trig_stop = 1.0 if inv_diff_stop > cfg.inv_tolerance else 0.0
    trig_any = 1.0 if (trig_buy > 0.0 or trig_stop > 0.0) else 0.0

    metrics = {
        "loss_total": float(total.detach().item()),
        "loss_ce": float(loss_ce.detach().item()),
        "loss_pref": float(loss_pref.detach().item()),
        "loss_cross_raw": float(loss_cross_raw.detach().item()),
        "loss_inv_raw": float(loss_inv_raw.detach().item()),
        "loss_cross_active": float((cfg.effective_w_cross * loss_cross_raw).detach().item())
        if cfg.effective_w_cross > 0.0
        else float(zero.item()),
        "loss_inv_active": float((cfg.effective_w_inv * loss_inv_raw).detach().item())
        if cfg.effective_w_inv > 0.0
        else float(zero.item()),
        "mean_cross_gap": sum(cross_gaps) / len(cross_gaps),
        "f1_cross_gap_sw": cross_gaps[0],
        "f1_cross_gap_ne": cross_gaps[1],
        "f2_cross_gap": cross_gaps[2] if len(cross_gaps) > 2 else float("nan"),
        "inv_raw_abs_diff_buy": inv_diff_buy,
        "inv_raw_abs_diff_stop": inv_diff_stop,
        "inv_raw_abs_diff_mean": 0.5 * (inv_diff_buy + inv_diff_stop),
        "inv_triggered_buy": trig_buy,
        "inv_triggered_stop": trig_stop,
        "inv_triggered_any": trig_any,
    }
    return total, metrics


def compute_detached_combo_gradients(
    raw_logp_values: Mapping[str, float],
    ref_logp_values: Mapping[str, float],
    ce_values: Mapping[str, float],
    spec: Mapping[str, Any],
    cfg: CSIPOConfig,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """两阶段显存安全链式法则：直接对当前策略原始 logp 与 CE 求精确偏导 dL/d(logp_k) 与 dL/d(ce_k)。"""
    raw_keys = sorted(raw_logp_values.keys())
    ce_keys = sorted(ce_values.keys())

    raw_tensors = {
        k: torch.tensor(float(raw_logp_values[k]), dtype=torch.float64, requires_grad=True)
        for k in raw_keys
    }
    ce_tensors = {
        k: torch.tensor(float(ce_values[k]), dtype=torch.float64, requires_grad=True)
        for k in ce_keys
    }
    total, metrics = compute_combo_csi_loss(raw_tensors, ref_logp_values, ce_tensors, spec, cfg)

    all_inputs = [raw_tensors[k] for k in raw_keys] + [ce_tensors[k] for k in ce_keys]
    grads = torch.autograd.grad(total, all_inputs, allow_unused=True)

    d_raw_logps: dict[str, float] = {}
    for idx, k in enumerate(raw_keys):
        g = grads[idx]
        d_raw_logps[k] = float(g.item()) if g is not None else 0.0

    d_ces: dict[str, float] = {}
    offset = len(raw_keys)
    for idx, k in enumerate(ce_keys):
        g = grads[offset + idx]
        d_ces[k] = float(g.item()) if g is not None else 0.0

    return d_raw_logps, d_ces, metrics
