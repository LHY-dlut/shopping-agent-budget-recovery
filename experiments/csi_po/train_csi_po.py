#!/usr/bin/env python3
"""独立三臂 CSI-PO (Counterfactual Sensitivity-Invariance Preference Optimization) LoRA 训练器。

训练设置：
1. 三臂（Arm B `indep_pref` / Arm C `cross_only` / Arm D `csi_po`）共享完全相同的父权重、
   训练样本、正负候选动作（含 Fork-1 提前弃购负例）、参考策略 logp 缓存、来源组合权重、
   LoRA 初始化张量哈希与优化步调度，唯一差异为损失中的 (L_cross, L_inv) 开关。
2. 内存安全两阶段链式法则回传（2-pass exact chain-rule backward）：Pass 1 无梯度收集组合内
   所有候选 logp，在标量图上求精确偏导 dL/ds_k 与 dL/dce_k，Pass 2 逐条序列带梯度回传；
   保持两次前向确定性时，梯度与直接构图回传等价。
3. 参考策略 logp 通过 PEFT `disable_adapter()` 在启动前一次性预计算并落盘复用（无需加载第二份
   2B 基座权重），保证三臂 ref_logprobs 逐字节一致。
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Mapping, Sequence

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from csi_loss import (
    ARM_SPECS,
    CSIPOConfig,
    compute_detached_combo_gradients,
    sequence_action_logprob,
)

IGNORE_INDEX = -100

DEFAULT_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    # Qwen3.5 文本层包含 Gated DeltaNet 线性注意力投影，必须与历史 LoRA SFT 配方一致。
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
)


def _arm_label(cfg: CSIPOConfig) -> str:
    # 纯 CE 复用 B 的执行入口，按实际偏好权重区分报告标签。
    if cfg.arm == "indep_pref" and cfg.w_pref == 0:
        return "Pure CE"
    return ARM_SPECS[cfg.arm]["label"]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def normalize_messages_for_chat_template(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]] | None:
    """将 OpenAI tool-call JSON 字符串参数转为 Qwen3.5 chat template 所需的 dict。"""
    normalized = deepcopy(list(messages))
    for message in normalized:
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            arguments = function.get("arguments")
            if not isinstance(arguments, str):
                continue
            try:
                parsed = json.loads(arguments)
            except json.JSONDecodeError:
                return None
            if not isinstance(parsed, dict):
                return None
            function["arguments"] = parsed
    return normalized


def _token_ids(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def _common_prefix_length(left: Sequence[int], right: Sequence[int]) -> int:
    n = 0
    for a, b in zip(left, right):
        if a != b:
            break
        n += 1
    return n


def encode_supervised_sequence(
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    max_length: int = 8192,
    supervised_message_indices: Sequence[int] | None = None,
    chat_template: Any = None,
) -> dict[str, Any]:
    """渲染单条轨迹并生成仅覆盖指定 assistant 回合的 labels（严禁截断）。"""
    template = chat_template or tokenizer
    rendered = normalize_messages_for_chat_template(messages)
    if rendered is None:
        raise ValueError("invalid tool_calls JSON arguments in messages")
    assistant_indices = [i for i, m in enumerate(rendered) if m.get("role") == "assistant"]
    if supervised_message_indices is not None:
        indices = sorted(set(int(i) for i in supervised_message_indices))
        if not indices or any(i not in assistant_indices for i in indices):
            raise ValueError(f"invalid supervised_message_indices={supervised_message_indices}")
        target_indices = indices
    else:
        target_indices = assistant_indices
    if not target_indices:
        raise ValueError("no assistant messages to supervise")

    full_text = template.apply_chat_template(
        rendered,
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    input_ids = _token_ids(tokenizer, full_text)
    if len(input_ids) > int(max_length):
        raise ValueError(f"sequence length {len(input_ids)} exceeds max_length={max_length}")

    labels = [IGNORE_INDEX] * len(input_ids)
    for idx in target_indices:
        prefix_text = template.apply_chat_template(
            rendered[:idx],
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        through_text = template.apply_chat_template(
            rendered[: idx + 1],
            tools=tools,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        prefix_ids = _token_ids(tokenizer, prefix_text)
        through_ids = _token_ids(tokenizer, through_text)
        start = _common_prefix_length(prefix_ids, through_ids)
        end = len(through_ids)
        if start >= end or end > len(input_ids) or input_ids[:end] != through_ids:
            raise ValueError(f"assistant boundary mismatch at message index {idx}")
        labels[start:end] = input_ids[start:end]

    sup_count = sum(v != IGNORE_INDEX for v in labels)
    if sup_count <= 0:
        raise ValueError("zero supervised tokens after template masking")
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
        "total_tokens": len(input_ids),
        "supervised_tokens": sup_count,
    }


def encode_combo_unit(
    combo: Mapping[str, Any],
    tokenizer: Any,
    *,
    max_length: int = 8192,
    chat_template: Any = None,
) -> dict[str, Any]:
    """将单个来源组合的全部候选动作编码为精确 token 序列。"""
    tools = combo.get("tools") or []
    encoded_candidates: dict[str, dict[str, Any]] = {}
    witness_keys: list[str] = []

    for cand in combo["candidates"]:
        key = str(cand["key"])
        prefix_msgs = combo["contexts"][cand["context_key"]]
        full_msgs = list(prefix_msgs) + [cand["assistant_message"]]
        target_idx = len(prefix_msgs)
        enc = encode_supervised_sequence(
            full_msgs,
            tools,
            tokenizer,
            max_length=max_length,
            supervised_message_indices=[target_idx],
            chat_template=chat_template,
        )
        encoded_candidates[key] = enc
        if cand.get("is_witness"):
            witness_keys.append(key)

    encoded_continuations: list[dict[str, Any]] = []
    for cont in combo.get("continuation_ce_samples") or []:
        enc_c = encode_supervised_sequence(
            cont["messages"],
            tools,
            tokenizer,
            max_length=max_length,
            supervised_message_indices=[int(cont["supervised_message_index"])],
            chat_template=chat_template,
        )
        encoded_continuations.append(
            {
                "key": str(cont["key"]),
                "position_id": str(cont["position_id"]),
                "cell": str(cont["cell"]),
                "tool": str(cont["tool"]),
                "position_weight": float(cont.get("position_weight", 0.5)),
                "encoded": enc_c,
            }
        )

    return {
        "pair": combo["pair"],
        "route": combo["route"],
        "sources": list(combo["sources"]),
        "has_fork2": bool(combo["has_fork2"]),
        "source_weight": float(combo.get("source_weight", 1.0)),
        "candidates": encoded_candidates,
        "witness_keys": sorted(witness_keys),
        "continuation_ce_samples": encoded_continuations,
    }


def _forward_logp_ce(
    model: torch.nn.Module,
    encoded: Mapping[str, Any],
    device: torch.device,
    *,
    length_norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    input_ids = torch.tensor([encoded["input_ids"]], dtype=torch.long, device=device)
    attention_mask = torch.tensor([encoded["attention_mask"]], dtype=torch.long, device=device)
    labels = torch.tensor([encoded["labels"]], dtype=torch.long, device=device)
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    return sequence_action_logprob(outputs.logits, labels, length_norm=length_norm)


def compute_reference_logprobs(
    model: torch.nn.Module,
    encoded_combos: Sequence[Mapping[str, Any]],
    device: torch.device,
    *,
    length_norm: bool = False,
) -> dict[str, dict[str, float]]:
    """计算参考策略（未挂 LoRA 的父权重）在全部候选动作上的精确对数概率。"""
    was_training = model.training
    model.eval()
    ref_map: dict[str, dict[str, float]] = {}

    disable_ctx = getattr(model, "disable_adapter", None)
    with torch.no_grad():
        if callable(disable_ctx):
            with disable_ctx():
                for combo in encoded_combos:
                    pair_id = str(combo["pair"])
                    ref_map[pair_id] = {}
                    for key, enc in sorted(combo["candidates"].items()):
                        logp, _ = _forward_logp_ce(model, enc, device, length_norm=length_norm)
                        ref_map[pair_id][key] = float(logp.item())
        else:
            for combo in encoded_combos:
                pair_id = str(combo["pair"])
                ref_map[pair_id] = {}
                for key, enc in sorted(combo["candidates"].items()):
                    logp, _ = _forward_logp_ce(model, enc, device, length_norm=length_norm)
                    ref_map[pair_id][key] = float(logp.item())

    if was_training:
        model.train()
    return ref_map


def backward_combo_two_pass(
    model: torch.nn.Module,
    encoded_combo: Mapping[str, Any],
    ref_logps: Mapping[str, float],
    cfg: CSIPOConfig,
    device: torch.device,
    *,
    loss_scale: float = 1.0,
) -> dict[str, float]:
    """两阶段显存安全精确回传：先 no_grad 求标量偏导，再逐序列带梯度回传。"""
    candidates: Mapping[str, Mapping[str, Any]] = encoded_combo["candidates"]
    witness_set = set(encoded_combo["witness_keys"])

    # Pass 1: 无梯度收集当前策略下的原始候选 logp 与见证 CE（与 Pass 2 保持完全一致的模式与确定性）
    raw_logp_values: dict[str, float] = {}
    ce_values: dict[str, float] = {}
    with torch.no_grad():
        for key, enc in sorted(candidates.items()):
            logp, ce = _forward_logp_ce(model, enc, device, length_norm=cfg.length_norm)
            raw_logp_values[key] = float(logp.item())
            if key in witness_set:
                ce_values[key] = float(ce.item())

    # 在标量计算图上直接对当前策略原始 logp 与 CE 求精确偏导（独立偏好与跨界用参考校准，同侧用原始边际）
    d_raw_logps, d_ces, metrics = compute_detached_combo_gradients(
        raw_logp_values,
        ref_logps,
        ce_values,
        {"has_fork2": encoded_combo["has_fork2"], "source_weight": encoded_combo["source_weight"]},
        cfg,
    )

    # Pass 2: 逐条候选带梯度回传（峰值显存恒定为单条序列）
    for key, enc in sorted(candidates.items()):
        w_logp = float(d_raw_logps.get(key, 0.0)) * float(loss_scale)
        w_ce = float(d_ces.get(key, 0.0)) * float(loss_scale) if key in witness_set else 0.0
        if abs(w_logp) == 0.0 and abs(w_ce) == 0.0:
            continue
        logp, ce = _forward_logp_ce(model, enc, device, length_norm=cfg.length_norm)
        surrogate = logp * w_logp + ce * w_ce
        surrogate.backward()

    return metrics


def backward_combo_direct(
    model: torch.nn.Module,
    encoded_combo: Mapping[str, Any],
    ref_logps: Mapping[str, float],
    cfg: CSIPOConfig,
    device: torch.device,
    *,
    loss_scale: float = 1.0,
) -> dict[str, float]:
    """直接构图回传（主要用于 CPU 单元测试验证与两阶段链式法则梯度逐元素等价）。"""
    from csi_loss import compute_combo_csi_loss

    candidates: Mapping[str, Mapping[str, Any]] = encoded_combo["candidates"]
    witness_set = set(encoded_combo["witness_keys"])
    raw_logps: dict[str, torch.Tensor] = {}
    ces: dict[str, torch.Tensor] = {}
    for key, enc in sorted(candidates.items()):
        logp, ce = _forward_logp_ce(model, enc, device, length_norm=cfg.length_norm)
        raw_logps[key] = logp
        if key in witness_set:
            ces[key] = ce
    total, metrics = compute_combo_csi_loss(
        raw_logps,
        ref_logps,
        ces,
        {"has_fork2": encoded_combo["has_fork2"], "source_weight": encoded_combo["source_weight"]},
        cfg,
    )
    (total * float(loss_scale)).backward()
    return metrics


def build_step_schedule(
    num_combos: int,
    num_replays: int,
    *,
    epochs: int = 1,
    replay_per_step: int = 2,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """构造三臂严格一致的确定性优化步调度表（每步 1 个来源组合 + K 条普通回放）。"""
    if num_combos <= 0:
        raise ValueError("num_combos must be positive")
    if replay_per_step < 0:
        raise ValueError("replay_per_step must be non-negative")
    rng = random.Random(int(seed))
    replay_pool: list[int] = []
    schedule: list[dict[str, Any]] = []

    for epoch in range(int(epochs)):
        combo_order = list(range(num_combos))
        rng.shuffle(combo_order)
        for combo_idx in combo_order:
            replays: list[int] = []
            if num_replays > 0 and replay_per_step > 0:
                while len(replays) < replay_per_step:
                    if not replay_pool:
                        replay_pool = list(range(num_replays))
                        rng.shuffle(replay_pool)
                    replays.append(replay_pool.pop())
            schedule.append(
                {
                    "step": len(schedule) + 1,
                    "epoch": epoch + 1,
                    "combo_idx": combo_idx,
                    "replay_indices": replays,
                }
            )
    return schedule


def trainable_param_snapshot(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: param.detach().float().cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def parameter_delta_l2(
    before: Mapping[str, torch.Tensor],
    model: torch.nn.Module,
) -> float:
    sq = 0.0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        diff = param.detach().float().cpu() - before[name]
        sq += float(torch.sum(diff * diff).item())
    return math.sqrt(sq)


def _init_adapter_hash(adapter_dir: Path) -> str:
    """按张量名排序计算 safetensors 载荷哈希，忽略 header 顺序差异。"""
    st_path = adapter_dir / "adapter_model.safetensors"
    if not st_path.is_file():
        return ""
    h = hashlib.sha256()
    with st_path.open("rb") as f:
        header_size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(header_size))
        for k in sorted(set(header) - {"__metadata__"}):
            v = header[k]
            lo, hi = v["data_offsets"]
            h.update(json.dumps([k, v["dtype"], v["shape"]], separators=(",", ":")).encode())
            f.seek(8 + header_size + lo)
            raw = f.read(hi - lo)
            if len(raw) != hi - lo:
                raise ValueError("incomplete safetensors payload")
            h.update(raw)
    return h.hexdigest()


def run_training_loop(
    model: torch.nn.Module,
    encoded_combos: Sequence[Mapping[str, Any]],
    encoded_replays: Sequence[Mapping[str, Any]],
    ref_logprobs: Mapping[str, Mapping[str, float]],
    cfg: CSIPOConfig,
    *,
    lr: float = 1e-4,
    weight_decay: float = 0.0,
    max_grad_norm: float = 1.0,
    w_replay: float = 1.0,
    w_continuation: float = 1.0,
    epochs: int = 1,
    replay_per_step: int = 2,
    max_steps: int = -1,
    seed: int = 42,
    device: torch.device | None = None,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """核心训练循环（CPU 单元测试与 GPU LoRA 正式训练共用同一实现）。"""
    if device is None:
        device = next(model.parameters()).device

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("no trainable parameters found")

    before_snap = trainable_param_snapshot(model)
    optimizer = torch.optim.AdamW(trainable_params, lr=float(lr), weight_decay=float(weight_decay))
    schedule = build_step_schedule(
        len(encoded_combos),
        len(encoded_replays),
        epochs=epochs,
        replay_per_step=replay_per_step,
        seed=seed,
    )
    if max_steps > 0:
        schedule = schedule[:max_steps]

    model.train()
    step_logs: list[dict[str, Any]] = []
    t_start = time.monotonic()

    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)

    for item in schedule:
        t0 = time.monotonic()
        optimizer.zero_grad(set_to_none=True)

        combo = encoded_combos[item["combo_idx"]]
        pair_id = str(combo["pair"])
        combo_metrics = backward_combo_two_pass(
            model,
            combo,
            ref_logprobs[pair_id],
            cfg,
            device,
            loss_scale=1.0,
        )

        # 三臂完全共享的跨商品延续 CE：放在对应来源更新步内，同一位置的 switch/neither 各占 0.5 权重
        cont_items = combo.get("continuation_ce_samples") or []
        cont_positions = {c["position_id"] for c in cont_items}
        cont_weighted_loss = 0.0
        if cont_items and w_continuation > 0.0:
            total_pos_weight = sum(float(c["position_weight"]) for c in cont_items)
            if total_pos_weight <= 0.0:
                raise ValueError(f"invalid continuation weights for {pair_id}")
            for cont in cont_items:
                # 同一位置两个预算条件各占 position_weight=0.5，对所有位置取等权平均
                scale = float(w_continuation) * float(cont["position_weight"]) / total_pos_weight
                _, c_ce = _forward_logp_ce(
                    model,
                    cont["encoded"],
                    device,
                    length_norm=cfg.length_norm,
                )
                (c_ce * scale).backward()
                cont_weighted_loss += float(c_ce.detach().item()) * (float(cont["position_weight"]) / total_pos_weight)

        replay_losses: list[float] = []
        replay_ids = item["replay_indices"]
        if replay_ids and w_replay > 0.0:
            scale = float(w_replay) / float(len(replay_ids))
            for ridx in replay_ids:
                _, r_ce = _forward_logp_ce(
                    model,
                    encoded_replays[ridx],
                    device,
                    length_norm=cfg.length_norm,
                )
                (r_ce * scale).backward()
                replay_losses.append(float(r_ce.detach().item()))

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm).item())
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"non-finite grad_norm={grad_norm} at step {item['step']} ({pair_id})")
        optimizer.step()

        elapsed = time.monotonic() - t0
        rec = {
            "step": int(item["step"]),
            "epoch": int(item["epoch"]),
            "arm": cfg.arm,
            "pair": pair_id,
            "has_fork2": bool(combo["has_fork2"]),
            "continuation_samples": len(cont_items),
            "continuation_positions": len(cont_positions),
            "loss_continuation": cont_weighted_loss,
            "replay_count": len(replay_losses),
            "loss_replay": sum(replay_losses) / len(replay_losses) if replay_losses else 0.0,
            "grad_norm": grad_norm,
            "step_seconds": round(elapsed, 4),
            **combo_metrics,
        }
        step_logs.append(rec)
        if log_path is not None:
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")

    total_seconds = time.monotonic() - t_start
    delta_l2 = parameter_delta_l2(before_snap, model)
    peak_mem_mib = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
        if device.type == "cuda"
        else 0.0
    )

    return {
        "schema": "csi-po-train-summary-v1",
        "arm": cfg.arm,
        "arm_label": _arm_label(cfg),
        "config": {
            "beta": cfg.beta,
            "cross_margin": cfg.cross_margin,
            "inv_tolerance": cfg.inv_tolerance,
            "w_ce": cfg.w_ce,
            "w_pref": cfg.w_pref,
            "w_cross": cfg.effective_w_cross,
            "w_inv": cfg.effective_w_inv,
            "w_replay": float(w_replay),
            "w_continuation": float(w_continuation),
            "length_norm": cfg.length_norm,
            "lr": float(lr),
            "epochs": int(epochs),
            "replay_per_step": int(replay_per_step),
            "seed": int(seed),
        },
        "optimizer_steps": len(step_logs),
        "combos_total": len(encoded_combos),
        "continuation_samples_total": sum(len(c.get("continuation_ce_samples") or []) for c in encoded_combos),
        "continuation_positions_total": sum(
            len({s["position_id"] for s in (c.get("continuation_ce_samples") or [])}) for c in encoded_combos
        ),
        "continuation_samples_trained": sum(r["continuation_samples"] for r in step_logs),
        "replays_total": len(encoded_replays),
        "parameter_delta_l2": delta_l2,
        "grad_norm_min": min(r["grad_norm"] for r in step_logs),
        "grad_norm_max": max(r["grad_norm"] for r in step_logs),
        "mean_loss_total": sum(r["loss_total"] for r in step_logs) / len(step_logs),
        "mean_loss_ce": sum(r["loss_ce"] for r in step_logs) / len(step_logs),
        "mean_loss_pref": sum(r["loss_pref"] for r in step_logs) / len(step_logs),
        "mean_loss_cross_raw": sum(r["loss_cross_raw"] for r in step_logs) / len(step_logs),
        "mean_loss_inv_raw": sum(r["loss_inv_raw"] for r in step_logs) / len(step_logs),
        "mean_cross_gap": sum(r["mean_cross_gap"] for r in step_logs) / len(step_logs),
        "mean_inv_raw_abs_diff": sum(r["inv_raw_abs_diff_mean"] for r in step_logs) / len(step_logs),
        "inv_triggered_steps": sum(1 for r in step_logs if r["inv_triggered_any"] > 0.0),
        "inv_triggered_buy_steps": sum(1 for r in step_logs if r["inv_triggered_buy"] > 0.0),
        "inv_triggered_stop_steps": sum(1 for r in step_logs if r["inv_triggered_stop"] > 0.0),
        "inv_trigger_rate": round(
            sum(1 for r in step_logs if r["inv_triggered_any"] > 0.0) / max(len(step_logs), 1), 4
        ),
        "total_seconds": round(total_seconds, 3),
        "mean_step_seconds": round(total_seconds / max(len(step_logs), 1), 3),
        "peak_memory_mib": round(peak_mem_mib, 2),
        "log_history": step_logs,
    }


def parent_model_weight_fingerprint(model_path: str | Path) -> str:
    """计算父模型目录内权重文件的真实 SHA256 指纹（支持单文件或分片 safetensors）。"""
    root = Path(model_path)
    single = root / "model.safetensors"
    if single.is_file():
        return _sha256_file(single)
    shards = sorted(root.glob("model-*.safetensors"))
    if shards:
        return _sha256_json({p.name: _sha256_file(p) for p in shards})
    bins = sorted(root.glob("pytorch_model*.bin"))
    if bins:
        return _sha256_json({p.name: _sha256_file(p) for p in bins})
    raise FileNotFoundError(f"no model weight files found under {root}")


def encoded_combos_fingerprint(encoded_combos: Sequence[Mapping[str, Any]]) -> str:
    """对实际分词后的所有候选 input_ids 与 labels 做确定性哈希，绑定模板与分词变化。"""
    h = hashlib.sha256()
    for combo in sorted(encoded_combos, key=lambda c: str(c["pair"])):
        h.update(str(combo["pair"]).encode("utf-8"))
        for key in sorted(combo["candidates"].keys()):
            enc = combo["candidates"][key]
            h.update(key.encode("utf-8"))
            h.update(json.dumps(enc["input_ids"], separators=(",", ":")).encode("utf-8"))
            h.update(json.dumps(enc["labels"], separators=(",", ":")).encode("utf-8"))
    return h.hexdigest()


def build_ref_cache_fingerprint(
    *,
    parent_weight_sha256: str,
    chat_template_sha256: str,
    encoded_inputs_sha256: str,
    bundles_sha256: str,
    length_norm: bool,
    max_length: int,
) -> str:
    """参考策略缓存唯一指纹：同时绑定父权重、模板、实际编码张量、数据包与长度配置。"""
    return _sha256_json(
        {
            "schema": "csi-po-ref-cache-v2",
            "parent_weight_sha256": parent_weight_sha256,
            "chat_template_sha256": chat_template_sha256,
            "encoded_inputs_sha256": encoded_inputs_sha256,
            "bundles_sha256": bundles_sha256,
            "length_norm": bool(length_norm),
            "max_length": int(max_length),
        }
    )


def require_cuda_before_model_load(*, allow_cpu: bool = False) -> None:
    """严守成本与内存红线：在加载 2B 模型前先检查 CUDA，禁止无卡环境误加载大模型。"""
    if (not allow_cpu) and (not torch.cuda.is_available()):
        raise RuntimeError(
            "CUDA GPU is required before loading model weights (refusing to load 2B model on CPU; "
            "pass --allow-cpu only for tiny CPU test models)."
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="三臂 CSI-PO LoRA 训练入口")
    p.add_argument("--arm", required=True, choices=tuple(ARM_SPECS.keys()))
    p.add_argument("--model", required=True, help="常规 SFT 父模型目录")
    p.add_argument("--bundles", type=Path, required=True, help="反事实来源组合 JSONL")
    p.add_argument("--replays", type=Path, required=True, help="普通任务回放 JSONL")
    p.add_argument("--output", type=Path, required=True, help="输出目录（保存 adapter 与 summary）")
    p.add_argument("--ref-cache", type=Path, default=None, help="可选参考策略 logp 缓存路径（三臂共享）")
    p.add_argument("--max-length", type=int, default=8192)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--replay-per-step", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--cross-margin", type=float, default=1.0)
    p.add_argument("--inv-tolerance", type=float, default=0.25)
    p.add_argument("--w-ce", type=float, default=1.0)
    p.add_argument("--w-pref", type=float, default=0.5)
    p.add_argument("--w-cross", type=float, default=0.5)
    p.add_argument("--w-inv", type=float, default=0.25)
    p.add_argument("--w-replay", type=float, default=1.0)
    p.add_argument("--w-continuation", type=float, default=1.0)
    p.add_argument("--length-norm", action="store_true")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    # 偏好学习默认 lora_dropout=0.0，保证两阶段链式法则 Pass 1 / Pass 2 确定性逐位一致。
    p.add_argument("--lora-dropout", type=float, default=0.0)
    p.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="bf16")
    p.add_argument("--attention-implementation", choices=("auto", "sdpa"), default="sdpa")
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true", help="读取 JSONL，打印调度计划与输入指纹，不加载模型")
    p.add_argument("--allow-cpu", action="store_true", help="仅限极小 CPU 测试模型；正式 2B 训练严禁启用")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = CSIPOConfig(
        arm=args.arm,
        beta=args.beta,
        cross_margin=args.cross_margin,
        inv_tolerance=args.inv_tolerance,
        w_ce=args.w_ce,
        w_pref=args.w_pref,
        w_cross=args.w_cross,
        w_inv=args.w_inv,
        length_norm=args.length_norm,
    )
    bundles = [json.loads(l) for l in args.bundles.read_text(encoding="utf-8").splitlines() if l.strip()]
    replays = [json.loads(l) for l in args.replays.read_text(encoding="utf-8").splitlines() if l.strip()]
    schedule = build_step_schedule(
        len(bundles),
        len(replays),
        epochs=args.epochs,
        replay_per_step=args.replay_per_step,
        seed=args.seed,
    )
    if args.max_steps > 0:
        schedule = schedule[: args.max_steps]

    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "DRY_RUN_OK",
                    "arm": cfg.arm,
                    "arm_label": _arm_label(cfg),
                    "w_pref": cfg.w_pref,
                    "bundles": len(bundles),
                    "continuation_samples": sum(len(b.get("continuation_ce_samples") or []) for b in bundles),
                    "replays": len(replays),
                    "planned_steps": len(schedule),
                    "bundles_sha256": _sha256_file(args.bundles),
                    "replays_sha256": _sha256_file(args.replays),
                    "effective_w_cross": cfg.effective_w_cross,
                    "effective_w_inv": cfg.effective_w_inv,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    # 加载任何大模型权重前必须先检查 CUDA（防无卡 2GB 实例 OOM 崩溃）
    require_cuda_before_model_load(allow_cpu=args.allow_cpu)

    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(args.seed)
    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    if args.dtype == "auto":
        torch_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
    else:
        torch_dtype = dtype_map[args.dtype]

    parent_weight_sha = parent_model_weight_fingerprint(args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    jinja_path = Path(args.model) / "chat_template.jinja"
    chat_template_sha = (
        _sha256_file(jinja_path)
        if jinja_path.is_file()
        else hashlib.sha256(str(getattr(tokenizer, "chat_template", "") or "").encode("utf-8")).hexdigest()
    )
    encoded_combos = [encode_combo_unit(b, tokenizer, max_length=args.max_length) for b in bundles]
    encoded_replays = [
        encode_supervised_sequence(r["messages"], r.get("tools") or [], tokenizer, max_length=args.max_length)
        for r in replays
    ]
    encoded_inputs_sha = encoded_combos_fingerprint(encoded_combos)

    model_kwargs: dict[str, Any] = {"torch_dtype": torch_dtype, "trust_remote_code": True}
    if args.attention_implementation != "auto":
        model_kwargs["attn_implementation"] = args.attention_implementation
    auto_cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    if getattr(auto_cfg, "model_type", "") == "qwen3_5":
        from transformers import AutoModelForMultimodalLM
        base_model = AutoModelForMultimodalLM.from_pretrained(args.model, **model_kwargs)
    else:
        base_model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)

    if args.gradient_checkpointing:
        base_model.config.use_cache = False
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()
        base_model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=list(DEFAULT_TARGET_MODULES),
        bias="none",
    )
    set_seed(args.seed)
    model = get_peft_model(base_model, lora_cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    args.output.mkdir(parents=True, exist_ok=True)
    init_dir = args.output / "initial_adapter"
    model.save_pretrained(init_dir)
    initial_tensor_sha = _init_adapter_hash(init_dir)

    # 预计算或复用参考策略 logp（绑定父权重 SHA + 模板 SHA + 实际编码张量 SHA）
    cache_fingerprint = build_ref_cache_fingerprint(
        parent_weight_sha256=parent_weight_sha,
        chat_template_sha256=chat_template_sha,
        encoded_inputs_sha256=encoded_inputs_sha,
        bundles_sha256=_sha256_file(args.bundles),
        length_norm=cfg.length_norm,
        max_length=args.max_length,
    )
    ref_logprobs: dict[str, dict[str, float]] | None = None
    if args.ref_cache is not None and args.ref_cache.is_file():
        cached = json.loads(args.ref_cache.read_text(encoding="utf-8"))
        if cached.get("fingerprint") == cache_fingerprint:
            ref_logprobs = cached["ref_logprobs"]
    if ref_logprobs is None:
        t_ref = time.monotonic()
        ref_logprobs = compute_reference_logprobs(
            model, encoded_combos, device, length_norm=cfg.length_norm
        )
        ref_elapsed = round(time.monotonic() - t_ref, 3)
        if args.ref_cache is not None:
            args.ref_cache.parent.mkdir(parents=True, exist_ok=True)
            args.ref_cache.write_text(
                json.dumps(
                    {
                        "fingerprint": cache_fingerprint,
                        "parent_weight_sha256": parent_weight_sha,
                        "chat_template_sha256": chat_template_sha,
                        "encoded_inputs_sha256": encoded_inputs_sha,
                        "compute_seconds": ref_elapsed,
                        "ref_logprobs": ref_logprobs,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )

    summary = run_training_loop(
        model,
        encoded_combos,
        encoded_replays,
        ref_logprobs,
        cfg,
        lr=args.learning_rate,
        w_replay=args.w_replay,
        w_continuation=args.w_continuation,
        epochs=args.epochs,
        replay_per_step=args.replay_per_step,
        max_steps=args.max_steps,
        seed=args.seed,
        device=device,
        log_path=args.output / "step_metrics.jsonl",
    )
    model.save_pretrained(args.output)
    summary["parent_weight_sha256"] = parent_weight_sha
    summary["chat_template_sha256"] = chat_template_sha
    summary["encoded_inputs_sha256"] = encoded_inputs_sha
    summary["ref_cache_fingerprint"] = cache_fingerprint
    summary["initial_adapter_tensor_sha256"] = initial_tensor_sha
    summary["final_adapter_tensor_sha256"] = _init_adapter_hash(args.output)
    summary["ref_logprobs_sha256"] = _sha256_json(ref_logprobs)
    summary["bundles_sha256"] = _sha256_file(args.bundles)
    summary["replays_sha256"] = _sha256_file(args.replays)
    (args.output / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "TRAIN_DONE",
                "arm": cfg.arm,
                "steps": summary["optimizer_steps"],
                "delta_l2": round(summary["parameter_delta_l2"], 6),
                "mean_step_seconds": summary["mean_step_seconds"],
                "peak_memory_mib": summary["peak_memory_mib"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
