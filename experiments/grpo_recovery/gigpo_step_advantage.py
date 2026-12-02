"""Epistemic-State GiGPO (Group-in-Group Policy Optimization, arXiv:2505.10978) for multi-step shopping agents.

Implements dual-level advantage estimation on top of veRL GRPO without modifying frozen
ShopSimulator rewards or evaluation protocols:
1. Episode-level relative advantage A_ep (preserved from veRL compute_advantage).
2. Step-level anchor-state relative advantage A_step:
   - Each assistant decision turn t records a canonical epistemic state fingerprint derived
     strictly from public visible observations: current page/product/options/price + sorted
     set of (asin, selected_options, selected_price) already observed in prior turns + guard
     retry count.
   - Within each prompt group (uid), turns sharing the exact anchor state across >= 2 distinct
     rollouts form a step-level anchor group.
   - Discounted step return R_{i,t} = gamma^(T_i - 1 - t) * R_ep_i (default gamma=0.95).
   - Combined token-level advantage: A_{i,p} = A_ep_{i,p} + step_weight * A_step_{i,t}
     applied strictly on response_mask == 1 tokens belonging to turn t.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from typing import Any, Mapping, Sequence


def _parse_public_observation(observation_text: str) -> dict[str, Any] | None:
    if not observation_text:
        return None
    try:
        parsed = json.loads(observation_text)
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _normalized_options(raw_options: Any) -> tuple[tuple[str, str], ...]:
    if not isinstance(raw_options, Mapping):
        return ()
    return tuple(sorted((str(k).strip(), str(v).strip()) for k, v in raw_options.items()))


def _canonical_price(raw_price: Any) -> str:
    if raw_price is None:
        return "none"
    try:
        val = float(raw_price)
        if math.isfinite(val):
            return f"{val:.2f}"
    except (TypeError, ValueError):
        pass
    return str(raw_price).strip()


def extract_checked_offer(observation_text: str) -> tuple[str, tuple[tuple[str, str], ...], str] | None:
    """Extract a public (asin, selected_options, selected_price) tuple from a product_detail JSON observation."""
    obs = _parse_public_observation(observation_text)
    if obs is None or obs.get("page_type") != "product_detail":
        return None
    product = obs.get("product")
    asin = ""
    if isinstance(product, Mapping):
        asin = str(product.get("asin") or "").strip()
    if not asin:
        asin = str(obs.get("asin") or "").strip()
    if not asin:
        return None
    opts = _normalized_options(obs.get("selected_options"))
    price = _canonical_price(obs.get("selected_price"))
    return (asin, opts, price)


def canonical_observation_anchor(
    observation_text: str,
    checked_offers: Sequence[tuple[str, tuple[tuple[str, str], ...], str]] = (),
    *,
    guard_retries: int = 0,
) -> tuple[str, str]:
    """Build deterministic (state_hash, page_type) strictly from public visible observation + checked history."""
    obs = _parse_public_observation(observation_text)
    if obs is None:
        page_type = "raw"
        obs_payload: Any = {"raw_sha": hashlib.sha256(str(observation_text).encode("utf-8")).hexdigest()[:24]}
    else:
        page_type = str(obs.get("page_type") or "unknown").strip()
        if page_type == "product_detail":
            product = obs.get("product") if isinstance(obs.get("product"), Mapping) else {}
            asin = str(product.get("asin") or obs.get("asin") or "").strip()
            obs_payload = {
                "page_type": "product_detail",
                "asin": asin,
                "selected_options": _normalized_options(obs.get("selected_options")),
                "selected_price": _canonical_price(obs.get("selected_price")),
            }
        elif page_type == "search_results":
            asins: list[str] = []
            products = obs.get("products")
            if isinstance(products, list):
                for item in products:
                    if isinstance(item, Mapping) and item.get("asin"):
                        asins.append(str(item["asin"]).strip())
            if not asins and isinstance(obs.get("actions"), list):
                nav = {"back to search", "next >", "< prev", "description", "features", "reviews", "buy now"}
                asins = [str(a).strip() for a in obs["actions"] if str(a).strip().lower() not in nav]
            obs_payload = {
                "page_type": "search_results",
                "asins": sorted(asins),
                "page": obs.get("page"),
            }
        else:
            actions = sorted(str(a).strip() for a in obs.get("actions", [])) if isinstance(obs.get("actions"), list) else []
            obs_payload = {
                "page_type": page_type,
                "actions": actions,
            }

    canonical_checked = sorted(
        (str(a), [[str(k), str(v)] for k, v in opts], str(p))
        for a, opts, p in set(checked_offers)
    )
    envelope = {
        "obs": obs_payload,
        "checked": canonical_checked,
        "guard_retries": int(guard_retries),
    }
    encoded = json.dumps(envelope, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24], page_type


def compute_gigpo_advantages(
    advantages,
    token_level_rewards,
    response_mask,
    uids: Sequence[Any],
    shopping_infos: Sequence[Mapping[str, Any]],
    *,
    gamma: float = 0.95,
    step_weight: float = 1.0,
    norm_by_std: bool = False,
    exclude_step0: bool = False,
    min_distinct_rollouts: int = 2,
    clip_step_adv: float = 3.0,
    epsilon: float = 1e-6,
):
    """Add GiGPO step-level anchor-state advantages to existing episode-level GRPO advantages.

    Returns (updated_advantages, metrics_dict). Preserves input tensor dtype/device and guarantees
    zero advantage outside response_mask > 0.
    """
    import torch

    if not (0.0 < gamma <= 1.0):
        raise ValueError(f"gigpo gamma must be in (0, 1], got {gamma}")
    if not math.isfinite(step_weight) or step_weight < 0.0:
        raise ValueError(f"gigpo step_weight must be finite and non-negative, got {step_weight}")
    if min_distinct_rollouts < 2:
        raise ValueError(f"gigpo min_distinct_rollouts must be >= 2, got {min_distinct_rollouts}")
    if not math.isfinite(clip_step_adv) or clip_step_adv <= 0.0:
        raise ValueError(f"gigpo clip_step_adv must be positive and finite, got {clip_step_adv}")

    batch_size, seq_len = advantages.shape
    if len(uids) != batch_size or len(shopping_infos) != batch_size:
        raise ValueError(
            f"batch length mismatch: adv={batch_size}, uids={len(uids)}, shopping={len(shopping_infos)}"
        )

    mask_bool = response_mask > 0
    seq_rewards = token_level_rewards.sum(dim=-1).detach().float().cpu().tolist()
    ep_adv_cpu = advantages.detach().float().cpu()
    mask_cpu = mask_bool.detach().cpu()

    # Group rows by prompt uid, and collect turns by (uid, state_hash).
    uid_groups: dict[Any, list[int]] = defaultdict(list)
    for row_idx, uid in enumerate(uids):
        uid_groups[uid].append(row_idx)

    anchor_buckets: dict[tuple[Any, str], list[dict[str, Any]]] = defaultdict(list)
    total_turns = 0
    nonhome_total_turns = 0
    alignment_mismatches = 0
    rows_missing_anchors = 0

    for row_idx, info in enumerate(shopping_infos):
        anchors = info.get("turn_anchors") if isinstance(info, Mapping) else None
        if not isinstance(anchors, list) or not anchors:
            rows_missing_anchors += 1
            continue
        num_turns = len(anchors)
        ep_reward = float(seq_rewards[row_idx])
        if not math.isfinite(ep_reward):
            raise ValueError(f"non-finite episode reward at row {row_idx}: {ep_reward}")
        uid = uids[row_idx]
        for turn_pos, entry in enumerate(anchors):
            start = max(0, min(int(entry["start"]), seq_len))
            end = max(start, min(int(entry["end"]), seq_len))
            if end <= start:
                continue
            span_mask = mask_cpu[row_idx, start:end]
            active_in_span = int(span_mask.sum().item())
            if active_in_span == 0:
                alignment_mismatches += 1
                continue
            if active_in_span != (end - start):
                alignment_mismatches += 1
            turn_index = int(entry.get("turn_index", turn_pos))
            total_turns += 1
            if turn_index >= 1:
                nonhome_total_turns += 1
            if exclude_step0 and turn_index == 0:
                continue
            steps_remaining = max(0, (num_turns - 1) - turn_pos)
            discounted_return = (gamma ** steps_remaining) * ep_reward
            anchor_buckets[(uid, str(entry["state_hash"]))].append(
                {
                    "row_idx": row_idx,
                    "turn_index": turn_index,
                    "start": start,
                    "end": end,
                    "discounted_return": discounted_return,
                    "page_type": str(entry.get("page_type", "")),
                }
            )

    step_delta = torch.zeros((batch_size, seq_len), dtype=torch.float32)
    step0_anchor_groups = 0
    nonhome_anchor_groups = 0
    active_turns = 0
    nonhome_active_turns = 0
    sign_flips = 0
    uids_with_nonhome_signal: set[Any] = set()
    ep_adv_abs_samples: list[float] = []
    step_adv_abs_samples: list[float] = []

    for (uid, _state_hash), entries in anchor_buckets.items():
        distinct_rollouts = {e["row_idx"] for e in entries}
        if len(distinct_rollouts) < min_distinct_rollouts:
            continue
        returns = [e["discounted_return"] for e in entries]
        r_min, r_max = min(returns), max(returns)
        if (r_max - r_min) <= 1e-8:
            continue

        mean_r = sum(returns) / len(returns)
        if norm_by_std:
            var_r = sum((r - mean_r) ** 2 for r in returns) / len(returns)
            denom = math.sqrt(var_r) + epsilon
        else:
            denom = 1.0

        is_nonhome = any(e["turn_index"] >= 1 for e in entries)
        if is_nonhome:
            nonhome_anchor_groups += 1
            uids_with_nonhome_signal.add(uid)
        else:
            step0_anchor_groups += 1

        for entry in entries:
            raw_step_adv = (entry["discounted_return"] - mean_r) / denom
            clipped = max(-clip_step_adv, min(clip_step_adv, raw_step_adv))
            row_idx = entry["row_idx"]
            start, end = entry["start"], entry["end"]
            span_mask = mask_cpu[row_idx, start:end]
            step_delta[row_idx, start:end] += float(step_weight * clipped) * span_mask.float()

            active_turns += 1
            if entry["turn_index"] >= 1:
                nonhome_active_turns += 1

            ep_vals = ep_adv_cpu[row_idx, start:end][span_mask]
            if ep_vals.numel() > 0:
                ep_scalar = float(ep_vals.mean().item())
                comb_scalar = ep_scalar + float(step_weight * clipped)
                ep_adv_abs_samples.append(abs(ep_scalar))
                step_adv_abs_samples.append(abs(float(step_weight * clipped)))
                if abs(ep_scalar) > 1e-8 and (ep_scalar * comb_scalar) < 0.0:
                    sign_flips += 1

    step_delta_device = step_delta.to(device=advantages.device, dtype=advantages.dtype)
    updated = (advantages + step_delta_device) * mask_bool.to(dtype=advantages.dtype)
    if not bool(torch.isfinite(updated).all().item()):
        raise RuntimeError("GiGPO produced non-finite advantages")

    active_tokens = int(((step_delta.abs() > 0) & mask_cpu).sum().item())
    total_resp_tokens = int(mask_cpu.sum().item())
    ep_token_abs = float(advantages[mask_bool].abs().mean().item()) if total_resp_tokens > 0 else 0.0
    comb_token_abs = float(updated[mask_bool].abs().mean().item()) if total_resp_tokens > 0 else 0.0

    metrics = {
        "gigpo/enabled": 1.0,
        "gigpo/gamma": float(gamma),
        "gigpo/step_weight": float(step_weight),
        "gigpo/groups_total": float(len(uid_groups)),
        "gigpo/groups_with_nonhome_signal": float(len(uids_with_nonhome_signal)),
        "gigpo/step0_anchor_groups": float(step0_anchor_groups),
        "gigpo/nonhome_anchor_groups": float(nonhome_anchor_groups),
        "gigpo/active_turns": float(active_turns),
        "gigpo/nonhome_active_turns": float(nonhome_active_turns),
        "gigpo/total_turns": float(total_turns),
        "gigpo/nonhome_total_turns": float(nonhome_total_turns),
        "gigpo/active_tokens": float(active_tokens),
        "gigpo/total_response_tokens": float(total_resp_tokens),
        "gigpo/ep_adv_abs_mean": ep_token_abs,
        "gigpo/step_adv_abs_mean": (
            sum(step_adv_abs_samples) / len(step_adv_abs_samples) if step_adv_abs_samples else 0.0
        ),
        "gigpo/combined_adv_abs_mean": comb_token_abs,
        "gigpo/sign_flips": float(sign_flips),
        "gigpo/alignment_mismatches": float(alignment_mismatches),
        "gigpo/rows_missing_anchors": float(rows_missing_anchors),
    }
    return updated, metrics
