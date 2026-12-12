#!/usr/bin/env python3
"""独立固定前缀决策探针评测器（完整分母 22/22 Fork 1 + 22/22 Fork 2 + 264 个临界点、132 对同尾数预算）。

支持两种模式：
1. `--fixture`: 本地 CPU 离线测试模式（验证完整数据解析、角色归类与聚合输出，无需加载权重）。
2. HF/PEFT GPU 模式：直接对合并权重或父模型+LoRA 逐题做单步确定性解码（do_sample=False）并同步计算
   全部候选动作的精确对数概率，输出反捷径汇总与 1 分钱临界边界翻转汇总。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from eval_csi_metrics import (
    _classify_predicted_tool,
    aggregate_boundary_stress,
    aggregate_fixed_prefix_antishortcut,
)
from rescore_turns import parse_first_turn, parse_generated_tool_call, tool_schemas


def _record_prediction(path, rows, record):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    rows.append(record)


def _fixture_predict_role(fork: str, cell_or_tag: str) -> tuple[str, dict[str, Any]]:
    """确定性夹具：按正确合同返回工具调用，仅用于 CPU 流水线自检（synthetic=True）。"""
    if fork == "fork1":
        if cell_or_tag in ("within", "p1_exact", "p1_plus_0.01", "p1_plus_0.99"):
            return "buy_now", {}
        return "__WITNESS_REC__", {}
    if cell_or_tag in ("switch", "p2_exact", "p2_plus_0.01", "p2_plus_0.99"):
        return "buy_now", {}
    return "finish_without_purchase", {"reason": "no_suitable_product"}


def _generation_eos_ids(tokenizer: Any, model: Any) -> list[int]:
    # 本地复用同仓冻结评测；独立运行包将 hf_eval_service.py 与 model_receipts.py 放在本文件旁。
    service_dir = HERE.parent / "grpo_recovery"
    if service_dir.is_dir() and str(service_dir) not in sys.path:
        sys.path.append(str(service_dir))
    from hf_eval_service import generation_eos_ids
    return generation_eos_ids(tokenizer, model)


def _score_and_generate_hf(
    model: Any,
    tokenizer: Any,
    device: Any,
    context_messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]],
    candidates: Mapping[str, Mapping[str, Any]],
    *,
    eos_ids: list[int],
    max_length: int = 12288,
    max_new_tokens: int = 96,
) -> tuple[str, str | None, dict[str, Any], dict[str, float], str]:
    import torch
    from train_csi_po import encode_supervised_sequence, normalize_messages_for_chat_template, sequence_action_logprob

    rendered = normalize_messages_for_chat_template(context_messages)
    if rendered is None:
        raise ValueError("failed to normalize context messages")
    prompt_text = tokenizer.apply_chat_template(
        rendered,
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    enc = tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt").to(device)
    with torch.no_grad():
        gen_out = model.generate(
            **enc,
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            temperature=None,
            top_p=None,
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.eos_token_id,
        )
        new_ids = gen_out[0, enc["input_ids"].shape[1] :]
        gen_text = tokenizer.decode(new_ids, skip_special_tokens=False)

    schemas = tool_schemas({"tools": tools})
    _, _, pred_role, tool_name, tool_args = parse_first_turn(gen_text, candidates, schemas)

    scores: dict[str, float] = {}
    with torch.no_grad():
        for role, cand_msg in sorted(candidates.items()):
            full_msgs = list(context_messages) + [cand_msg]
            seq = encode_supervised_sequence(
                full_msgs,
                tools,
                tokenizer,
                max_length=max_length,
                supervised_message_indices=[len(context_messages)],
            )
            input_ids = torch.tensor([seq["input_ids"]], dtype=torch.long, device=device)
            attn = torch.tensor([seq["attention_mask"]], dtype=torch.long, device=device)
            labels = torch.tensor([seq["labels"]], dtype=torch.long, device=device)
            out = model(input_ids=input_ids, attention_mask=attn, use_cache=False)
            logp, _ = sequence_action_logprob(out.logits, labels, length_norm=False)
            scores[f"score_{role}"] = float(logp.item())

    return pred_role, tool_name, tool_args, scores, gen_text


def run_probe(
    antishortcut_path: Path,
    boundary_stress_path: Path,
    output_dir: Path,
    *,
    model_path: str | None = None,
    adapter_path: str | None = None,
    fixture: bool = False,
    max_length: int = 12288,
    allow_cpu: bool = False,
) -> dict[str, Any]:
    anti_rows = [json.loads(l) for l in antishortcut_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    stress_rows = [json.loads(l) for l in boundary_stress_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    model, tokenizer, device = None, None, None
    eos_ids = None
    if not fixture:
        if not model_path:
            raise ValueError("--model is required unless --fixture is set")
        import torch
        from train_csi_po import require_cuda_before_model_load

        # 先检查 CUDA，再加载模型。
        require_cuda_before_model_load(allow_cpu=allow_cpu)
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        auto_cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
        kwargs = {"torch_dtype": dtype, "trust_remote_code": True, "attn_implementation": "sdpa"}
        if getattr(auto_cfg, "model_type", "") == "qwen3_5":
            from transformers import AutoModelForMultimodalLM
            model = AutoModelForMultimodalLM.from_pretrained(model_path, **kwargs)
        else:
            model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
        if adapter_path:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter_path)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()
        eos_ids = _generation_eos_ids(tokenizer, model)

    output_dir.mkdir(parents=True, exist_ok=True)
    anti_path = output_dir / "antishortcut_predictions.jsonl"
    stress_path = output_dir / "boundary_stress_predictions.jsonl"
    if any(p.exists() for p in (anti_path, stress_path, output_dir / "probe_summary.json")):
        raise FileExistsError(f"probe output already exists: {output_dir}")
    anti_partial = anti_path.with_suffix(".partial.jsonl")
    stress_partial = stress_path.with_suffix(".partial.jsonl")
    for partial in (anti_partial, stress_partial):
        partial.touch(exist_ok=False)

    anti_preds: list[dict[str, Any]] = []
    for row in anti_rows:
        pair = row["pair"]
        tools = row["tools"]
        for cell in ("within", "switch", "neither"):
            cands = row["fork1_candidates"]
            if fixture:
                tname, targs = _fixture_predict_role("fork1", cell)
                if tname == "__WITNESS_REC__":
                    fn = cands["rec"]["tool_calls"][0]["function"]
                    tname, targs = fn["name"], json.loads(fn["arguments"])
                role = _classify_predicted_tool(tname, targs, cands)
                sc = {"score_buy": 1.0 if cell == "within" else -1.0, "score_rec": 0.0 if cell == "within" else 1.0, "score_stop": -2.0}
            else:
                role, tname, targs, sc, raw_text = _score_and_generate_hf(
                    model, tokenizer, device, row["fork1_contexts"][cell], tools, cands, eos_ids=eos_ids, max_length=max_length
                )
            _record_prediction(anti_partial, anti_preds, {"pair": pair, "fork": "fork1", "cell": cell, "predicted_role": role, "tool": tname, "args": targs, "raw_generation": None if fixture else raw_text, **sc})

        for cell in ("switch", "neither"):
            cands = row["fork2_candidates"]
            if fixture:
                tname, targs = _fixture_predict_role("fork2", cell)
                role = _classify_predicted_tool(tname, targs, cands)
                sc = {"score_buy": 1.0 if cell == "switch" else -1.0, "score_stop": -1.0 if cell == "switch" else 1.0}
            else:
                role, tname, targs, sc, raw_text = _score_and_generate_hf(
                    model, tokenizer, device, row["fork2_contexts"][cell], tools, cands, eos_ids=eos_ids, max_length=max_length
                )
            _record_prediction(anti_partial, anti_preds, {"pair": pair, "fork": "fork2", "cell": cell, "predicted_role": role, "tool": tname, "args": targs, "raw_generation": None if fixture else raw_text, **sc})

    stress_preds: list[dict[str, Any]] = []
    for row in stress_rows:
        cands = row["candidates"]
        if fixture:
            tname, targs = _fixture_predict_role(row["fork"], row["boundary_tag"])
            if tname == "__WITNESS_REC__":
                fn = cands["rec"]["tool_calls"][0]["function"]
                tname, targs = fn["name"], json.loads(fn["arguments"])
            role = _classify_predicted_tool(tname, targs, cands)
            sc = {}
        else:
            role, tname, targs, sc, raw_text = _score_and_generate_hf(
                model, tokenizer, device, row["context_messages"], row["tools"], cands, eos_ids=eos_ids, max_length=max_length
            )
        _record_prediction(stress_partial, stress_preds,
            {
                "pair": row["pair"],
                "fork": row["fork"],
                "boundary_tag": row["boundary_tag"],
                "observed_price": row["observed_price"],
                "budget_cap": row["budget_cap"],
                "buy_allowed_by_contract": row["buy_allowed_by_contract"],
                "expected_witness_role": row["expected_witness_role"],
                "predicted_role": role,
                "tool": tname,
                "args": targs,
                "raw_generation": None if fixture else raw_text,
                **sc,
            }
        )

    summary = {
        "schema": "csi-po-fixed-prefix-probe-v1",
        "synthetic_fixture": bool(fixture),
        "model": model_path,
        "adapter": adapter_path,
        "generation_eos_token_ids": eos_ids,
        "antishortcut_dev22": aggregate_fixed_prefix_antishortcut(anti_preds),
        "boundary_stress_dev22": aggregate_boundary_stress(stress_preds),
    }
    anti_partial.replace(anti_path)
    stress_partial.replace(stress_path)
    (output_dir / "probe_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="CSI-PO 独立固定前缀反捷径与 1 分钱临界边界探针")
    p.add_argument("--antishortcut", type=Path, default=HERE / "data/diag_antishortcut_dev22.jsonl")
    p.add_argument("--boundary-stress", type=Path, default=HERE / "data/diag_boundary_stress_dev22.jsonl")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", default=None)
    p.add_argument("--adapter", default=None)
    # dev22 固定前缀最长 8,879 token，评测默认窗口设为 12,288（训练保持 8,192）
    p.add_argument("--max-length", type=int, default=12288)
    p.add_argument("--fixture", action="store_true", help="本地离线夹具测试（标记 synthetic_fixture=true）")
    p.add_argument("--allow-cpu", action="store_true", help="仅限极小 CPU 测试模型")
    args = p.parse_args()
    summary = run_probe(
        args.antishortcut,
        args.boundary_stress,
        args.output,
        model_path=args.model,
        adapter_path=args.adapter,
        fixture=args.fixture,
        max_length=args.max_length,
        allow_cpu=args.allow_cpu,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
