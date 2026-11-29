#!/usr/bin/env python3
"""Single-GPU memory/time ladder for the Qwen3.5-2B LoRA training path.

This is a measurement, not a training run: there is no optimizer, weights never change,
and the freshly initialised LoRA B matrices stay zero (so LoRA A gradients are exactly
zero by construction on the first backward; only B receives gradient). Peak memory and
timing are still representative because the LoRA matmuls run in every forward/backward.

Inputs are PRE-TOKENIZED samples exported with the project's own SFT builder
(training/sft/dataset.py), one JSON object per line:
    {"task_id": 17189, "input_ids": [...], "labels": [...]}
labels has the same length as input_ids, with -100 on every non-supervised position.

Modes, run per sample in ascending length order (a mode that OOMs is skipped for longer
samples; results are appended to ladder.jsonl as they finish so a timeout keeps them):
    selected       backbone hidden -> lm_head only at supervised positions -> cross-entropy
                   (mathematically the same loss as hf_full)
    hf_full        model(input_ids, labels=labels).loss  (HF standard loss, full-vocab logits;
                   this is what the current SFT path computes)
    logprob_fused  GRPO-style per-token log-prob over all positions via verl FusedLinearForPPO
                   (chunked, never materialises full logits)
    logprob_full   GRPO-style: lm_head over all positions -> verl logprobs_from_logits,
                   plus entropy_from_logits under no_grad (metric only, mirrors
                   calculate_entropy=true with entropy_coeff=0)

Step 1, on CPU (no GPU needed, small RAM): tiny random model built from the real config.
    python memory_ladder.py --selftest-tiny --model-dir <MODEL_DIR> --lora-targets auto
Step 2, on the GPU:
    timeout 2100 python memory_ladder.py --model-dir <MODEL_DIR> --samples ladder_samples.jsonl \
        --lora-targets auto --lora-r 16 --lora-alpha 32 --output-dir <OUT>

Every loading/precision/checkpointing flag below is copied from train_lora_sft.py:
    AutoModelForMultimodalLM (multimodal config), torch_dtype=bf16, trust_remote_code=True,
    attn_implementation="sdpa", LoraConfig(r=16, alpha=32, dropout=0.05, bias="none",
    task_type=CAUSAL_LM, target_modules=DEFAULT_TARGET_MODULES), gradient checkpointing with
    transformers' default use_reentrant=False, and enable_input_require_grads() before LoRA.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import re
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

MODES_ALL = ("selected", "hf_full", "logprob_fused", "logprob_full")
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent


# --------------------------------------------------------------------------- args

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", required=True, help="Local pinned model directory (no Hub access).")
    p.add_argument("--samples", help="Pre-tokenized JSONL (task_id, input_ids, labels).")
    p.add_argument("--output-dir", help="Directory for ladder.jsonl / ladder_summary.json / ladder.md.")
    p.add_argument("--modes", default="selected,hf_full,logprob_fused,logprob_full",
                   help=f"Comma list from {MODES_ALL}. logprob_* need verl importable.")
    p.add_argument("--lora-targets", default="auto",
                   help="'auto' imports DEFAULT_TARGET_MODULES from train_lora_sft.py; "
                        "otherwise a comma list identical to the SFT config.")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16",
                   help="Weight dtype at load time; must match how train_lora_sft.py loads the model.")
    p.add_argument("--attn-impl", default="sdpa", help="SFT smoke uses sdpa; 'auto' omits the kwarg.")
    p.add_argument("--gc-reentrant", action="store_true",
                   help="Use reentrant gradient checkpointing. Default matches the SFT trainer "
                        "(transformers default is use_reentrant=False).")
    p.add_argument("--no-gradient-checkpointing", action="store_true")
    p.add_argument("--model-class", choices=("auto", "multimodal_lm", "causal_lm", "image_text_to_text"),
                   default="auto", help="auto: qwen3_5 config -> AutoModelForMultimodalLM else CausalLM.")
    p.add_argument("--max-length-cap", type=int, default=24576,
                   help="Samples longer than this are skipped (matches whole-sample rejection).")
    p.add_argument("--selftest-tiny", action="store_true",
                   help="CPU self-test on a tiny random model built from the real config; exits 0/1.")
    return p.parse_args(argv)


# --------------------------------------------------------------------------- helpers

def _import_torch():
    import torch  # noqa: F401
    return torch


def _load_kwargs_dtype(torch_dtype):
    # train_lora_sft.py passes torch_dtype=; keep that first, accept `dtype` as fallback.
    return [{"torch_dtype": torch_dtype}, {"dtype": torch_dtype}]


def _resolve_model_class(name, model_dir):
    import transformers
    if name == "auto":
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
        model_type = str(getattr(cfg, "model_type", ""))
        name = "multimodal_lm" if model_type.startswith("qwen3_5") else "causal_lm"
        print(f"[model-class auto] model_type={model_type!r} -> {name}", flush=True)
    if name == "multimodal_lm":
        cls = getattr(transformers, "AutoModelForMultimodalLM", None)
        if cls is None:  # older transformers name
            cls = getattr(transformers, "AutoModelForImageTextToText", None)
        if cls is None:
            raise SystemExit("transformers has no AutoModelForMultimodalLM/AutoModelForImageTextToText")
        return cls
    if name == "image_text_to_text":
        return transformers.AutoModelForImageTextToText
    return transformers.AutoModelForCausalLM


def _load_kwargs(args, torch_dtype):
    kwargs = {"trust_remote_code": True, "local_files_only": True}
    if args.attn_impl and args.attn_impl != "auto":
        kwargs["attn_implementation"] = args.attn_impl
    base = _load_kwargs_dtype(torch_dtype)
    return [{**kwargs, **item} for item in base]


def _from_pretrained(cls, model_dir, args, torch_dtype):
    last = None
    for kwargs in _load_kwargs(args, torch_dtype):
        try:
            return cls.from_pretrained(model_dir, **kwargs)
        except TypeError as exc:  # unknown kwarg name in this transformers version
            last = exc
    raise last


def _from_config(cls, cfg, args, torch_dtype):
    if args.attn_impl and args.attn_impl != "auto":
        for target in (cfg, getattr(cfg, "text_config", None)):
            if target is not None and hasattr(target, "_attn_implementation"):
                target._attn_implementation = args.attn_impl
    last = None
    for kwargs in _load_kwargs_dtype(torch_dtype):
        try:
            return cls.from_config(cfg, **kwargs)
        except TypeError as exc:
            last = exc
    raise last


def _set_no_cache(model):
    for cfg in (getattr(model, "config", None), getattr(getattr(model, "config", None), "text_config", None)):
        if cfg is not None and hasattr(cfg, "use_cache"):
            cfg.use_cache = False


def resolve_lora_targets(value):
    if value.strip().lower() != "auto":
        return [item.strip() for item in value.split(",") if item.strip()], "--lora-targets (explicit)"
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    try:
        from train_lora_sft import DEFAULT_TARGET_MODULES
    except Exception as exc:  # noqa: BLE001 - report exact import problem
        raise SystemExit(
            "cannot import DEFAULT_TARGET_MODULES from train_lora_sft.py; "
            f"set PYTHONPATH to include src/ and pass --lora-targets explicitly ({type(exc).__name__}: {exc})"
        ) from exc
    return list(DEFAULT_TARGET_MODULES), "train_lora_sft.DEFAULT_TARGET_MODULES"


def apply_lora(model, args, targets):
    from peft import LoraConfig, TaskType, get_peft_model
    lcfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                      target_modules=targets, bias="none", task_type=TaskType.CAUSAL_LM)
    return get_peft_model(model, lcfg)  # raises if no target matches


def prepare_model(model, args, targets):
    """Mirror train_lora_sft._prepare_model_for_training + Trainer gradient_checkpointing."""
    _set_no_cache(model)
    if not args.no_gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model = apply_lora(model, args, targets)
    if not args.no_gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": bool(args.gc_reentrant)}
        )
    return model


def lora_summary(model):
    torch = _import_torch()
    names = []
    for name, mod in model.named_modules():
        lora_a = getattr(mod, "lora_A", None)
        if isinstance(lora_a, torch.nn.ModuleDict) and len(lora_a) > 0:
            names.append(name)
    kinds = Counter()
    for n in names:
        m = re.search(r"layers\.(\d+)\.(linear_attn|self_attn|mlp)\.([A-Za-z0-9_]+)$", n)
        if m:
            kinds[f"{m.group(2)}.{m.group(3)}"] += 1
        elif "visual" in n:
            kinds["visual." + n.rsplit(".", 1)[-1]] += 1
        else:
            kinds["other." + n.rsplit(".", 1)[-1]] += 1
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "lora_module_count": len(names),
        "lora_modules_under_visual": sum("visual" in n for n in names),
        "lora_modules_by_kind": dict(sorted(kinds.items())),
        "lora_module_names_first10": names[:10],
        "trainable_params": trainable,
        # fp32 param + grad + two AdamW moments; not included in the measured peaks below
        "lora_optimizer_state_estimate_gib": trainable * 16 / 2**30,
    }


def text_layer_types(model):
    cfg = getattr(model, "config", None)
    tc = getattr(cfg, "text_config", cfg)
    types = list(getattr(tc, "layer_types", []) or [])
    return {"num_layers": len(types), "counts": dict(Counter(types))}


def env_facts(model, args, device):
    torch = _import_torch()
    import transformers
    facts = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": getattr(torch.version, "cuda", None),
        "transformers": transformers.__version__,
        "device": str(device),
        "dtype": args.dtype,
        "attn_impl_requested": args.attn_impl,
        "gradient_checkpointing": not args.no_gradient_checkpointing,
        "gc_reentrant": bool(args.gc_reentrant),
        "lora": {"targets_source": args.lora_targets, "r": args.lora_r, "alpha": args.lora_alpha,
                 "dropout": args.lora_dropout},
        "cv2_guard_active": any(type(f).__name__ == "_Cv2Finder" for f in sys.meta_path),
        "hf_offline": {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")},
    }
    try:
        import peft
        facts["peft"] = peft.__version__
    except Exception as exc:  # noqa: BLE001
        facts["peft"] = f"unavailable: {exc}"
    try:
        import verl
        facts["verl"] = getattr(verl, "__version__", "unknown")
    except Exception as exc:  # noqa: BLE001
        facts["verl"] = f"unavailable: {type(exc).__name__}"
    try:
        import transformers.models.qwen3_5.modeling_qwen3_5 as q35
        facts["gdn_fast_path_available"] = bool(getattr(q35, "is_fast_path_available", False))
        facts["fla_chunk_kernel_present"] = getattr(q35, "chunk_gated_delta_rule", None) is not None
        facts["causal_conv1d_present"] = getattr(q35, "causal_conv1d_fn", None) is not None
    except Exception as exc:  # noqa: BLE001
        facts["gdn_fast_path_available"] = f"unknown: {type(exc).__name__}"
    if device.type == "cuda":
        prop = torch.cuda.get_device_properties(device)
        facts["gpu_name"] = prop.name
        facts["gpu_total_gib"] = prop.total_memory / 2**30
    cfg = getattr(model, "config", None)
    facts["model_class"] = type(getattr(model, "get_base_model", lambda: model)()).__name__
    facts["attn_impl_effective"] = getattr(cfg, "_attn_implementation", None)
    tc = getattr(cfg, "text_config", None)
    if tc is not None:
        facts["attn_impl_effective_text"] = getattr(tc, "_attn_implementation", None)
        facts["vocab_size"] = getattr(tc, "vocab_size", None)
    elif cfg is not None:
        facts["vocab_size"] = getattr(cfg, "vocab_size", None)
    facts["text_layer_types"] = text_layer_types(getattr(model, "get_base_model", lambda: model)())
    return facts


# --------------------------------------------------------------------------- loss paths

def _base(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def _backbone_hidden(model, ids):
    base = _base(model)
    try:
        out = base.model(input_ids=ids, use_cache=False)
    except TypeError:
        out = base.model(input_ids=ids)
    hidden = getattr(out, "last_hidden_state", None)
    return hidden if hidden is not None else out[0]


def loss_hf_full(model, ids, labels):
    out = model(input_ids=ids, labels=labels, use_cache=False)
    return out.loss, int((labels[:, 1:] != -100).sum())


def loss_selected(model, ids, labels):
    import torch.nn.functional as F
    base = _base(model)
    hidden = _backbone_hidden(model, ids)[:, :-1]
    target = labels[:, 1:]
    sel = target != -100
    logits = base.lm_head(hidden[sel]).float()
    return F.cross_entropy(logits, target[sel]), int(sel.sum())


def loss_logprob_full(model, ids, labels):
    torch = _import_torch()
    from verl.utils.torch_functional import entropy_from_logits, logprobs_from_logits
    base = _base(model)
    hidden = _backbone_hidden(model, ids)[0, :-1]
    target = ids[0, 1:]
    logits = base.lm_head(hidden)
    logp = logprobs_from_logits(logits, target)
    with torch.no_grad():
        entropy_from_logits(logits)
    return -logp.float().mean(), int(logp.numel())


def loss_logprob_fused(model, ids, labels):
    from verl.utils.experimental.torch_functional import FusedLinearForPPO
    base = _base(model)
    hidden = _backbone_hidden(model, ids)[0, :-1]
    target = ids[0, 1:]
    weight = base.lm_head.weight
    logp, _entropy = FusedLinearForPPO().forward(hidden_states=hidden.to(weight.dtype), vocab_weights=weight,
                                                 input_ids=target, temperature=1.0)
    return -logp.float().mean(), int(logp.numel())


LOSS_FNS = {"selected": loss_selected, "hf_full": loss_hf_full,
            "logprob_fused": loss_logprob_fused, "logprob_full": loss_logprob_full}


# --------------------------------------------------------------------------- measurement

def grad_stats(model):
    torch = _import_torch()
    sq, finite = 0.0, True
    counts = {"lora_A": [0, 0], "lora_B": [0, 0]}
    for name, prm in model.named_parameters():
        if not prm.requires_grad or prm.grad is None:
            continue
        g = prm.grad.detach().float()
        if not bool(torch.isfinite(g).all()):
            finite = False
        sq += float(g.pow(2).sum())
        key = "lora_A" if "lora_A" in name else ("lora_B" if "lora_B" in name else None)
        if key:
            counts[key][1] += 1
            counts[key][0] += int(bool((g != 0).any()))
    return {"grad_global_norm": math.sqrt(sq), "grads_finite": finite,
            "lora_A_tensors_nonzero_grad": f"{counts['lora_A'][0]}/{counts['lora_A'][1]}",
            "lora_B_tensors_nonzero_grad": f"{counts['lora_B'][0]}/{counts['lora_B'][1]}"}


def measure(model, mode, ids, labels, device):
    torch = _import_torch()
    cuda = device.type == "cuda"
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        base_alloc = torch.cuda.memory_allocated(device)
    rec = {"mode": mode, "status": "ok"}
    loss = None
    t0 = time.perf_counter()
    try:
        loss, n_tok = LOSS_FNS[mode](model, ids, labels)
        if cuda:
            torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        loss.backward()
        if cuda:
            torch.cuda.synchronize(device)
        t2 = time.perf_counter()
        rec.update(fwd_s=round(t1 - t0, 3), bwd_s=round(t2 - t1, 3), loss=float(loss.detach()),
                   tokens_in_loss=n_tok)
        rec.update(grad_stats(model))
    except torch.cuda.OutOfMemoryError as exc:
        rec.update(status="oom", error=str(exc).splitlines()[0][:300])
    except Exception as exc:  # keep going; record the failure
        rec.update(status="error", error=f"{type(exc).__name__}: {exc}"[:500],
                   traceback=traceback.format_exc()[-3000:])
    finally:
        if cuda:
            rec["base_alloc_gib"] = round(base_alloc / 2**30, 3)
            rec["peak_alloc_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
            rec["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved(device) / 2**30, 3)
        model.zero_grad(set_to_none=True)
        del loss
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
    return rec


def load_samples(path, cap):
    rows, skipped = [], []
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            ids, labels = obj["input_ids"], obj["labels"]
            if len(ids) != len(labels):
                raise ValueError(f"line {line_no}: input_ids/labels length mismatch")
            n_sup = sum(1 for x in labels[1:] if x != -100)
            if n_sup == 0:
                raise ValueError(f"line {line_no}: no supervised tokens")
            row = {"task_id": obj.get("task_id"), "input_ids": ids, "labels": labels,
                   "tokens": len(ids), "supervised_tokens": n_sup}
            (skipped if len(ids) > cap else rows).append(row)
    rows.sort(key=lambda r: r["tokens"])
    return rows, [{"task_id": r["task_id"], "tokens": r["tokens"]} for r in skipped]


def write_markdown(path, facts, lora, records):
    lines = ["# Memory ladder", "",
             f"GPU: {facts.get('gpu_name')}  ·  torch {facts.get('torch')}  ·  transformers {facts.get('transformers')}"
             f"  ·  dtype {facts.get('dtype')}  ·  attn {facts.get('attn_impl_effective_text') or facts.get('attn_impl_effective')}",
             f"GDN fast path available: {facts.get('gdn_fast_path_available')}  ·  cv2 guard active: {facts.get('cv2_guard_active')}",
             f"LoRA modules: {lora['lora_module_count']} (under visual: {lora['lora_modules_under_visual']})  ·  "
             f"by kind: {lora['lora_modules_by_kind']}",
             "", "Not measured here: optimizer state (estimate "
             f"{lora['lora_optimizer_state_estimate_gib']:.3f} GiB), vLLM, FSDP/Ray overheads.", "",
             "| task_id | tokens | supervised | mode | status | peak alloc GiB | peak reserved GiB | fwd s | bwd s | loss |",
             "|---|---:|---:|---|---|---:|---:|---:|---:|---:|"]
    for r in records:
        lines.append(f"| {r.get('task_id')} | {r.get('tokens')} | {r.get('supervised_tokens')} | {r['mode']} | "
                     f"{r['status']} | {r.get('peak_alloc_gib', '')} | {r.get('peak_reserved_gib', '')} | "
                     f"{r.get('fwd_s', '')} | {r.get('bwd_s', '')} | "
                     f"{'' if r.get('loss') is None else round(r['loss'], 5)} |")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- main ladder

def run_ladder(args):
    torch = _import_torch()
    if not torch.cuda.is_available():
        print("CUDA not available; use --selftest-tiny on CPU.", file=sys.stderr)
        return 2
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    bad = [m for m in modes if m not in MODES_ALL]
    if bad:
        raise SystemExit(f"unknown modes: {bad}")
    out = Path(args.output_dir or "ladder_out")
    out.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier run
    samples, skipped = load_samples(args.samples, args.max_length_cap)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    targets, target_source = resolve_lora_targets(args.lora_targets)
    print(f"[lora] targets_source={target_source} count={len(targets)}", flush=True)

    t_load = time.perf_counter()
    model = _from_pretrained(_resolve_model_class(args.model_class, args.model_dir), args.model_dir,
                             args, dtype)
    model = prepare_model(model, args, targets)
    model.to(device)
    model.train()
    load_s = time.perf_counter() - t_load

    facts = env_facts(model, args, device)
    facts["model_load_s"] = round(load_s, 1)
    facts["lora_targets"] = targets
    lora = lora_summary(model)
    (out / "env_facts.json").write_text(json.dumps({"facts": facts, "lora": lora, "skipped_over_cap": skipped},
                                                   indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"facts": facts, "lora": lora}, ensure_ascii=False, indent=2), flush=True)

    records, oom_modes = [], set()
    with open(out / "ladder.jsonl", "a", encoding="utf-8") as jl:
        for s in samples:
            ids = torch.tensor([s["input_ids"]], dtype=torch.long, device=device)
            labels = torch.tensor([s["labels"]], dtype=torch.long, device=device)
            for mode in modes:
                head = {"task_id": s["task_id"], "tokens": s["tokens"], "supervised_tokens": s["supervised_tokens"],
                        "full_logits_bf16_gib": round(s["tokens"] * (facts.get("vocab_size") or 0) * 2 / 2**30, 3)}
                if mode in oom_modes:
                    rec = {"mode": mode, "status": "skipped_after_oom"}
                else:
                    rec = measure(model, mode, ids, labels, device)
                    if rec["status"] == "oom":
                        oom_modes.add(mode)
                rec = {**head, **rec}
                records.append(rec)
                jl.write(json.dumps(rec, ensure_ascii=False) + "\n")
                jl.flush()
                print(json.dumps({k: rec.get(k) for k in ("task_id", "tokens", "mode", "status", "peak_alloc_gib",
                                                          "peak_reserved_gib", "fwd_s", "bwd_s")}), flush=True)
            del ids, labels
    summary = {"facts": facts, "lora": lora, "records": records, "skipped_over_cap": skipped}
    (out / "ladder_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(out / "ladder.md", facts, lora, records)
    errors = [r for r in records if r["status"] == "error"]
    return 1 if errors else 0


# --------------------------------------------------------------------------- CPU self-test

def _shrink_config(cfg):
    """Tiny copy of the real config: same architecture/layer kinds/rope, far fewer and narrower layers.

    Built from a dict in one go so that cross-field validation (e.g. len(layer_types) ==
    num_hidden_layers) never sees a half-edited config.
    """
    d = cfg.to_dict()
    tc = d["text_config"]
    types = list(tc.get("layer_types") or [])[:4] or ["linear_attention"] * 3 + ["full_attention"]
    if "full_attention" not in types:
        types[-1] = "full_attention"
    if "linear_attention" not in types:
        types[0] = "linear_attention"
    head_dim = int(tc.get("head_dim") or 0)
    num_heads = 2
    hidden = num_heads * head_dim if head_dim else 128
    tc.update({
        "num_hidden_layers": len(types),
        "layer_types": types,
        "hidden_size": hidden,
        "intermediate_size": max(2 * hidden, 128),
        "num_attention_heads": num_heads,
        "num_key_value_heads": 1,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": num_heads,
        "vocab_size": 2048,
    })
    vc = d.get("vision_config")
    if isinstance(vc, dict):
        vc["depth"] = 1
        vc["out_hidden_size"] = hidden
        for key in ("fullatt_block_indexes", "deepstack_visual_indexes"):
            if key in vc:
                vc[key] = []
    return type(cfg).from_dict(d)


def _flat_grads(model, key="lora_B"):
    torch = _import_torch()
    parts = [p.grad.detach().float().reshape(-1) for n, p in model.named_parameters()
             if p.requires_grad and key in n and p.grad is not None]
    return torch.cat(parts) if parts else None


def selftest(args):
    torch = _import_torch()
    from transformers import AutoConfig
    # A 0.5-CPU no-card container must not start 100+ torch threads.
    try:
        torch.set_num_threads(1)
    except Exception:  # noqa: BLE001
        pass
    try:
        torch.set_num_interop_threads(1)
    except Exception:  # noqa: BLE001
        pass
    torch.manual_seed(0)
    report = {"status": "FAILED", "checks": {}, "errors": []}
    print("[selftest-tiny] building tiny model from real config", flush=True)
    # Equivalence checks compare two separate forward passes, so dropout must be off and
    # checkpointing disabled for the self-test; the GPU ladder keeps the SFT flags.
    test_args = argparse.Namespace(**vars(args))
    test_args.lora_dropout = 0.0
    test_args.no_gradient_checkpointing = True
    try:
        cfg = _shrink_config(AutoConfig.from_pretrained(args.model_dir, trust_remote_code=True,
                                                        local_files_only=True))
        targets, target_source = resolve_lora_targets(args.lora_targets)
        report["lora_targets_source"] = target_source
        report["lora_targets"] = targets
        model = _from_config(_resolve_model_class(args.model_class, args.model_dir), cfg, args, torch.float32)
        model = prepare_model(model, test_args, targets)
    except Exception as exc:  # noqa: BLE001 - selftest must report, not crash
        report["errors"].append(f"model build: {type(exc).__name__}: {exc}")
        print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
        return 1
    model.eval()  # deterministic forward passes for the equivalence checks
    print("[selftest-tiny] model ready (eval mode, dropout off); running equivalence checks", flush=True)
    with torch.no_grad():  # make LoRA non-trivial so A also gets gradient and equivalence is meaningful
        for n, prm in model.named_parameters():
            if "lora_B" in n:
                prm.normal_(0.0, 0.02)
    report["lora"] = lora_summary(model)
    report["text_layer_types"] = text_layer_types(_base(model))
    vocab = cfg.text_config.vocab_size
    T = 96  # > 1 chunk of the GatedDeltaNet torch fallback (chunk 64), keeps CPU self-test short
    ids = torch.randint(0, vocab, (1, T))
    labels = torch.full_like(ids, -100)
    labels[0, 30:50] = ids[0, 30:50]
    labels[0, 70:90] = ids[0, 70:90]

    def run(mode):
        model.zero_grad(set_to_none=True)
        loss, _ = LOSS_FNS[mode](model, ids, labels)
        loss.backward()
        return float(loss.detach()), _flat_grads(model, "lora_B"), _flat_grads(model, "lora_A")

    ok = True
    try:
        l_full, gb_full, ga_full = run("hf_full")
        l_sel, gb_sel, ga_sel = run("selected")
        if gb_full is None or gb_sel is None or ga_full is None or ga_sel is None:
            raise RuntimeError("LoRA gradients missing; target modules may not match this model")
        rel_loss = abs(l_full - l_sel) / max(1.0, abs(l_full))
        rel_gb = float((gb_full - gb_sel).norm() / gb_full.norm().clamp_min(1e-12))
        rel_ga = float((ga_full - ga_sel).norm() / ga_full.norm().clamp_min(1e-12))
        c = {"loss_hf_full": l_full, "loss_selected": l_sel, "rel_loss_diff": rel_loss,
             "rel_grad_diff_lora_B": rel_gb, "rel_grad_diff_lora_A": rel_ga,
             "pass": rel_loss < 1e-5 and rel_gb < 1e-4 and rel_ga < 1e-4}
        report["checks"]["selected_equals_hf_full"] = c
        ok &= c["pass"]
    except Exception as exc:  # noqa: BLE001
        report["checks"]["selected_equals_hf_full"] = {"error": f"{type(exc).__name__}: {exc}"}
        ok = False

    try:
        import verl  # noqa: F401
        have_verl = True
    except Exception:
        have_verl = False
    if have_verl:
        try:
            from verl.utils.experimental.torch_functional import FusedLinearForPPO
            from verl.utils.torch_functional import logprobs_from_logits
            model.zero_grad(set_to_none=True)
            base = _base(model)
            hidden = _backbone_hidden(model, ids)[0, :-1]
            target = ids[0, 1:]
            lp_full = logprobs_from_logits(base.lm_head(hidden), target)
            lp_fused, _ = FusedLinearForPPO().forward(hidden_states=hidden, vocab_weights=base.lm_head.weight,
                                                      input_ids=target, temperature=1.0)
            max_diff = float((lp_full.float() - lp_fused.float()).abs().max().detach())
            l_f, gb_f, _ = run("logprob_full")
            l_u, gb_u, _ = run("logprob_fused")
            rel_g = float((gb_f - gb_u).norm() / gb_f.norm().clamp_min(1e-12))
            c2 = {"max_abs_logprob_diff": max_diff, "loss_full": l_f, "loss_fused": l_u,
                  "rel_grad_diff_lora_B": rel_g, "pass": max_diff < 1e-4 and rel_g < 1e-3}
            report["checks"]["fused_logprob_equals_full"] = c2
            ok &= c2["pass"]
        except Exception as exc:  # noqa: BLE001 - record verl API mismatch instead of crashing
            report["checks"]["fused_logprob_equals_full"] = {"error": f"{type(exc).__name__}: {exc}"}
            ok = False
    else:
        report["checks"]["fused_logprob_equals_full"] = "SKIPPED (verl not importable)"

    report["cv2_guard_active"] = any(type(f).__name__ == "_Cv2Finder" for f in sys.meta_path)
    report["determinism"] = {"eval_mode": True, "lora_dropout": 0.0, "gradient_checkpointing": False}
    report["status"] = "PASSED_CPU" if ok else "FAILED"
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    return 0 if ok else 1


def main(argv=None):
    args = parse_args(argv)
    if args.selftest_tiny:
        return selftest(args)
    if not args.samples or not args.output_dir:
        raise SystemExit("--samples and --output-dir are required for the GPU ladder")
    return run_ladder(args)


if __name__ == "__main__":
    sys.exit(main())
