#!/usr/bin/env python3
"""Measure the exact prompt token counts diagnose_model.py will send. CPU only, no weights.

This is the P4 pre-check: diagnose_model.py's own inspect_processor() runs the same template
and aborts before starting vLLM if prompt+max_new_tokens exceeds --max-model-len, but running
it here first avoids paying for a GPU boot that cannot pass. Note the diagnostic entrypoint
itself only accepts max-model-len 128..2048, so for C the effective limit is 2048.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "scripts", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--max-model-len", type=int, default=2048,
                        help="diagnose_model.py accepts 128..2048 only")
    parser.add_argument("--max-new-tokens", type=int, default=128,
                        help="diagnose_model.py accepts 1..128 only")
    args = parser.parse_args(argv)
    if not 128 <= args.max_model_len <= 2048:
        print("WARNING: diagnose_model.py rejects max-model-len outside 128..2048", file=sys.stderr)
    if not 1 <= args.max_new_tokens <= 128:
        print("WARNING: diagnose_model.py rejects max-new-tokens outside 1..128", file=sys.stderr)

    from scripts import diagnose_model as diag
    from transformers import AutoConfig, AutoProcessor, AutoTokenizer

    from shopping_grpo.training.sft.preprocessing import load_preprocessing_components

    tokenizer, processor, multimodal = load_preprocessing_components(
        str(args.model_dir), AutoConfig, AutoTokenizer, AutoProcessor,
        revision=args.revision, local_files_only=True,
    )
    probe_args = argparse.Namespace(max_new_tokens=args.max_new_tokens)
    probes = {}
    for name, request in diag.requests_for_probe(probe_args):
        text = processor.apply_chat_template(
            request["messages"], tools=request.get("tools"), tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        prompt_tokens = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        probes[name] = {
            "prompt_tokens": prompt_tokens,
            "prompt_plus_max_new_tokens": prompt_tokens + args.max_new_tokens,
            "fits_max_model_len": prompt_tokens + args.max_new_tokens <= args.max_model_len,
        }
    report = {
        "model_dir": str(args.model_dir),
        "revision": args.revision,
        "multimodal": multimodal,
        "tokenizer_class": type(tokenizer).__name__,
        "processor_class": type(processor).__name__,
        "max_model_len": args.max_model_len,
        "max_new_tokens": args.max_new_tokens,
        "probes": probes,
        "all_fit": all(item["fits_max_model_len"] for item in probes.values()),
        "note": "identical to diagnose_model.inspect_processor; no weights loaded",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["all_fit"] else 1


if __name__ == "__main__":
    sys.exit(main())
