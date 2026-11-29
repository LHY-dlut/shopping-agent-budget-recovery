"""Hash-bound SFT/GRPO evaluation receipts; registering weights never loads a model."""
import argparse
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import re

SCHEMA = "shopping-evaluation-model-v1"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def validate_document(r):
    if r.get("schema") != SCHEMA or r.get("kind") not in {"sft", "grpo", "grpo_smoke"}:
        raise ValueError("unknown evaluation model receipt")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", str(r.get("alias", ""))):
        raise ValueError("invalid served model alias")
    for key in ("weight_sha256", "config_sha256", "tokenizer_sha256", "template_sha256"):
        if not re.fullmatch("[0-9a-f]{64}", str(r.get("base", {}).get(key, ""))):
            raise ValueError("missing base fingerprint: " + key)
    if not re.fullmatch("[0-9a-f]{40}", str(r["base"].get("revision", ""))):
        raise ValueError("base revision must be pinned")
    adapter = r.get("adapter")
    if r["kind"] == "sft":
        if adapter is not None:
            raise ValueError("frozen merged SFT receipt must not silently attach another adapter")
    else:
        if not isinstance(adapter, dict) or any(not re.fullmatch("[0-9a-f]{64}", str(adapter.get(k, ""))) for k in ("weight_sha256", "config_sha256")):
            raise ValueError("GRPO evaluation requires a real adapter fingerprint")
        training = r.get("training", {})
        count = training.get("required_updates", 2 if r["kind"] == "grpo_smoke" else 20)
        allowed = (2,) if r["kind"] == "grpo_smoke" else (20, 40)
        if type(count) is not int or count not in allowed or training.get("optimizer_updates") != count:
            raise ValueError("model receipt has wrong effective update count")
    expected_loading = "base_plus_adapter" if adapter else "merged_sft"
    if r.get("effective_model") != expected_loading:
        raise ValueError("effective model loading contract differs")
    return r


def verify_files(r, *, permit_synthetic=False):
    validate_document(r)
    if r.get("synthetic") and not permit_synthetic:
        raise ValueError("fixture model receipt cannot be used for real inference")
    base = Path(r["base"]["path"])
    for file, key in (("model.safetensors", "weight_sha256"), ("config.json", "config_sha256"),
                      ("tokenizer.json", "tokenizer_sha256"), ("chat_template.jinja", "template_sha256")):
        if not (base / file).is_file() or sha(base / file) != r["base"][key]:
            raise ValueError("base file differs: " + file)
    if r.get("adapter"):
        adapter = Path(r["adapter"]["path"])
        for file, key in (("adapter_model.safetensors", "weight_sha256"), ("adapter_config.json", "config_sha256")):
            if not (adapter / file).is_file() or sha(adapter / file) != r["adapter"][key]:
                raise ValueError("adapter file differs: " + file)
        config = read(adapter / "adapter_config.json")
        if not isinstance(config.get("target_modules"), list) or not config["target_modules"] or any("." not in k for k in config["target_modules"]):
            raise ValueError("GRPO adapter must use audited exact module paths")
        evidence = Path(r["training"]["diagnostics"])
        if sha(evidence) != r["training"]["diagnostics_sha256"]:
            raise ValueError("training evidence fingerprint differs")
        events = [json.loads(s) for s in evidence.read_text(encoding="utf-8").splitlines() if s.strip()]
        steps = [e for e in events if e.get("event") == "optimizer_step"]
        if len(steps) != r["training"]["optimizer_updates"]:
            raise ValueError("training evidence lacks expected updates")
        if r["training"].get("required_updates") == 40 and [e.get("global_step") for e in steps] != list(range(1, 41)):
            raise ValueError("40-step receipt requires consecutive optimizer steps")
    return r


def register(kind, alias, base, training_manifest, adapter=None, diagnostics=None, *, required_updates=None):
    if required_updates is not None and kind == 'sft':
        raise ValueError('SFT registration has no GRPO update target')
    if kind == "sft" and (adapter is not None or diagnostics is not None):
        raise ValueError("SFT baseline must not silently ignore adapter/training arguments")
    base = Path(base).resolve()
    source = read(training_manifest)["model_source"]
    r = {"schema": SCHEMA, "kind": kind, "alias": alias, "synthetic": False,
         "effective_model": "merged_sft" if kind == "sft" else "base_plus_adapter",
         "base": {"path": str(base), "revision": source["base_revision"],
                  **{key: sha(base / name) for name, key in (("model.safetensors", "weight_sha256"), ("config.json", "config_sha256"),
                                                           ("tokenizer.json", "tokenizer_sha256"), ("chat_template.jinja", "template_sha256"))}},
         "adapter": None, "training_manifest_sha256": sha(training_manifest), "loaded": "NOT_RUN"}
    if r["base"]["weight_sha256"] != source["weight_sha256"]:
        raise ValueError("evaluation must use the frozen all-assistant SFT base")
    if kind != "sft":
        if adapter is None or diagnostics is None:
            raise ValueError("GRPO requires --adapter and --diagnostics")
        adapter, diagnostics = Path(adapter).resolve(), Path(diagnostics).resolve()
        events = [json.loads(s) for s in diagnostics.read_text(encoding="utf-8").splitlines() if s.strip()]
        r["adapter"] = {"path": str(adapter), "weight_sha256": sha(adapter / "adapter_model.safetensors"),
                        "config_sha256": sha(adapter / "adapter_config.json")}
        r["training"] = {"diagnostics": str(diagnostics), "diagnostics_sha256": sha(diagnostics),
                         "optimizer_updates": sum(e.get("event") == "optimizer_step" for e in events)}
        if required_updates is not None:
            r["training"]["required_updates"] = required_updates
    return verify_files(r)


def validate_loaded_identity(receipt, identity):
    validate_document(receipt)
    expected = {"id": receipt["alias"], "receipt_sha256": fingerprint(receipt),
                "base_weight_sha256": receipt["base"]["weight_sha256"], "backend": "hf-peft",
                "adapter_weight_sha256": receipt["adapter"]["weight_sha256"] if receipt.get("adapter") else None}
    if any(identity.get(k) != v for k, v in expected.items()):
        raise ValueError("model service loaded identity differs from requested receipt")
    if identity.get("adapter_applied") is not bool(receipt.get("adapter")):
        raise ValueError("model endpoint applied an unexpected/missing adapter")
    if receipt.get("adapter") and (identity.get("adapter_applied") is not True or int(identity.get("verified_adapter_tensors", 0)) < 1):
        raise ValueError("GRPO endpoint has not verified an actually loaded adapter")
    if identity.get("max_model_len") != 12288:
        raise ValueError("model service context differs from frozen evaluation")
    service_source = Path(__file__).with_name('hf_eval_service.py')
    if not service_source.is_file():
        # 40步凭据适配器单独部署；服务实现仍取冻结评测目录。
        service_source = Path(find_spec('hf_eval_service').origin)
    if identity.get('service_source_sha256') != sha(service_source):
        raise ValueError('model service source differs from frozen evaluation package')
    return identity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", choices=("sft", "grpo", "grpo_smoke"), required=True)
    p.add_argument("--alias", required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--training-manifest", type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--diagnostics", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--required-updates", type=int, choices=(2, 20, 40))
    a = p.parse_args()
    r = register(a.kind, a.alias, a.base, a.training_manifest, a.adapter, a.diagnostics, required_updates=a.required_updates)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf-8") as stream:
        json.dump(r, stream, ensure_ascii=False, indent=2)
    print(json.dumps({"status": "FILES_REGISTERED_MODEL_NOT_LOADED", "output": str(a.output), "kind": a.kind}))


if __name__ == "__main__":
    main()
