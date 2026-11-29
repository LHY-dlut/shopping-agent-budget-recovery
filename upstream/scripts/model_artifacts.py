"""Read-only local Hugging Face snapshot checks; never downloads or imports engines."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path


def local_model_info(model, revision, *, require_weights=False):
    root = Path(model).absolute()
    blockers = []
    info = {"path": str(root), "revision": revision or "UNRESOLVED", "files": {},
            "visual_weights_loaded": "UNOBSERVED", "execution_blockers": blockers}
    if not revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
        blockers.append("model revision UNRESOLVED: require a lowercase 40-hex commit")
    if not root.is_dir():
        blockers.append("local model directory missing; download in CPU preparation first")
        return info
    required = ["config.json", "tokenizer_config.json", "tokenizer.json"]
    if not (root / "chat_template.jinja").is_file():
        try:
            tokenizer_config = json.loads((root / "tokenizer_config.json").read_text(encoding="utf-8"))
            if not tokenizer_config.get("chat_template"):
                blockers.append("no local chat template")
        except (OSError, ValueError):
            blockers.append("tokenizer config unavailable")
    else:
        required.append("chat_template.jinja")
    try:
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        info.update(model_type=config.get("model_type"), architectures=config.get("architectures"),
                    declared_vision_config="vision_config" in config)
        if "vision_config" in config:
            required.append("preprocessor_config.json")
    except (OSError, ValueError) as exc:
        blockers.append(f"invalid/missing model config: {exc}")
    if require_weights:
        index = root / "model.safetensors.index.json"
        if index.is_file():
            try:
                shards = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
                if not shards:
                    raise ValueError("empty weight map")
                required += [index.name, *shards]
            except (KeyError, ValueError, TypeError) as exc:
                blockers.append(f"invalid weight index: {exc}")
        else:
            required.append("model.safetensors")
    snapshot_revision = root.name if root.parent.name == "snapshots" else None
    for name in sorted(set(required)):
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            blockers.append(f"unsafe artifact path: {name}")
            continue
        path = root / relative
        if not path.is_file() or path.stat().st_size == 0:
            blockers.append(f"missing or empty artifact: {name}")
            continue
        metadata = root / ".cache/huggingface/download" / (name + ".metadata")
        commit = snapshot_revision
        if metadata.is_file():
            lines = metadata.read_text(encoding="utf-8").splitlines()
            commit = lines[0] if lines else None
        if commit != revision:
            blockers.append(f"artifact revision not verified against requested commit: {name}")
        info["files"][name] = {"bytes": path.stat().st_size, "download_revision": commit,
                               "sha256": hashlib.sha256(path.read_bytes()).hexdigest()
                               if not name.endswith(".safetensors") else None}
    info["weight_integrity_scope"] = "presence/size/index/revision metadata; not full tensor load or checksum verification"
    return info
