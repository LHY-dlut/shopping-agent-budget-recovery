"""Local-only bindings to the existing shopping facts and public tool contract."""
from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import socket
import sys

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE.parents[1] / "upstream"
SCHEMA = "ask-or-act-cpu-v1"
EVIDENCE = "SYNTHETIC_CPU_PROTOCOL"


def bind(upstream=UPSTREAM):
    root = Path(upstream).resolve()
    for directory in (root / "src", root / "environments/ShopSimulator/shop_env"):
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    return root


bind()
from shopping_grpo.environment.observation import render_structured_observation
from shopping_grpo.environment.tools import tool_call_to_action
from web_agent_site.engine.observation import build_observation_state
from web_agent_site.engine.variant_price import option_axes, resolve_variant_price
from web_agent_site.engine.reward_features import canonicalize_option_axis, normalize_option_text
from web_agent_site.engine.comparators import PASS
from web_agent_site.engine.search import build_index, MultiFieldBM25Searcher, normalize_query


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest_json(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows):
    Path(path).write_text("".join(canonical_json(row) + "\n" for row in rows), encoding="utf-8")


def offer_key(offer):
    return canonical_json([offer["asin"], offer["options"]])


def preferences_match(offer, preferences):
    values = {canonicalize_option_axis(k): normalize_option_text(v) for k, v in offer["options"].items()}
    return all(accepted is None or values.get(axis) in {normalize_option_text(v) for v in accepted}
               for axis, accepted in preferences.items())


def satisfies(offer, constraints):
    return (offer["category"] == constraints["category"]
            and offer["price"] <= constraints["budget"]
            and preferences_match(offer, constraints["preferences"]))


@contextlib.contextmanager
def offline_only():
    """Make unintended socket/DNS use fail, rather than silently downloading."""
    old_connect, old_connect_ex, old_dns = socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo

    def denied(*args, **kwargs):
        raise RuntimeError("Network disabled for Ask-or-Act CPU prototype")

    socket.socket.connect = denied
    socket.socket.connect_ex = denied
    socket.getaddrinfo = denied
    try:
        yield
    finally:
        socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo = old_connect, old_connect_ex, old_dns
