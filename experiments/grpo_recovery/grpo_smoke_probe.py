"""Optional AdamW measurement for the two-update smoke; does not change optimizer math."""
import functools
import hashlib
import json
import os
from pathlib import Path
import time


def _snapshot(torch, optimizer):
    rows = []
    with torch.no_grad():
        for group_i, group in enumerate(optimizer.param_groups):
            for param_i, param in enumerate(group["params"]):
                if not param.requires_grad or param.grad is None or not param.is_floating_point():
                    continue
                value = param.detach()
                grad = param.grad.detach()
                if hasattr(value, "to_local"):
                    value, grad = value.to_local(), grad.to_local()
                value, grad = value.reshape(-1), grad.reshape(-1)
                if not value.numel():
                    continue
                indices = torch.linspace(0, value.numel() - 1, min(32, value.numel()), device=value.device).long()
                rows.append({"group": group_i, "param": param_i, "numel": value.numel(),
                             "values": value[indices].float().cpu(), "gradient": grad[indices].float().cpu()})
    return rows


def wrap_adamw(torch, directory):
    if getattr(torch.optim.AdamW.step, "_shopping_smoke_probe", False):
        return
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    original = torch.optim.AdamW.step
    count = 0

    @functools.wraps(original)
    def measured(self, *args, **kwargs):
        nonlocal count
        before = _snapshot(torch, self)
        result = original(self, *args, **kwargs)
        after = _snapshot(torch, self)
        if [(r["group"], r["param"], r["numel"]) for r in before] != [(r["group"], r["param"], r["numel"]) for r in after]:
            raise RuntimeError("smoke optimizer sample identities changed during step")
        count += 1
        delta = sum(float((b["values"].double() - a["values"].double()).square().sum()) for a, b in zip(before, after)) ** .5
        def serial(rows):
            return [{"group": r["group"], "param": r["param"], "numel": r["numel"], "values": r["values"].tolist()} for r in rows]
        left, right = serial(before), serial(after)
        row = {"event": "optimizer_parameter_probe", "pid": os.getpid(), "local_step": count,
               "unix_time": time.time(), "optimizer": "AdamW", "learning_rates": [float(g["lr"]) for g in self.param_groups],
               "sampled_parameter_tensors": len(before), "sampled_values": sum(r["values"].numel() for r in before),
               "sample_delta_l2": delta, "sample_parameters_finite": all(bool(torch.isfinite(r["values"]).all()) for r in after),
               "sample_gradients_finite": all(bool(torch.isfinite(r["gradient"]).all()) for r in before),
               "before_sha256": hashlib.sha256(json.dumps(left, sort_keys=True).encode()).hexdigest(),
               "after_sha256": hashlib.sha256(json.dumps(right, sort_keys=True).encode()).hexdigest(),
               "scope": "32 deterministic positions per local trainable tensor with a gradient; not full-parameter L2"}
        if count == 1:
            (directory / f"initial-samples-{os.getpid()}.json").write_text(json.dumps(left) + "\n")
        (directory / f"latest-samples-{os.getpid()}.json").write_text(json.dumps(right) + "\n")
        with (directory / f"optimizer-{os.getpid()}.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        return result

    measured._shopping_smoke_probe = True
    torch.optim.AdamW.step = measured


def install():
    from shopping_grpo.training.grpo.compat import install_torch_padding_fallback
    install_torch_padding_fallback()
    import torch
    target = os.environ.get("SHOPPING_SMOKE_PROBE_DIR")
    if not target:
        raise RuntimeError("smoke measurement directory missing")
    wrap_adamw(torch, target)
