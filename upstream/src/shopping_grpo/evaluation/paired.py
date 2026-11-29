"""Paired task bootstrap: conditional uncertainty, not training-seed variance."""

from __future__ import annotations

import math
import random


def paired_binary_comparison(left, right, *, samples=2000, seed=20261009):
    left, right = list(left), list(right)
    if not left or len(left) != len(right):
        raise ValueError("paired outcomes require equal nonempty task vectors")
    if any(type(value) is not bool for value in left + right):
        raise ValueError("paired outcomes must be booleans")
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 100:
        raise ValueError("bootstrap samples must be an integer >= 100")
    n = len(left)
    differences = [int(b) - int(a) for a, b in zip(left, right)]
    improved, regressed = differences.count(1), differences.count(-1)
    rng = random.Random(seed)
    draws = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(samples))
    def quantile(q):
        position = q * (samples - 1)
        low = int(position)
        high = min(low + 1, samples - 1)
        return draws[low] + (draws[high] - draws[low]) * (position - low)
    discordant = improved + regressed
    exact_p = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(improved, regressed) + 1)) / (2 ** discordant)) if discordant else 1.0
    return {"improved": improved, "regressed": regressed, "tied": n - discordant,
            "both_success": sum(a and b for a, b in zip(left, right)),
            "both_non_success": sum(not a and not b for a, b in zip(left, right)),
            "success_rate_delta": sum(differences) / n,
            "paired_task_bootstrap": {"confidence_level": .95, "lower": quantile(.025), "upper": quantile(.975),
                                      "samples": samples, "seed": seed, "method": "paired percentile bootstrap",
                                      "unit": "task", "missing_or_failed_outcome": "non_success",
                                      "scope": "conditional on these runs; not training-seed variability",
                                      "degenerate": len(set(differences)) == 1},
            "mcnemar_exact_two_sided_p": exact_p,
            "inference_limit": "Exploratory pairwise statistics; multiple comparisons are not adjusted."}
