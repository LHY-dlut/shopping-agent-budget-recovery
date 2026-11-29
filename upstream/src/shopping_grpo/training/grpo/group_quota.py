"""Optional, whole-group sampling quotas; never changes rewards or advantages.

Proposal balancing and acceptance quotas are one sampling intervention. The
default (disabled) branch leaves the existing random sampler and FIFO selector
untouched. Optional waiting retains groups only while policy weights are unchanged.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import random


FAMILIES = {"native": "ordinary", "approved_recovery_v1": "recovery"}


def family(info):
    if not isinstance(info, dict) or info.get("task_family") not in FAMILIES:
        raise ValueError("quota requires a recognized private dataset task_family")
    if info.get("split") != "train":
        raise ValueError("quota cannot sample validation/evaluation rows")
    if isinstance(info.get("task_id"), bool) or not isinstance(info.get("task_id"), int):
        raise ValueError("quota requires an integer dataset task_id")
    return FAMILIES[info["task_family"]]


def quota_settings(config):
    settings = config.get("shopping_dynamic_sampling", {}).get("effective_quota", {})
    if not settings.get("enable", False):
        return None
    targets = {key: settings.get(key) for key in ("ordinary", "recovery")}
    if any(type(value) is not int or value <= 0 for value in targets.values()):
        raise ValueError("quota targets must be positive integer whole-group counts")
    size = sum(targets.values())
    data = config["data"]
    if size != data["train_batch_size"] or data.get("gen_batch_size", size) not in (None, size):
        raise ValueError("quota sum must equal both training and generation prompt batch sizes")
    if not config["shopping_dynamic_sampling"].get("enable", False):
        raise ValueError("quota requires the unchanged dynamic reward filter")
    if config["trainer"].get("resume_mode") != "disable":
        raise ValueError("quota full trainer resume is NOT_RUN; use a fresh run with resume_mode=disable")
    if config["trainer"].get("total_epochs") != 1:
        raise ValueError("bounded quota sampling supports a single fresh epoch only")
    cap = settings.get("max_total_generation_batches")
    if type(cap) is not int or cap <= 0:
        raise ValueError("quota needs a positive global generation cap")
    if type(data.get("seed")) is not int:
        raise ValueError("quota proposal schedule requires an explicit integer seed")
    retain = settings.get("retain_same_policy_pending", False)
    deficit = settings.get("deficit_only_generation", False)
    if type(retain) is not bool or type(deficit) is not bool or retain != deficit:
        raise ValueError("same-policy waiting and deficit generation must be enabled together")
    return {"targets": targets, "max_total_generation_batches": cap,
            "retain_pending": retain, "deficit_only": deficit}


def missing_proposal_indices(extra_infos, targets, accepted, policy_step, pending_policy_step):
    """Spend rollout only on missing families; never reuse a previous policy."""
    if pending_policy_step is not None and pending_policy_step != policy_step:
        raise ValueError("stale pending groups from a different optimizer version")
    if set(accepted) != set(targets) or any(not 0 <= accepted[k] <= targets[k] for k in targets):
        raise ValueError("invalid pending quota")
    indices = [i for i, info in enumerate(extra_infos) if accepted[family(info)] < targets[family(info)]]
    if not indices:
        raise ValueError("a full quota must update before another generation")
    return indices, {"policy_version": policy_step, "pending_policy_version": pending_policy_step,
                     "candidate_prompts": len(extra_infos), "generated_prompts": len(indices),
                     "missing": {k: targets[k]-accepted[k] for k in targets},
                     "dropped_filled_family_prompts": len(extra_infos)-len(indices)}


class BalancedFamilySampler:
    """Seeded proposals over the same filtered rows, cycling each family pool.

    A prompt is not duplicated within one proposal batch. A smaller pool cycles
    after a full shuffle, so repeated task exposures are intentional and logged
    by task_id, never disguised as extra unique training examples. Metadata is
    read directly: dataset.__getitem__ (and thus tokenization) is never called.
    """
    def __init__(self, extra_infos, targets, seed):
        self.infos = list(extra_infos)
        self.targets = dict(targets)
        self.seed = seed
        pools = {key: [] for key in self.targets}
        seen = set()
        for index, info in enumerate(self.infos):
            kind = family(info)
            if info["task_id"] in seen:
                raise ValueError("duplicate source task_id in proposal pool")
            seen.add(info["task_id"])
            pools[kind].append(index)
        if any(len(pools[key]) < count for key, count in self.targets.items()):
            raise ValueError("a family pool cannot fill a distinct whole proposal batch")
        size = sum(self.targets.values())
        self.length = len(self.infos) // size * size
        self.counts = {key: len(value) for key, value in pools.items()}
        rng = random.Random(seed)
        queues = {key: [] for key in pools}
        self.schedule = []
        for _ in range(self.length // size):
            proposal = []
            for key, count in self.targets.items():
                chosen = []
                while len(chosen) < count:
                    if not queues[key]:
                        queues[key] = rng.sample(pools[key], len(pools[key]))
                    index = queues[key].pop()
                    if index not in chosen:
                        chosen.append(index)
                proposal.extend(chosen)
            rng.shuffle(proposal)
            self.schedule.extend(proposal)
        self.position = 0
        self.fingerprint = hashlib.sha256(json.dumps(
            {"seed": seed, "targets": targets, "task_ids": [r["task_id"] for r in self.infos],
             "schedule": self.schedule}, sort_keys=True).encode()).hexdigest()

    def __iter__(self):
        while self.position < len(self.schedule):
            value = self.schedule[self.position]
            self.position += 1
            yield value

    def __len__(self):
        return self.length

    def state_dict(self):
        return {"schema": 1, "fingerprint": self.fingerprint, "position": self.position}

    def load_state_dict(self, state):
        if state.get("schema") != 1 or state.get("fingerprint") != self.fingerprint:
            raise ValueError("sampler state belongs to different data/configuration")
        position = state.get("position")
        if type(position) is not int or not 0 <= position <= self.length:
            raise ValueError("invalid sampler cursor")
        self.position = position


def make_balanced_sampler(dataset, config):
    settings = quota_settings(config)
    if settings is None:
        raise ValueError("balanced sampler is only available for enabled quotas")
    return BalancedFamilySampler(dataset.dataframe["extra_info"], settings["targets"], config["data"]["seed"])


def select_quota_groups(group_stats, extra_infos, targets, accepted, rollout_n):
    """Select only already-valid, reward-varying complete groups in input order."""
    if set(accepted) != set(targets) or any(
        type(accepted[key]) is not int or not 0 <= accepted[key] <= targets[key] for key in targets
    ):
        raise ValueError("invalid quota window counters")
    proposed, eligible, selected, overflow = (Counter() for _ in range(4))
    after = dict(accepted)
    selected_uids = []
    covered = []
    for group in group_stats["groups"]:
        indices = list(group["indices"])
        if len(indices) != rollout_n or any(type(i) is not int or not 0 <= i < len(extra_infos) for i in indices):
            raise ValueError("quota requires complete rollout.n groups")
        covered.extend(indices)
        infos = [extra_infos[i] for i in indices]
        kinds = {family(info) for info in infos}
        if len(kinds) != 1 or len({info["task_id"] for info in infos}) != 1:
            raise ValueError("one uid must identify one task/family across every rollout")
        kind = kinds.pop()
        proposed[kind] += 1
        if not group["kept"]:
            continue
        if group["sampling_invalid"] or not group["reward_varying"]:
            raise ValueError("quota cannot bypass the native reward/validity filter")
        eligible[kind] += 1
        if after[kind] < targets[kind]:
            selected_uids.append(group["uid"])
            after[kind] += 1
            selected[kind] += 1
        else:
            overflow[kind] += 1
    if sorted(covered) != list(range(len(extra_infos))):
        raise ValueError("group indices must partition every rollout exactly once")
    return selected_uids, after, {
        "targets": dict(targets), "accepted_before": dict(accepted), "accepted_after": after,
        "proposed": dict(proposed), "eligible": dict(eligible), "selected": dict(selected),
        "quota_overflow_discarded": dict(overflow),
        "scope": "current optimizer window only; no cross-update replay; no quota borrowing",
    }
