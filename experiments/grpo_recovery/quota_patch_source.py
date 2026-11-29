"""Build the generic optional-quota patch against the pinned SDK, offline only."""
import ast
import difflib
import hashlib
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] / 'upstream'
ORIGINAL = 'de58d295cf86656a28196b0718168d4a11666f3e30957b7e166914496c2a6d66'
PARENT = '684b491e20ba9d41e91d5010186d4d08b01a01fc67f8a77d17c086b0381e00a3'


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def apply_unified(text, patch):
    """Strict zero-fuzz application for local fixture/source verification."""
    source = text.splitlines(keepends=True)
    output, position = [], 0
    lines = patch.splitlines(keepends=True)
    at = 0
    while at < len(lines):
        match = re.match(r'@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@', lines[at])
        if not match:
            at += 1
            continue
        start, count = int(match[1]), int(match[2] or 1)
        index = start if count == 0 else start - 1
        if index < position:
            raise ValueError('overlapping patch hunks')
        output.extend(source[position:index])
        position, at = index, at + 1
        consumed = 0
        while at < len(lines) and not lines[at].startswith('@@'):
            row = lines[at]
            if row.startswith((' ', '-')):
                if position >= len(source) or source[position] != row[1:]:
                    raise ValueError('pinned source patch context differs')
                position += 1
                consumed += 1
            if row.startswith((' ', '+')):
                output.append(row[1:])
            at += 1
        if consumed != count:
            raise ValueError('patch old-line count differs')
    output.extend(source[position:])
    result = ''.join(output)
    ast.parse(result)
    return result


def transform(source):
    if digest(source) != PARENT:
        raise ValueError('quota overlay requires the exact previously executed V3 SDK source')
    def once(old, new, count=1):
        nonlocal source
        if source.count(old) != count:
            raise ValueError('SDK anchor differs: ' + old[:85])
        source = source.replace(old, new)

    once('SHOPPING_GRPO_DYNAMIC_SAMPLING_PATCH_V3', 'SHOPPING_GRPO_DYNAMIC_SAMPLING_PATCH_V4')
    once('        if train_sampler is None:\n            train_sampler = create_rl_sampler(self.config.data, self.train_dataset)',
         '        from shopping_grpo.training.grpo.group_quota import quota_settings, make_balanced_sampler\n'
         '        if quota_settings(self.config) is not None:\n'
         '            if train_sampler is not None and (\n'
         '                type(train_sampler).__module__ != "torchdata.stateful_dataloader.sampler"\n'
         '                or type(train_sampler).__name__ != "RandomSampler"\n'
         '                or getattr(train_sampler, "data_source", None) is not self.train_dataset\n'
         '            ):\n'
         '                raise ValueError("quota can replace only the pinned default random sampler")\n'
         '            train_sampler = make_balanced_sampler(self.train_dataset, self.config)\n'
         '        elif train_sampler is None:\n'
         '            train_sampler = create_rl_sampler(self.config.data, self.train_dataset)')
    once('        diagnostics_path = os.environ.get("SHOPPING_GRPO_DIAGNOSTICS_PATH")',
         '        from shopping_grpo.training.grpo.group_quota import quota_settings, select_quota_groups\n'
         '        effective_quota = quota_settings(self.config)\n'
         '        quota_accepted = {"ordinary": 0, "recovery": 0}\n'
         '        quota_total_generation_batches = 0\n\n'
         '        diagnostics_path = os.environ.get("SHOPPING_GRPO_DIAGNOSTICS_PATH")')
    once('            for batch_dict in self.train_dataloader:\n',
         '            for batch_dict in self.train_dataloader:\n'
         '                if effective_quota and quota_total_generation_batches >= effective_quota["max_total_generation_batches"]:\n'
         '                    append_training_diagnostic(diagnostics_path, "quota_generation_cap", self.global_steps,\n'
         '                                               generation_batches=quota_total_generation_batches)\n'
         '                    raise RuntimeError("effective quota global generation cap reached; no extra update")\n')
    once('                        dynamic_num_gen_batches += 1\n',
         '                        dynamic_num_gen_batches += 1\n'
         '                        quota_total_generation_batches += 1\n')
    once('                        accepted_uids = list(group_stats["kept_uids"][:remaining_prompts])',
         '                        quota_diagnostic = None\n'
         '                        if effective_quota:\n'
         '                            accepted_uids, quota_accepted, quota_diagnostic = select_quota_groups(\n'
         '                                group_stats, batch.non_tensor_batch["extra_info"].tolist(),\n'
         '                                effective_quota["targets"], quota_accepted, dynamic_rollout_n)\n'
         '                        else:\n'
         '                            accepted_uids = list(group_stats["kept_uids"][:remaining_prompts])')
    once('                            "generation_batch": dynamic_num_gen_batches,\n',
         '                            "generation_batch": dynamic_num_gen_batches,\n'
         '                            "effective_quota": quota_diagnostic,\n')
    once('                                    metrics=skipped_metrics,\n',
         '                                    metrics=skipped_metrics,\n'
         '                                    effective_quota={"discarded_pending": dict(quota_accepted)} if effective_quota else None,\n')
    once('                                dynamic_accepted_batches = []\n',
         '                                quota_accepted = {"ordinary": 0, "recovery": 0}\n'
         '                                dynamic_accepted_batches = []\n')
    once('                        batch = DataProto.concat(dynamic_accepted_batches)',
         '                        if effective_quota:\n'
         '                            if quota_accepted != effective_quota["targets"]:\n'
         '                                raise RuntimeError("effective group quota not met before update")\n'
         '                            metrics.update({"quota/trained_" + key: value for key, value in quota_accepted.items()})\n'
         '                        batch = DataProto.concat(dynamic_accepted_batches)')
    once('                        dynamic_consecutive_skips = 0\n                        dynamic_accepted_batches = []',
         '                        dynamic_consecutive_skips = 0\n'
         '                        quota_accepted = {"ordinary": 0, "recovery": 0}\n'
         '                        dynamic_accepted_batches = []')
    ast.parse(source)
    return source


def build_sources():
    original = (HERE / '.deps/verl/trainer/ppo/ray_trainer.py').read_text(encoding='utf-8')
    if digest(original) != ORIGINAL:
        raise ValueError('local pinned SDK original changed')
    old_patch = HERE / 'ready-metadata-v6/patches/patches/verl-0.8.0-shopping-dynamic-sampling.patch'
    parent = apply_unified(original, old_patch.read_text(encoding='utf-8'))
    if digest(parent) != PARENT:
        raise ValueError('V3 source fingerprint differs')
    return original, parent, transform(parent)


if __name__ == '__main__':
    original, parent, current = build_sources()
    patch = ''.join(difflib.unified_diff(original.splitlines(keepends=True), current.splitlines(keepends=True),
                    fromfile='a/verl/trainer/ppo/ray_trainer.py', tofile='b/verl/trainer/ppo/ray_trainer.py', n=0))
    destination = REPO / 'patches/verl-0.8.0-shopping-dynamic-sampling.patch'
    destination.write_text(patch, encoding='utf-8', newline='\n')
    if apply_unified(original, patch) != current:
        raise ValueError('generated patch is not exact')
    print('patched_sha256=' + digest(current))
