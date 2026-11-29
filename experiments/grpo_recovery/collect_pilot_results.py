"""Collect the actual20-update experiment and failures; never invent missing scores."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--session', type=Path, required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--training-bundle', type=Path, required=True)
    p.add_argument('--eval-bundle', type=Path, required=True)
    a = p.parse_args()
    project, session = a.project.resolve(), a.session.resolve()
    retry = session / 'retry-metadata-v6'
    output = project / 'outputs/pilots/grpo-recovery' / a.run_id
    verification = read(retry / 'pilot-verification.json')
    if verification.get('optimizer_updates') != 20 or verification.get('adamw_measurements') != 20:
        raise ValueError('actual20-update verification missing')
    comparison = session / 'evaluation-chat-v5'
    report = read(comparison / 'summary.json')
    receipt = read(retry / 'grpo20-model-receipt.json')
    loaded = read(retry / 'grpo20-v5-loaded.json')
    if loaded.get('adapter_applied') is not True or loaded.get('verified_adapter_tensors', 0) < 1:
        raise ValueError('actual adapter load not verified')
    if loaded['adapter_weight_sha256'] != receipt['adapter']['weight_sha256']:
        raise ValueError('loaded adapter fingerprint differs')
    # The baseline files admitted before training must remain byte-identical.
    baseline_unchanged = 0
    with tarfile.open(session / 'sft-baseline-evidence.tar.gz') as t:
        for member in t.getmembers():
            if '/sft/' in member.name and member.isfile():
                actual = session / member.name
                if hashlib.file_digest(t.extractfile(member), 'sha256').hexdigest() != sha(actual):
                    raise ValueError('SFT baseline attempt/trace changed after training')
                baseline_unchanged += 1
    if baseline_unchanged != 192: raise ValueError('not all96 baseline rows/traces were checked')
    read(output / 'global_step_20/actor/fsdp_config.json')
    checkpoints = [{'path': str(f.relative_to(output)), 'bytes': f.stat().st_size}
                   for f in (output / 'global_step_20').rglob('*') if f.is_file()]
    measurements = [json.loads(l) for l in (retry / 'device.jsonl').read_text().splitlines() if l.strip()]
    device_values = []
    for row in measurements:
        for value in row.get('device', '').splitlines():
            try: device_values.append(int(value.split(',')[1].strip().split()[0]))
            except (IndexError, ValueError): pass
    events = [json.loads(l) for l in (output / 'training_diagnostics.jsonl').read_text().splitlines() if l.strip()]
    exposure = {}
    for kind in ('generation_batch', 'optimizer_step'):
        counts, groups = Counter(), set()
        for event in events:
            if event.get('event') != kind: continue
            for rollout in event.get('rollouts', []):
                family = 'recovery' if rollout.get('task_contract') is not None else 'ordinary'
                counts[family] += 1; groups.add((event['global_step'], rollout['uid'], family))
        exposure[kind] = {'rollouts': dict(counts), 'groups': dict(Counter(x[2] for x in groups))}
    (retry / 'training-exposure-final.json').write_text(json.dumps(exposure, indent=2) + '\n')
    lineage = {'source_sft_weight_sha256': receipt['base']['weight_sha256'], 'optimizer_updates': 20,
               'earlier_failed_attempt_updates': 3, 'failed_attempt_updates_included_in_this_model': False,
               'data_manifest_sha256': sha(a.training_bundle / 'data/manifest.json'),
               'training_plan_sha256': sha(a.training_bundle / 'plan.json'),
               'eval_protocol_sha256': sha(a.eval_bundle / 'eval_workspace/experiments/grpo_recovery/evaluation/protocol.json'),
               'native_diagnostics_sha256': sha(output / 'training_diagnostics.jsonl')}
    adapter = Path(receipt['adapter']['path'])
    (adapter / 'training_lineage.json').write_text(json.dumps(lineage, indent=2) + '\n')
    archive = retry / 'grpo20.adapter.tar.gz'
    with tarfile.open(archive, 'w:gz') as t:
        for f in adapter.iterdir():
            if f.is_file() and (f.suffix == '.json' or f.name == 'adapter_model.safetensors'):
                t.add(f, arcname='adapter/' + f.name, recursive=False)
    coverage = {name: {arm: values['all']['coverage_complete'] for arm, values in panel['arms'].items()}
                for name, panel in report['panels'].items()}
    summary = {'status': 'PILOT20_FULL_PAIRED_DEVELOPMENT_EVALUATION_SAVED' if all(v for panel in coverage.values() for v in panel.values()) else 'PILOT20_WITH_PARTIAL_DEVELOPMENT_EVALUATION_SAVED', 'run_id': a.run_id,
               'optimizer_updates': 20, 'failed_attempt_updates': 3, 'verification': verification,
               'coverage': coverage, 'comparison': report, 'baseline_rows_and_traces_unchanged': baseline_unchanged,
               'adapter_receipt': receipt, 'loaded_identity': loaded, 'checkpoints': checkpoints,
               'sampled_device_peak_mib': max(device_values) if device_values else None,
               'device_scope': '5s samples, not exact instantaneous peak', 'training_exposure': exposure,
               'base_equivalence': read(retry / 'export-base-verification.json'),
               'adapter_archive': {'path': str(archive), 'sha256': sha(archive), 'bytes': archive.stat().st_size},
               'full_training_resume': 'NOT_RUN', 'independent_actor_rollout_hash_check': 'NOT_RUN',
               'final200': 'NOT_RUN', 'judge_panel': None, 'judge_scope': 'deterministic_only'}
    (session / 'final-results.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    files = {}
    def add_directory(prefix, directory):
        for f in directory.rglob('*'):
            if f.is_symlink() or not f.is_file(): continue
            if f.stat().st_size >= 8 * 1024**2: continue
            if f.suffix not in {'.json', '.jsonl', '.log', '.py', '.csv', '.md', '.yaml'} and not f.name.endswith('.trace.json.gz'): continue
            files[prefix + '/' + f.relative_to(directory).as_posix()] = f
    add_directory('session', session)
    for run_id in ('grpo20-20261128T043453', a.run_id):
        directory = project / 'outputs/pilots/grpo-recovery' / run_id
        if directory.exists(): add_directory('attempt-outputs/' + run_id, directory)
    for run in (project / 'outputs/runs').glob('grpo-*'):
        meta = run / 'run.json'
        if not meta.is_file(): continue
        value = read(meta)
        config = json.dumps(value.get('config', {}))
        if 'grpo20-20261128T043453' in config:
            add_directory('native-runs/' + run.name, run)
    for prefix, bundle in (('training-bundle', a.training_bundle), ('evaluation-bundle', a.eval_bundle)):
        for name in ('plan.json', 'revision.json', 'cpu-ready.json', 'runtime-evidence.json'):
            f = bundle / name
            if f.is_file(): files[prefix + '/' + name] = f
    eval_root = a.eval_bundle / 'eval_workspace/experiments/grpo_recovery'
    for name in ('eval_protocol.py', 'evaluate_pilot.py', 'eval_aggregate.py', 'model_receipts.py', 'hf_eval_service.py', 'evaluation/protocol.json'):
        files['frozen-evaluation/' + name] = eval_root / name
    for name in ('scripts/train_grpo.py', 'scripts/export_grpo.py', 'src/shopping_grpo/training/grpo/adapter/agent_loop.py',
                 'src/shopping_grpo/training/sft/dataset.py', 'configs/grpo_recovery_pilot.yaml', 'configs/grpo_recovery.yaml'):
        files['applied-source/' + name] = project / name
    for name in ('run_pilot_session.py', 'finish_pilot_session.py'):
        files['session-controllers/' + name] = project.parent / name
    ready = read(a.training_bundle / 'cpu-ready.json')
    add_directory('cpu-preparation-v6', Path(ready['run']))
    final_archive = session / 'pilot20-final-evidence.tar.gz'
    with tarfile.open(final_archive, 'w:gz') as t:
        for name, f in sorted(files.items()): t.add(f, arcname=name, recursive=False)
    result = {'status': 'EVIDENCE_ARCHIVE_CREATED', 'archive': str(final_archive), 'sha256': sha(final_archive),
              'bytes': final_archive.stat().st_size, 'members': len(files), 'adapter': summary['adapter_archive']}
    (session / 'final-archive.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
