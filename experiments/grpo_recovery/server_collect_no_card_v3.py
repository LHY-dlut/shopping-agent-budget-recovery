"""Archive only this no-card run's evidence, not models, indexes or credentials."""
from datetime import datetime, timezone
import glob
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path('/root/autodl-tmp/shopping-agent')
BUNDLE = Path('/root/autodl-tmp/grpo-recovery-pilot-v3')
SESSION = ROOT / 'outputs/audit/no-card-v3-20261127T033428Z'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


state = read(SESSION / 'completion.json')
if state['status'] != 'CPU_READY_MODEL_AND_TRAINING_NOT_RUN':
    raise RuntimeError('CPU preparation has not passed')
ready = read(BUNDLE / 'cpu-ready.json')
preparation = Path(ready['run'])
run = read(preparation / 'run.json')
if run['status'] != 'SUCCEEDED' or any(c.get('exit_code') != 0 for c in run['commands']):
    raise ValueError('CPU command did not succeed')
receipt = read(SESSION / 'grpo-smoke-model-receipt.json')
if receipt['kind'] != 'grpo_smoke' or receipt['loaded'] != 'NOT_RUN' or receipt['training']['optimizer_updates'] != 2:
    raise ValueError('smoke artifact file receipt mismatch')
if glob.glob('/dev/nvidia*'):
    raise ValueError('GPU mode detected unexpectedly')
plan = read(BUNDLE / 'plan.json')
after = {n: sha(ROOT / n) for n in plan['protected_config']}
if after != plan['protected_config']:
    raise ValueError('protected config mutated')
updates = {n: sha(ROOT / n) for n in plan['updates']}
if any(updates[n] != spec['after'] for n, spec in plan['updates'].items()):
    raise ValueError('applied source hash differs')
fixtures = read(preparation / 'fixtures/evaluation/summary.json')
if fixtures['scope'] != 'SCRIPTED_FIXTURE_NO_MODEL_SCORES':
    raise ValueError('wrong fixture report scope')
results = {name: {arm: value['all'] for arm, value in panel['arms'].items()} for name, panel in fixtures['panels'].items()}
if any(v['attempted'] != 3 or v['correct'] != 3 for panel in results.values() for v in panel.values()):
    raise ValueError('scripted fixture attempts did not pass')
summary = {'status': 'DEPLOYED_AND_CPU_READY_NO_NEW_MODEL_EXECUTION', 'collected_utc': datetime.now(timezone.utc).isoformat(),
           'session': str(SESSION), 'preparation': str(preparation), 'commands': [{'name': c['name'], 'exit_code': c['exit_code']} for c in run['commands']],
           'protected_config_after': after, 'source_after': updates, 'fixture_panels': results, 'scripted_fixture_attempts': 18,
           'plan_sha256': sha(BUNDLE / 'plan.json'), 'data_sha256': ready['data_sha256'],
           'sft_model_receipt_sha256': sha(preparation / 'sft-model-receipt.json'), 'grpo_smoke_model_receipt_sha256': sha(SESSION / 'grpo-smoke-model-receipt.json'),
           'planned_training_output_exists': (ROOT / 'outputs/pilots/grpo-recovery/planned20-no-card').exists(),
           'new_inference': 'NOT_RUN', 'new_training': 'NOT_RUN', 'new_merge': 'NOT_RUN', 'final200': 'NOT_RUN',
           'gpu_devices': [], 'memory_events': Path('/sys/fs/cgroup/memory.events').read_text(),
           'processes': subprocess.run(['ps', '-eo', 'pid,ppid,etimes,comm'], text=True, capture_output=True).stdout}
(SESSION / 'evidence-summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
archive = SESSION / 'no-card-v3-evidence.tar.gz'
files = {}
for prefix, directory in [('session', SESSION), ('preparation', preparation)]:
    for path in directory.rglob('*'):
        if path.is_file() and path.suffix in {'.json', '.jsonl', '.log', '.py', '.csv', '.md', '.gz'} and path != archive and path.stat().st_size < 8 * 1024**2:
            files[prefix + '/' + path.relative_to(directory).as_posix()] = path
for name in ('plan.json', 'cpu-ready.json', 'README.md', 'runtime-evidence.json'):
    files['deployment/' + name] = BUNDLE / name
files['deployment/evaluation-protocol.json'] = BUNDLE / 'eval_workspace/experiments/grpo_recovery/evaluation/protocol.json'
files['deployment/driver.py'] = Path('/root/autodl-tmp/server_no_card_v3.py')
with tarfile.open(archive, 'w:gz') as tar:
    for name, path in sorted(files.items()):
        tar.add(path, arcname=name, recursive=False)
result = {'status': 'ARCHIVE_CREATED', 'archive': str(archive), 'sha256': sha(archive), 'bytes': archive.stat().st_size, 'members': len(files)}
(SESSION / 'evidence-archive.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
print(json.dumps(result, indent=2))
