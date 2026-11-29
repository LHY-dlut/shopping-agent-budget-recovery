"""Bounded, existing-environment no-card deployment; no ML installation or training."""
import argparse
from datetime import datetime, timezone
import glob
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import time

PROJECT = Path('/root/autodl-tmp/shopping-agent')
ROOT = Path('/root/autodl-tmp')
BUNDLE = ROOT / 'grpo-recovery-pilot-v3'
ARCHIVE_SHA = 'e1d9da8f4f70caf5b4238cf88872298efad76ed13b7c200828400d0be6c12baf'
PARENT_SHA = '5276e25a81364901c587a723396ea5d99282c3dd23f989ea7f548940e03597f3'


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def memory():
    result = {}
    for n in ('memory.current', 'memory.peak', 'memory.events'):
        p = Path('/sys/fs/cgroup') / n
        if p.exists(): result[n] = p.read_text().strip()
    return result


def request_shutdown(session, reason):
    # Same exact AutoDL supervisor identity used by the earlier authorized
    # deadline guard. This requests container shutdown, never deletes an instance.
    for p in Path('/proc').iterdir():
        if not p.name.isdigit(): continue
        try:
            argv = (p / 'cmdline').read_bytes().split(b'\0')
            if argv[:3] == [b'/bin/supervisord', b'-c', b'/init/supervisor/supervisor.ini']:
                save(session / 'shutdown-request.json', {'utc': stamp(), 'reason': reason, 'pid': int(p.name), 'billing': 'NOT_QUERIED'})
                os.kill(int(p.name), signal.SIGTERM)
                return
        except (OSError, ProcessLookupError): pass
    raise RuntimeError('platform supervisor not found; evidence retained')


def guard(session):
    settings = read(session / 'session.json')
    while time.time() < settings['hard_deadline_unix']:
        if (session / 'shutdown-handled.json').exists(): return
        time.sleep(2)
    save(session / 'hard-deadline.json', {'utc': stamp(), 'memory': memory()})
    request_shutdown(session, 'authorized no-card session hard deadline')


def run(session):
    if glob.glob('/dev/nvidia*'):
        raise RuntimeError('BLOCKED: GPU allocation detected; this session is no-card only')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', UV_OFFLINE='1', PYTHONUTF8='1',
                      PYTHONIOENCODING='utf-8', OMP_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false',
                      HF_HOME=str(ROOT / 'cache/huggingface'), NO_PROXY='localhost,127.0.0.1', no_proxy='localhost,127.0.0.1')
    os.environ['PATH'] = '/root/miniconda3/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin'
    status = {'status': 'RUNNING', 'started_utc': stamp(), 'pid': os.getpid(), 'training': 'NOT_RUN',
              'inference': 'NOT_RUN', 'commands': [], 'memory_before': memory()}
    save(session / 'completion.json', status)
    def command(name, argv, timeout):
        item = {'name': name, 'argv': argv, 'started_utc': stamp()}
        status['commands'].append(item); save(session / 'completion.json', status)
        with (session / (name + '.log')).open('wb') as log:
            p = subprocess.Popen(argv, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 env=dict(os.environ), start_new_session=True)
            item['pid'] = p.pid; save(session / 'completion.json', status)
            try: code = p.wait(timeout=timeout)
            except BaseException:
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGTERM)
                    try: p.wait(timeout=8)
                    except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL); p.wait(timeout=8)
                raise
        item.update(exit_code=code, ended_utc=stamp(), memory=memory()); save(session / 'completion.json', status)
        if code: raise RuntimeError(f'{name} exited {code}; inspect its retained log')
    try:
        archive = ROOT / 'grpo-recovery-pilot-v3.tar.gz'
        if sha(archive) != ARCHIVE_SHA: raise ValueError('uploaded archive checksum mismatch')
        if BUNDLE.exists(): raise FileExistsError('deployment directory exists; preserve and inspect it')
        with tarfile.open(archive) as tar:
            names = tar.getnames()
            if len(names) != 98 or len(set(names)) != 98 or any(not n.startswith(BUNDLE.name + '/') for n in names):
                raise ValueError('archive member count/path mismatch')
            tar.extractall(ROOT, filter='data')
        plan = read(BUNDLE / 'plan.json')
        if sha(ROOT / 'grpo-recovery-http-v2/plan.json') != PARENT_SHA or plan['parent_plan_sha256'] != PARENT_SHA:
            raise ValueError('deployed parent plan differs')
        source = {}
        for n, expected in plan['protected_config'].items():
            source[n] = sha(PROJECT / n)
            if source[n] != expected: raise ValueError('protected config differs: ' + n)
        for name, expected in [
            ('outputs/pilots/budget-recovery/mix-20261125-1856/control/merged/model.safetensors', plan['model']['weight_sha256']),
            ('data/grpo/train.parquet', '98bb1799a42916b6ca2a1a2618f11cfec60f428e99e6ada448a78361768206e5'),
            ('outputs/derived/grpo-no-sft-dev/train.parquet', '4fbcf47b3e6033c06e3e4d2dee0922eaf43aa899373dab31050ce1e6b952b0c4'),
            ('outputs/smoke/grpo-recovery/grpo-smoke-20261126-2108/exported/lora_adapter/adapter_model.safetensors', '1499e9f3f939cd1f62007186a0d2ab7afeb68c0930c190a85f7e7ffb1e66fcf4')]:
            source[name] = sha(PROJECT / name)
            if source[name] != expected: raise ValueError('frozen model/data fingerprint differs: ' + name)
        save(session / 'source-before.json', source)
        prefix = [str(PROJECT / '.venv/bin/python'), str(BUNDLE / 'launch.py')]
        for action, timeout in [('verify', 60), ('apply', 60), ('cpu', 1500)]:
            command(action, prefix + [action, '--project', str(PROJECT)], timeout)
        command('pilot-plan-only', prefix + ['pilot', '--project', str(PROJECT), '--run-id', 'planned20-no-card', '--timeout-seconds', '1800'], 60)
        ready = read(BUNDLE / 'cpu-ready.json')
        save(session / 'cpu-ready.json', ready)
        for n, expected in plan['protected_config'].items():
            if sha(PROJECT / n) != expected: raise ValueError('protected config mutated: ' + n)
        status.update(status='CPU_READY_MODEL_AND_TRAINING_NOT_RUN', cpu_ready=ready, ended_utc=stamp(), memory_after=memory())
    except BaseException as exc:
        import traceback
        traceback.print_exc()
        status.update(status='FAILED', failure=f'{type(exc).__name__}: {exc}', ended_utc=stamp(), memory_after=memory())
    save(session / 'completion.json', status)
    return 0 if status['status'] == 'CPU_READY_MODEL_AND_TRAINING_NOT_RUN' else 1


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session', type=Path, required=True)
    p.add_argument('--guard', action='store_true')
    a = p.parse_args()
    if a.guard: guard(a.session)
    else: raise SystemExit(run(a.session))
