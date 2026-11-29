"""After verified20 updates: export, verify base/adapter, run the frozen paired evaluation.

Default is planning only. No second training run, reward tuning, dependency
installation or Final200 evaluation is performed by this controller.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verified_training(value):
    if (value.get('status') != 'TWENTY_UPDATES_AND_SAMPLED_CHANGES_VERIFIED'
            or value.get('optimizer_updates') != 20 or value.get('adamw_measurements') != 20):
        raise ValueError('pilot20 update/parameter verification has not passed')


def verify_base(base, exported):
    left, right = sha(base), sha(exported)
    if left == right:
        return {'status': 'BYTE_IDENTICAL', 'sft_sha256': left, 'export_sha256': right}
    import torch
    from safetensors import safe_open
    with safe_open(str(base), framework='pt', device='cpu') as a, safe_open(str(exported), framework='pt', device='cpu') as b:
        if set(a.keys()) != set(b.keys()): raise ValueError('exported base keys differ from frozen SFT')
        count = 0
        for key in a.keys():
            x, y = a.get_tensor(key), b.get_tensor(key)
            if x.dtype != y.dtype or x.shape != y.shape or not torch.equal(x, y):
                raise ValueError('exported base tensor differs: ' + key)
            count += 1
    return {'status': 'EXACT_TENSOR_EQUALITY_DIFFERENT_SERIALIZATION', 'tensors': count,
            'sft_sha256': left, 'export_sha256': right}


def process_start(pid):
    return int(Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()[19])


def cleanup_owned(control):
    """Never signal a PID without its recorded process-start identity."""
    protected = {os.getpid(), os.getppid(), 1, read(control / 'session.json')['guard_pid']}
    known = read(control / 'observed-owned-jobs.json') if (control / 'observed-owned-jobs.json').exists() else {}
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for text, identity in known.items():
            pid = int(text)
            if pid in protected: continue
            try:
                if process_start(pid) == identity['start_ticks']: os.kill(pid, sig)
            except (OSError, ValueError, IndexError): pass
        time.sleep(3)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--eval-bundle', type=Path, required=True)
    p.add_argument('--session', type=Path, required=True)
    p.add_argument('--control', type=Path, required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--training-proof', type=Path, help='completed separately verified quota run; never starts training')
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    if not a.execute:
        print(json.dumps({'status': 'PLANNED', 'training': 'NOT_RUN', 'export': 'NOT_RUN', 'evaluation': 'NOT_RUN'})); return
    project, session, control = a.project.resolve(), a.session.resolve(), a.control.resolve()
    output = project / 'outputs/pilots/grpo-recovery' / a.run_id
    status = {'status': 'WAITING_VERIFIED_PILOT', 'run_id': a.run_id, 'training_performed_by_this_controller': False}
    save(session / 'postprocess.json', status)
    while not a.training_proof:
        jobs = list((session / 'jobs').glob('grpo20-pilot-*/run.json'))
        if len(jobs) == 1:
            job = read(jobs[0])
            if job['status'] not in {'PLANNED', 'RUNNING'}:
                if job['status'] != 'SUCCEEDED': raise RuntimeError('pilot training failed; no export/evaluation as20')
                break
        if time.time() >= read(control / 'session.json')['hard_deadline_unix'] - 900:
            raise TimeoutError('session closeout time reached while waiting for pilot')
        time.sleep(4)
    if a.training_proof:
        from quota_ablation import verify_quota
        from run_pilot_session import verify_updates
        proof = read(a.training_proof)
        if (proof.get('synthetic') is not False or proof.get('status') != 'REAL_QUOTA20_UPDATES_VERIFIED'
                or proof.get('run_id') != a.run_id or proof.get('plan_sha256') != sha(a.bundle / 'plan.json')):
            raise ValueError('completed quota proof does not belong to this exact run/bundle')
        verified_training(verify_updates(output, session / 'optimizer-probe'))
        verify_quota(output, 20)
    else:
        verified_training(read(session / 'pilot-verification.json'))
    cleanup_owned(control)
    sys.path.insert(0, str(project / 'scripts'))
    from run_control import RunRecord
    record = RunRecord(stage='grpo20-export-evaluation', output_root=session / 'jobs',
                       config={'run_id': a.run_id, 'scope': 'exact20 final checkpoint; no selection by dev score'},
                       validation_level='REAL_GPU_EXPORT_AND_EVALUATION')
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', UV_OFFLINE='1',
               PYTHONUTF8='1', PYTHONIOENCODING='utf-8', OMP_NUM_THREADS='4',
               NO_PROXY='localhost,127.0.0.1', no_proxy='localhost,127.0.0.1')
    env['PYTHONPATH'] = ':'.join(('/root/autodl-tmp/cv2guard', str(project / 'src'), str(project / 'environments/ShopSimulator/shop_env')))
    py = str(project / '.venv/bin/python'); ep = a.eval_bundle.resolve() / 'eval_workspace/experiments/grpo_recovery'
    def run(argv, name, limit):
        left = read(control / 'session.json')['hard_deadline_unix'] - time.time() - 600
        if left < 60: raise TimeoutError('closeout reserve reached')
        record.run(argv, cwd=project, env=env, name=name, timeout_seconds=min(limit, left))
    status['status'] = 'EXPORTING'; save(session / 'postprocess.json', status)
    exported = output / 'exported'
    run([py, str(project / 'scripts/export_grpo.py'), '--checkpoint', str(output / 'global_step_20/actor'),
         '--output', str(exported)], 'official-export', 600)
    base = Path(read(a.bundle / 'plan.json')['model']['model_path'])
    save(session / 'export-base-verification.json', verify_base(base / 'model.safetensors', exported / 'model.safetensors'))
    receipt = session / 'grpo20-model-receipt.json'
    run([py, str(ep / 'model_receipts.py'), '--kind', 'grpo', '--alias', a.run_id,
         '--base', str(base), '--adapter', str(exported / 'lora_adapter'),
         '--diagnostics', str(output / 'training_diagnostics.jsonl'), '--training-manifest', str(a.bundle / 'data/manifest.json'),
         '--output', str(receipt)], 'register-grpo20-files', 180)
    service_argv = [py, str(ep / 'hf_eval_service.py'), '--receipt', str(receipt), '--port', '18122',
                    '--load-receipt', str(session / 'grpo20-v5-loaded.json'), '--execute']
    with (session / 'grpo20-v5-service.log').open('wb') as log:
        service = subprocess.Popen(service_argv, cwd=project, env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    known = read(control / 'owned-jobs.json'); known[str(service.pid)] = {'start_ticks': process_start(service.pid)}
    save(control / 'owned-jobs.json', known)
    save(session / 'grpo20-service-process.json', {'pid': service.pid, 'argv': service_argv})
    try:
        for _ in range(180):
            if (session / 'grpo20-v5-loaded.json').exists(): break
            if service.poll() is not None: raise RuntimeError('GRPO model service failed during strict adapter load')
            time.sleep(1)
        else: raise TimeoutError('GRPO model service startup timeout')
        status['status'] = 'EVALUATING'; save(session / 'postprocess.json', status)
        left = read(control / 'session.json')['hard_deadline_unix'] - time.time() - 900
        minutes = min(30, int(left / 60))
        if minutes < 5: raise TimeoutError('not enough time for paired evaluation')
        run([str(project / 'environments/ShopSimulator/.venv-shopsim/bin/python'), str(ep / 'evaluate_pilot.py'),
             'run', '--arm', 'grpo', '--receipt', str(receipt), '--assets', str(project / 'outputs/derived/grpo-recovery-assets'),
             '--output', str(session / 'evaluation-chat-v5'), '--panel', 'recovery36-home', '--panel', 'old24-home',
             '--panel', 'recovery36-checkout', '--minutes', str(minutes), '--execute'], 'paired-grpo-evaluation', minutes * 60 + 90)
        status['status'] = 'EXPORTED_AND_EVALUATION_ENTRY_COMPLETED'; save(session / 'postprocess.json', status)
        record.artifact('summary', session / 'evaluation-chat-v5/summary.json'); record.transition('SUCCEEDED')
    finally:
        if service.poll() is None:
            service.terminate()
            try: service.wait(timeout=10)
            except subprocess.TimeoutExpired: service.kill(); service.wait(timeout=5)


if __name__ == '__main__':
    main()
