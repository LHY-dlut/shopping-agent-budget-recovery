"""Export a verified pilot checkpoint, verify its adapter and run paired evaluation.

Default is planning only. No second training run, reward tuning, dependency
installation or Final200 evaluation is performed by this controller.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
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


def verified_training(value, steps=20):
    statuses = {20: 'TWENTY_UPDATES_AND_SAMPLED_CHANGES_VERIFIED',
                40: 'BOUNDED_UPDATES_AND_SAMPLED_CHANGES_VERIFIED'}
    if (steps not in statuses or value.get('status') != statuses[steps]
            or value.get('optimizer_updates') != steps or value.get('adamw_measurements') != steps):
        raise ValueError(f'pilot{steps} update/parameter verification has not passed')


def verify_pilot40(bundle, output, session, proof_path):
    from run_pilot_session import verify_updates
    from v9_ablation import ARM_PRESETS, verify_nonblocking_updates
    proof = read(proof_path)
    plan = read(bundle / 'plan.json')
    arm_preset = proof.get('arm_preset', 'v9')
    if arm_preset not in ARM_PRESETS:
        raise ValueError(f'unknown V9 arm_preset: {arm_preset!r}')
    expect_quota_metrics = ARM_PRESETS[arm_preset]['expect_quota_metrics']
    if (proof.get('synthetic') is not False or proof.get('mode') != 'pilot'
            or proof.get('status') != 'REAL_V9_PILOT40_UPDATES_VERIFIED'
            or proof.get('required_updates') != 40 or plan['pilot']['required_optimizer_updates'] != 40
            or proof.get('run_id') != output.name or proof.get('plan_sha256') != sha(bundle / 'plan.json')
            or proof.get('model_sha256') != plan['model']['weight_sha256']):
        raise ValueError('wrong V9 pilot proof, model, plan or run')
    updates = verify_updates(output, session / 'optimizer-probe', required_updates=40)
    verified_training(updates, 40)
    if proof.get('updates') != updates or proof.get('quota') != verify_nonblocking_updates(
        output, 40, expect_quota_metrics=expect_quota_metrics
    ):
        raise ValueError('V9 pilot proof differs from native updates or optimized groups')


CHAT_V5_SHA = '1e43f3f7fd759c586aa636f777c8e8f9fc5571c3b6dabb51d8803727064b8e19'


def receipt_environment(env, session, frozen_ep):
    # 只将凭据格式适配提供给子进程，判分、生成服务和 protocol 均从冻结目录运行。
    overlay = session / 'pilot40-receipt-runtime'
    overlay.mkdir(exist_ok=True)
    source = Path(__file__).with_name('model_receipts.py')
    shutil.copyfile(source, overlay / source.name)
    if set(overlay.iterdir()) - {overlay/source.name, overlay/'__pycache__'}:
        raise ValueError('unexpected modules in the receipt adapter directory')
    env['PYTHONPATH'] = os.pathsep.join((str(overlay), str(frozen_ep), env['PYTHONPATH']))
    return overlay / source.name


def verify_chatv5_summary(summary, document):
    sizes = {'old24-home': 24, 'recovery36-home': 36, 'recovery36-checkout': 36}
    if summary['scope'] != 'REAL_DEVELOPMENT_ATTEMPTS' or set(summary['panels']) != set(sizes):
        raise ValueError('expected three real ChatV5 panels')
    for name, count in sizes.items():
        panel = summary['panels'][name]
        if panel['protocol_id'] != document['panels'][name]['protocol_id']:
            raise ValueError(f'wrong {name} protocol')
        for arm in ('sft', 'grpo'):
            metrics = panel['arms'][arm]['all']
            if metrics['denominator'] != count or metrics['complete_results'] != count or not metrics['coverage_complete']:
                raise ValueError(f'incomplete {name}/{arm} evaluation')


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
    steps = read(a.bundle / 'plan.json')['pilot']['required_optimizer_updates']
    if steps not in (20, 40):
        p.error('expected a 20- or 40-step pilot plan')
    tag = f'grpo{steps}'
    if not a.execute:
        print(json.dumps({'status': 'PLANNED', 'required_updates': steps, 'checkpoint': f'global_step_{steps}/actor',
                          'training': 'NOT_RUN', 'export': 'NOT_RUN', 'evaluation': 'NOT_RUN'})); return
    project, session, control = a.project.resolve(), a.session.resolve(), a.control.resolve()
    output = project / 'outputs/pilots/grpo-recovery' / a.run_id
    if steps == 40 and (not a.training_proof or output.resolve().parent != (project / 'outputs/pilots/grpo-recovery').resolve()):
        p.error('V9 needs a completed pilot proof and a single run directory')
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
    if steps == 40:
        verify_pilot40(a.bundle, output, session, a.training_proof)
        from quota_session_guard import register
        from quota_postprocess import prepare_baseline
        register(control, a.bundle)
        if a.bundle.resolve() != a.eval_bundle.resolve():
            raise ValueError('V9 uses its packaged ChatV5 evaluation')
        prepare_baseline(a.bundle, session)
    elif a.training_proof:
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
    if steps == 20:
        cleanup_owned(control)
    sys.path.insert(0, str(project / 'scripts'))
    from run_control import RunRecord
    record = RunRecord(stage=f'{tag}-export-evaluation', output_root=session / 'jobs',
                       config={'run_id': a.run_id, 'checkpoint_step': steps},
                       validation_level='REAL_GPU_EXPORT_AND_EVALUATION')
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', UV_OFFLINE='1',
               PYTHONUTF8='1', PYTHONIOENCODING='utf-8', OMP_NUM_THREADS='4',
               NO_PROXY='localhost,127.0.0.1', no_proxy='localhost,127.0.0.1')
    env['PYTHONPATH'] = ':'.join(('/root/autodl-tmp/cv2guard', str(project / 'src'), str(project / 'environments/ShopSimulator/shop_env')))
    py = str(project / '.venv/bin/python'); ep = a.eval_bundle.resolve() / 'eval_workspace/experiments/grpo_recovery'
    receipt_script = ep / 'model_receipts.py'
    interpreter_flags = []
    registration_flags = []
    protocol_flags = []
    if steps == 40:
        protocol = ep/'evaluation/protocol.json'
        if sha(protocol) != CHAT_V5_SHA:
            raise ValueError('ChatV5 protocol fingerprint differs')
        receipt_script = receipt_environment(env, session, ep)
        interpreter_flags = ['-P']
        registration_flags = ['--required-updates', '40']
        protocol_flags = ['--protocol', str(protocol)]
        status.update(protocol_sha256=CHAT_V5_SHA, receipt_adapter_sha256=sha(receipt_script))
    def run(argv, name, limit):
        left = read(control / 'session.json')['hard_deadline_unix'] - time.time() - 600
        if left < 60: raise TimeoutError('closeout reserve reached')
        record.run(argv, cwd=project, env=env, name=name, timeout_seconds=min(limit, left))
    status['status'] = 'EXPORTING'; save(session / 'postprocess.json', status)
    exported = output / 'exported'
    run([py, str(project / 'scripts/export_grpo.py'), '--checkpoint', str(output / f'global_step_{steps}' / 'actor'),
         '--output', str(exported)], 'official-export', 600)
    base = Path(read(a.bundle / 'plan.json')['model']['model_path'])
    save(session / 'export-base-verification.json', verify_base(base / 'model.safetensors', exported / 'model.safetensors'))
    receipt = session / f'{tag}-model-receipt.json'
    run([py, str(receipt_script), '--kind', 'grpo', '--alias', a.run_id, *registration_flags,
         '--base', str(base), '--adapter', str(exported / 'lora_adapter'),
         '--diagnostics', str(output / 'training_diagnostics.jsonl'), '--training-manifest', str(a.bundle / 'data/manifest.json'),
         '--output', str(receipt)], f'register-{tag}-files', 180)
    loaded = session / f'{tag}-v5-loaded.json'
    if loaded.exists():
        raise ValueError('expected a fresh service load receipt')
    service_argv = [py, *interpreter_flags, str(ep / 'hf_eval_service.py'), '--receipt', str(receipt), '--port', '18122',
                    '--load-receipt', str(loaded), '--execute']
    with (session / f'{tag}-v5-service.log').open('wb') as log:
        service = subprocess.Popen(service_argv, cwd=project, env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        known = read(control / 'owned-jobs.json'); known[str(service.pid)] = {'start_ticks': process_start(service.pid)}
        save(control / 'owned-jobs.json', known)
        save(session / f'{tag}-service-process.json', {'pid': service.pid, 'argv': service_argv})
        for _ in range(180):
            if loaded.exists(): break
            if service.poll() is not None: raise RuntimeError('GRPO model service failed during strict adapter load')
            time.sleep(1)
        else: raise TimeoutError('GRPO model service startup timeout')
        status['status'] = 'EVALUATING'; save(session / 'postprocess.json', status)
        left = read(control / 'session.json')['hard_deadline_unix'] - time.time() - 900
        minutes = min(30, int(left / 60))
        if minutes < 5: raise TimeoutError('not enough time for paired evaluation')
        run([str(project / 'environments/ShopSimulator/.venv-shopsim/bin/python'), *interpreter_flags, str(ep / 'evaluate_pilot.py'),
             'run', *protocol_flags, '--arm', 'grpo', '--receipt', str(receipt), '--assets', str(project / 'outputs/derived/grpo-recovery-assets'),
             '--output', str(session / 'evaluation-chat-v5'), '--panel', 'recovery36-home', '--panel', 'old24-home',
             '--panel', 'recovery36-checkout', '--minutes', str(minutes), '--execute'], 'paired-grpo-evaluation', minutes * 60 + 90)
        if steps == 40:
            verify_chatv5_summary(read(session / 'evaluation-chat-v5/summary.json'), read(protocol))
        status['status'] = 'EXPORTED_AND_EVALUATION_ENTRY_COMPLETED'; save(session / 'postprocess.json', status)
        record.artifact('summary', session / 'evaluation-chat-v5/summary.json'); record.transition('SUCCEEDED')
    finally:
        if service.poll() is None:
            service.terminate()
            try: service.wait(timeout=10)
            except subprocess.TimeoutExpired: service.kill(); service.wait(timeout=5)


if __name__ == '__main__':
    main()
