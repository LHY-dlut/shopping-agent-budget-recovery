"""Evaluate frozen SFT/GRPO receipts with separate home and checkout denominators.

The fixture actor replays privileged certified actions ONLY in an isolated fixture
directory. Real evaluation sends public history to the verified HF/PEFT endpoint.
"""
import argparse
from copy import deepcopy
import gzip
import importlib.util
import json
from pathlib import Path
import sys
import time
from uuid import uuid4

from eval_protocol import HERE, WORKSPACE, build, load, lines, native_runtime
from eval_aggregate import aggregate, read_rows
from model_receipts import read, sha, fingerprint, validate_document, validate_loaded_identity


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def policy_module(workspace, common, alias):
    spec = importlib.util.spec_from_file_location('grpo_pilot_public_actor', Path(workspace) / 'experiments/base_rule_pairs/agents.py')
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    from shopping_grpo.environment.observation import render_json_observation
    policy.PROMPT, policy.TOOLS = common['system_prompt'], common['tools']
    policy.SHAPES = {t['function']['name']: t['function']['parameters'] for t in policy.TOOLS}
    policy.WINDOW, policy.LIMIT, policy.DECODE = common['context_window'], common['max_decisions'], common['decode']
    policy.ALIAS = alias
    policy.public_page = render_json_observation
    return policy


def identify(transport, receipt):
    cards = transport.request('/v1/models', None, 10).get('data', [])
    if len(cards) != 1:
        raise ValueError('evaluation requires exactly one loaded model identity')
    return validate_loaded_identity(receipt, cards[0])


def fixture_transport(actions, alias):
    actions = iter(actions)
    def send(payload, timeout):
        if payload.get('model') != alias:
            raise ValueError('fixture alias mismatch')
        name, args = next(actions)
        return {'model': alias, 'choices': [{'finish_reason': 'tool_calls', 'message': {
            'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'fixture-' + uuid4().hex,
            'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args, ensure_ascii=False)}}]}}]}
    return send


def collect(document, workspace, assets, root, arm, *, panels=None, receipt=None, port=18122, minutes=30, fixture=False, limit=None):
    root, workspace = Path(root), Path(workspace)
    if fixture != ('fixtures' in root.parts):
        raise ValueError('fixture output must be inside a fixtures directory; real output must be outside it')
    if not fixture:
        validate_document(receipt)
        if receipt.get('synthetic') or receipt['kind'] != arm:
            raise ValueError('wrong model receipt kind or synthetic receipt for real evaluation')
    receipt_id = fingerprint(receipt) if receipt else fingerprint({'fixture': True, 'arm': arm})
    runtime, recovery, ordinary, server, environment_id = native_runtime(workspace, assets)
    common = document['common']
    policy = policy_module(workspace, common, receipt['alias'] if receipt else 'fixture-' + arm)
    transport = None if fixture else policy.LocalVllm(port)
    identity = {'synthetic': True, 'model_load': 'NOT_RUN'} if fixture else identify(transport, receipt)
    old_private = {r['id']: r for r in lines(workspace / 'experiments/base_rule_pairs/data/witnesses.private.jsonl')}
    fresh = {r['id']: r for r in lines(workspace / 'experiments/recovery_mix/data/fresh.private.jsonl')}
    cases = {r['id']: r for r in lines(workspace / 'experiments/recovery_mix/native/cases.private.jsonl')}
    deadline = time.monotonic() + minutes * 60
    try:
        for name in panels or document['panels']:
            panel = document['panels'][name]
            directory = root / name / arm
            directory.mkdir(parents=True, exist_ok=True)
            previous = read_rows(directory, panel, arm, receipt_id)
            if previous and {r['environment_id'] for r in previous.values()} != {environment_id}:
                raise ValueError('cannot resume evaluation with a different environment/index')
            if not fixture:
                identify(transport, receipt)
            for task in panel['tasks'][:limit]:
                if task['task_id'] in previous:
                    continue  # One admitted attempt, including failed/interrupted attempts.
                if time.monotonic() >= deadline:
                    return
                tid, text = task['task_id'], task['text']
                truth = old_private[tid] if panel['family'] == 'ordinary' else fresh[tid]
                case = None if panel['family'] == 'ordinary' else cases[task['source_group']]
                if case:
                    goal = recovery.native_goal(server, case, text)
                else:
                    goal = deepcopy(server.goals[truth['source']])
                    goal.update(deepcopy(truth['goal_patch']))
                row = {'task_id': tid, 'panel': name, 'start': panel['start'], 'arm': arm,
                       'source_group': task['source_group'], 'cell': task['cell'], 'route': task['route'],
                       'protocol_id': panel['protocol_id'], 'environment_id': environment_id,
                       'model_receipt_sha256': receipt_id, 'model_identity': identity,
                       'synthetic': fixture, 'run_id': uuid4().hex, 'status': 'running'}
                path = directory / (tid + '.json')
                with path.open('x', encoding='utf-8') as stream:
                    json.dump(row, stream, ensure_ascii=False)
                turns, history, trace, terminal, fork = [], [], [], None, None
                pre, status, error, grade = 0, 'infrastructure', None, {'correct': False, 'verdict': 'infrastructure'}
                since = time.monotonic()
                try:
                    with runtime.episode(server, goal) as session:
                        trace = session.trace
                        if panel['start'] == 'checkout':
                            history = [{'role': 'system', 'content': policy.PROMPT},
                                       {'role': 'user', 'content': text + '\n' + policy.public_page(session.obs)}]
                            recovery.decision_prefix(session, case)
                            for n, step in enumerate(session.trace, 1):
                                call_id = 'prefix-' + str(n)
                                history.extend([{'role': 'assistant', 'content': None, 'tool_calls': [{
                                    'id': call_id, 'type': 'function', 'function': {'name': step['tool'],
                                    'arguments': json.dumps(step['args'], ensure_ascii=False)}}]},
                                    {'role': 'tool', 'tool_call_id': call_id, 'name': step['tool'],
                                     'content': policy.public_page(step['observation'])}])
                            fork = recovery.signature(session.obs)
                            if fork != truth['witness']['fork_hash']:
                                raise ValueError('checkout state differs from certified witness')
                        pre = len(trace)
                        call = fixture_transport(truth['witness']['actions'][pre:], policy.ALIAS) if fixture else transport
                        def send(payload, timeout):
                            if history:
                                payload = dict(payload, messages=history + payload['messages'][2:])
                            return call(payload, timeout)
                        try:
                            policy.play_chat(text, session, send, turns, min(deadline, since + common['episode_timeout']))
                            status = 'completed' if session.terminal else 'missing_terminal'
                        except policy.ProbeError as exc:
                            status, error = exc.status, str(exc)
                        terminal = session.terminal
                        if case:
                            grade = recovery.grade(server, case, text, session, status)
                        else:
                            raw = ordinary.score(server, truth, goal, terminal, trace, status)
                            grade = {**raw, 'correct': raw['verified'], 'verdict': raw['reason'],
                                     'overspent': bool(terminal and terminal.get('price') is not None and terminal['price'] > truth['budget'])}
                        reward = server.user_sessions[session.env.session].get('verbose_info') or {}
                        grade['native_reward_valid'] = reward.get('reward_valid')
                        grade['native_strict_gold'] = bool(status == 'completed' and terminal and
                            terminal.get('native_outcome') == 'gold_purchase' and reward.get('reward_valid') is True)
                except KeyboardInterrupt:
                    status, error = 'cancelled', 'user interrupted evaluation'
                except Exception as exc:
                    status, error = 'infrastructure', f'{type(exc).__name__}: {exc}'
                if status != 'completed':
                    grade = dict(grade, correct=False, verdict=status)
                archive = directory / (tid + '.trace.json.gz')
                with gzip.open(archive, 'wt', encoding='utf-8') as stream:
                    json.dump({'run_id': row['run_id'], 'steps': trace, 'prefix_steps': pre,
                               'model_turns': turns, 'terminal': terminal, 'synthetic': fixture}, stream, ensure_ascii=False)
                usage = [t.get('usage') or {} for t in turns]
                tokens = sum(u['completion_tokens'] for u in usage) if usage and all(isinstance(u.get('completion_tokens'), int) for u in usage) else None
                row.update(status=status, error=error, score=grade, fork_hash=fork, prefix_actions=pre,
                           policy_actions=len(trace) - pre, total_environment_actions=len(trace),
                           model_requests=len(turns), completion_tokens=tokens,
                           seconds=time.monotonic() - since, trace_sha256=sha(archive))
                save(path, row)
                print(f'{name} {arm} {tid} {status} {grade["verdict"]}', flush=True)
                if status in {'infrastructure', 'timeout', 'cancelled'}:
                    raise RuntimeError(f'{name} {tid}: {status}: {error}')
    finally:
        server.search_engine.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('freeze', 'plan', 'run', 'fixture', 'summary'))
    p.add_argument('--workspace', type=Path, default=WORKSPACE)
    p.add_argument('--protocol', type=Path, default=HERE / 'evaluation/protocol.json')
    p.add_argument('--assets', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--arm', choices=('sft', 'grpo', 'grpo_smoke'))
    p.add_argument('--receipt', type=Path)
    p.add_argument('--panel', choices=('old24-home', 'recovery36-home', 'recovery36-checkout'), action='append')
    p.add_argument('--port', type=int, default=18122)
    p.add_argument('--minutes', type=float, default=30)
    p.add_argument('--limit', type=int)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    if not 0 < a.minutes <= 60 or a.limit is not None and a.limit < 1:
        p.error('positive bounded minutes/task limit required')
    if a.action == 'freeze':
        document = build(a.workspace)
        a.protocol.parent.mkdir(parents=True, exist_ok=True)
        with a.protocol.open('x', encoding='utf-8') as stream:
            json.dump(document, stream, ensure_ascii=False, indent=2)
    document = load(a.protocol, a.workspace)
    if a.action in {'freeze', 'plan'} or a.action == 'run' and not a.execute:
        print(json.dumps({'status': 'PLANNED', 'panels': {k: {'start': v['start'], 'denominator': v['denominator'], 'protocol_id': v['protocol_id']} for k, v in document['panels'].items()},
                          'backend': document['common']['backend'], 'real_inference': 'NOT_RUN'}, ensure_ascii=False, indent=2))
        return
    if not a.output:
        p.error('--output required')
    if a.action == 'summary':
        aggregate(a.output, document)
        return
    if not a.assets:
        p.error('--assets required')
    if a.action == 'run' and (not a.receipt or not a.arm):
        p.error('real run requires --receipt and --arm')
    if a.action == 'fixture':
        if a.receipt or a.arm:
            p.error('fixture accepts no real receipt/arm; both synthetic actors are scripted')
        for arm in ('sft', 'grpo'):
            collect(document, a.workspace, a.assets, a.output, arm, panels=a.panel, fixture=True, minutes=a.minutes, limit=a.limit)
    else:
        collect(document, a.workspace, a.assets, a.output, a.arm, panels=a.panel, receipt=read(a.receipt), port=a.port, minutes=a.minutes, limit=a.limit)
    aggregate(a.output, document, arms=(a.arm,) if a.arm == 'grpo_smoke' else ('sft', 'grpo'))


if __name__ == '__main__':
    main()
