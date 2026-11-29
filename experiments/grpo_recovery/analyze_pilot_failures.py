"""Audit saved real trajectories and training exposure, without relabeling tasks."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / 'checks/gpu3h-20261128-28260/evidence'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit(evidence):
    evidence = Path(evidence)
    root = evidence / 'session/evaluation-chat-v5'
    details, counts, fingerprints = [], {}, {}
    for panel, denominator in (('old24-home', 24), ('recovery36-home', 36), ('recovery36-checkout', 36)):
        panel_rows = {}
        for arm in ('sft', 'grpo'):
            paths = sorted((root / panel / arm).glob('*.json'))
            if len(paths) != denominator:
                raise ValueError('missing real task denominator: ' + panel + '/' + arm)
            rows, verdicts, failure_actions = {}, Counter(), Counter()
            for path in paths:
                row = read(path)
                if row['task_id'] in rows or row['panel'] != panel or row['arm'] != arm or row['synthetic']:
                    raise ValueError('duplicate, mixed panel or fixture row')
                trace = path.with_suffix('.trace.json.gz')
                if sha(trace) != row['trace_sha256']:
                    raise ValueError('saved trace fingerprint differs: ' + str(trace))
                with gzip.open(trace, 'rt', encoding='utf-8') as stream:
                    steps = json.load(stream)['steps']
                score = row['score']
                verdicts[score['verdict']] += 1
                rows[row['task_id']] = row
                fingerprints[str(path.relative_to(evidence))] = sha(path)
                fingerprints[str(trace.relative_to(evidence))] = sha(trace)
                if score['correct']:
                    continue
                actions = [{'index': index, 'tool': step.get('tool'), 'args': step.get('args', {}),
                            'page_after': step.get('observation', {}).get('page_type')}
                           for index, step in enumerate(steps)]
                failure_actions.update(action['tool'] for action in actions)
                details.append({'panel': panel, 'arm': arm, 'task_id': row['task_id'], 'cell': row['cell'],
                    'source_group': row['source_group'], 'status': row['status'], 'verdict': score['verdict'],
                    'price': score.get('price'), 'checked_offers': score.get('checked', []),
                    'native_strict_gold': score.get('native_strict_gold'), 'actions': actions,
                    'trace': str(trace.relative_to(evidence)), 'result': str(path.relative_to(evidence)),
                    'scope': 'saved grader verdict and public action sequence; no new Judge/relabel'})
            panel_rows[arm] = rows
            counts[panel + '/' + arm] = {'denominator': denominator,
                'correct': sum(row['score']['correct'] is True for row in rows.values()),
                'verdicts': dict(sorted(verdicts.items())), 'failure_action_counts': dict(failure_actions)}
        if set(panel_rows['sft']) != set(panel_rows['grpo']):
            raise ValueError('paired task IDs differ')
    diagnostics = evidence / 'attempt-outputs/grpo20-20261128T043453-metadatafix/training_diagnostics.jsonl'
    events = [json.loads(line) for line in diagnostics.read_text(encoding='utf-8').splitlines() if line.strip()]
    exposure = defaultdict(Counter)
    filter_counts = defaultdict(Counter)
    provisional = set()
    trained = set()
    for event in events:
        if event['event'] not in {'generation_batch', 'optimizer_step'}:
            continue
        groups = defaultdict(list)
        for rollout in event['rollouts']:
            groups[rollout['uid']].append(rollout)
        for uid, rollouts in groups.items():
            if len(rollouts) != 4:
                raise ValueError('partial real rollout group')
            contract = rollouts[0].get('task_contract')
            kind = 'recovery' if contract else 'ordinary'
            cell = contract['case_id'].rsplit('/', 1)[-1] if contract else 'native'
            exposure[event['event']][kind + '/groups'] += 1
            exposure[event['event']][kind + '/rollouts'] += len(rollouts)
            exposure[event['event']][kind + '/' + cell] += 1
            if event['event'] == 'optimizer_step':
                trained.add(uid)
        if event['event'] == 'generation_batch':
            for group in event['groups']:
                contract = groups[group['uid']][0].get('task_contract')
                kind = 'recovery' if contract else 'ordinary'
                reason = group['drop_reason'] or ('provisionally_accepted' if group['accepted'] else 'quota_or_batch_overflow')
                filter_counts[kind][reason] += 1
                if group['kept']:
                    filter_counts[kind]['reward_varying_eligible'] += 1
                if group['accepted']:
                    provisional.add(group['uid'])
    if len(trained) != 40 or len([e for e in events if e['event'] == 'optimizer_step']) != 20:
        raise ValueError('not the verified 20-update real pilot')
    fingerprints[str(diagnostics.relative_to(evidence))] = sha(diagnostics)
    return {'schema': 'real-pilot-failure-analysis-v1', 'status': 'SAVED_EVIDENCE_ANALYZED_NO_NEW_MODEL_RUN',
            'counts': counts, 'failures': details, 'exposure': {k: dict(v) for k, v in exposure.items()},
            'filter_counts': {k: dict(v) for k, v in filter_counts.items()},
            'provisionally_accepted_groups': len(provisional),
            'provisional_groups_not_optimized': len(provisional - trained),
            'optimized_groups': len(trained), 'input_sha256': fingerprints,
            'boundaries': ['no reward, grader, denominator or task changed',
                           'observational failure analysis; no causal claim',
                           'development tasks already observed; not held-out Final200']}


def write(output, result):
    output.mkdir(parents=True, exist_ok=False)
    (output / 'analysis.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    with (output / 'failures.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['panel', 'arm', 'task_id', 'cell', 'verdict', 'price', 'trace'])
        writer.writeheader()
        writer.writerows({key: row[key] for key in writer.fieldnames} for row in result['failures'])
    paragraphs = ['# 已保存真实轨迹的本地失败分析', '', '只分析已保存的192次执行，不重新推理、训练、打分或删除失败。', '',
        '| 面板/模型 | 正确/固定分母 | 原判分器结果 |', '|---|---:|---|']
    for name, count in result['counts'].items():
        paragraphs.append(f"| {name} | {count['correct']}/{count['denominator']} | {json.dumps(count['verdicts'], ensure_ascii=False)} |")
    paragraphs += ['', '训练生成了普通130组、恢复12组；奖励过滤后普通44组、恢复4组合格。暂存接受46组，最终只有40组进入优化，6组因窗口跳过被丢弃；恢复题暂存4组，最终训练2组。**暂存接受不是实际优化。**', '',
        '恢复首页主要是neither弃购失败：看到价格仍超预算买、切到未授权规格、未核验实际价就买。switch 11/12已较高；未知实际价格和上下文超限是不同故障，采样配额不保证能解决。checkout单独统计，不能与首页合并。', '',
        '下一项干预固定为：同一1129条池，普通/恢复均衡提案；保持原奖励差异及有效性过滤；每个真正更新保留普通1组＋恢复1组，每组4条。未满足配额就按原窗口跳过，不从普通组借配额、不制造差异、不跨权重重放旧轨迹。', '',
        '该采样实验同时改变提案分布和过滤后接纳规则，不能把两者收益分别归因；先验证机制与成本，再观察模型结果。池中恢复11.7%不等于实际有效曝光。', '',
        '逐条动作、结果/trace路径和输入SHA均在analysis.json；CSV保留所有失败，needs_review也不算成功。']
    (output / 'REPORT.md').write_text('\n'.join(paragraphs) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=DEFAULT)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.evidence)
    write(args.output, result)
    print(json.dumps({'status': result['status'], 'failure_records': len(result['failures']),
                      'optimized_groups': result['optimized_groups'], 'output': str(args.output)}))
