"""Assemble saved local audit receipts; no remote access or training entry."""
from pathlib import Path
import csv
import hashlib
import json
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
OUT = HERE / 'checks/signal-audit-local-20261129'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    audit = json.loads((OUT/'native-certified/audit.json').read_text(encoding='utf-8'))
    capacity = json.loads((OUT/'recorded-policy-capacity.json').read_text(encoding='utf-8'))
    lock = json.loads((HERE/'ready-wait-v8/ablation-lock.json').read_text(encoding='utf-8'))
    suite = ET.parse(OUT/'junit-final.xml').getroot().find('testsuite')
    tests = {key: int(suite.attrib[key]) for key in ('tests', 'failures', 'errors', 'skipped')}
    assert tests['tests'] >= 69 and not any(tests[k] for k in ('failures','errors','skipped'))
    assert audit['task_bindings_checked'] == 997 and len(audit['all_target_rollouts']) == 16
    for relative, expected in lock['reward_sources_sha256'].items():
        assert sha(HERE.parents[1]/relative) == expected
    for relative, expected in lock['learning_config_sha256'].items():
        assert sha(HERE.parents[1]/'upstream'/relative) == expected
    assert sha(HERE/'data/manifest.json') == lock['train_manifest_sha256']
    assert sha(HERE/'data/train.parquet') == lock['train_sha256']
    # Generic staging protocol differs from the frozen ChatV5 pilot protocol.
    # Bind this proposal to the real pilot's packaged protocol, never rebaseline.
    protocol = HERE/'ready-wait-v8/eval_workspace/experiments/grpo_recovery/evaluation/protocol.json'
    assert sha(protocol) == lock['evaluation_protocol_sha256']

    rows = []
    for cohort, data in audit['cohorts'].items():
        for family, counts in data['groups'].items():
            rows.append({'cohort':cohort, 'family':family,
                         **{k:counts.get(k,0) for k in ('generated_groups','eligible_groups',
                             'constant_reward','constant_all_purchase_success','sampling_invalid','optimized_groups')}})
    with (OUT/'signal-summary.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    details=[]
    for r in audit['unverifiable_rollouts']:
        details.append({'task_id':r['task_id'],'group_uid':r['uid'],'rollout_index':r['rollout_index'],
                        'cause':r['cause'],'saved_done':r['saved_done'],
                        'native_reward_type':r['saved_reward_type'],'sampling_invalid':r['saved_sampling_invalid'],
                        'native_price_method':(r['cpu_price_resolution'] or {}).get('method'),
                        'guard_rejections':r['guard_rejections'],'saved_error':r['saved_error']})
    with (OUT/'unverifiable-rollouts.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(details[0]));writer.writeheader();writer.writerows(details)

    plan = {
        'schema':'signal-admission-correction-proposal-v1','status':'CPU_TESTED_CANDIDATE_NOT_SDK_INTEGRATED',
        'recommendation':'family-preferred nonblocking admission + continued balanced proposals',
        'parent_plan_sha256':sha(HERE/'ready-wait-v8/plan.json'),
        'change_scope':'one proposal/admission sampling intervention; not a new reward or demonstrated RL gain',
        'proposal':{'family_balance':'one ordinary and one recovery candidate per batch',
                    'stop_filled_family_generation':False,'pool_changed':False,'seed':42},
        'admission':{'eligible':'unchanged finite valid nonconstant complete n=4 groups',
                     'group_count_per_update':2,'family_diversity':'prefer when available; do not require',
                     'ordinary_hard_minimum':0,'pending':'at most two groups, same committed policy only; never duplicate UID',
                     'on_optimizer_update':'clear pending before update and forbid reuse at the new policy version'},
        'budget_unchanged':{'smoke_updates':2,'smoke_candidate_batches':12,'pilot_updates':20,
                            'pilot_candidate_batches':120,'max_prompts_per_candidate_batch':2,'rollouts_per_prompt':4,
                            'smoke_rollout_upper_bound':96,'pilot_rollout_upper_bound':960,
                            'window_batches':3,'max_consecutive_skips':10,
                            'session_minutes':45,'trainer_minutes':25,'outer_minutes':30,
                            'note':'same upper bounds, not a claim of same/lower actual cost than V8 observed52 rollouts'},
        'frozen':{k:lock[k] for k in ('model','train_manifest_sha256','train_sha256','registry_sha256',
                                     'evaluation_protocol_sha256','learning_config_sha256','reward_sources_sha256')},
        'frozen_protocol_path':str(protocol.relative_to(HERE)),
        'generic_staging_protocol_is_not_the_baseline':True,
        'task_19581':{'status':'ANNOTATION_REVIEW_CANDIDATE_NOT_APPLIED',
                       'annotation':'常用12色60ml【绘画入门+收纳盒】',
                       'stock_value':'常用12色60ml【绘画入门+收纳盒】;',
                       'stock_price':29,'frozen_native_outcome':'partial_alternative_purchase',
                       'action':'retain original data/reward; independently review a versioned training annotation patch',
                       'global_semicolon_normalization':False},
        'before_future_gpu':['integrate and test real SDK tensor/pending/update paths without reward changes',
                             'add bounded diagnostic termination provenance without changing reward or feeding private evidence to actor',
                             'freeze separate candidate config/manifest; do not reuse V8 success criteria for a changed sampler',
                             'recheck deployment/archive identity and unchanged hardware/storage/time gates'],
        'cannot_claim':['two updates from saved V8 stream','counterfactual recovery outputs or future optimizer success',
                        'ordinary ability protected by a quota or KL alone','new GPU performance or saved cost'],
        'gpu_training':'NOT_RUN','server_connection':'NOT_RUN','ready_to_open_gpu':False,
    }
    (OUT/'correction-proposal.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    table='\n'.join(f"| {r['cohort']} | {r['family']} | {r['generated_groups']} | {r['eligible_groups']} | {r['constant_reward']} | {r['sampling_invalid']} | {r['optimized_groups']} |" for r in rows)
    report=f'''# 训练信号与四组不可核验原因审计（2026-11-29）

结论：在当前小批次和固定预算下，不建议继续将“每步至少一个普通有效组”作为默认硬条件。改为“原有效性过滤不变，尽量混合两类，有信号的完整组可补满两组”，并继续均衡提案。该采样候选已完成 CPU 单测，尚未接入 SDK，不是新 GPU 上机包。本轮没有连接 AutoDL、加载模型、训练、改奖励或增加预算。

## 一、实际审计范围与结果

- 在本地原生 ShopSimulator 上重放四个来源任务全部16条已接受动作序列；13条已终止轨迹的数值奖励、类型、有效性与真实训练日志逐一一致，其余3条仍非终态。
- 997个普通训练任务 ID/指令与原生 goals 的绑定全部一致。这不是997个任务均可解或标签均正确的证明。
- 比对历史 GRPO20、V7、V8 三份真实训练日志；只读源文件并登记 SHA。不同权重和采样日程的观测不能作因果对照，不把重复曝光当独立任务。
- 本轮最终选定测试 **{tests['tests']} passed，0 failed，0 skipped**，其中新增审计/候选测试17项。未声称全仓库测试通过。

| 真实历史会话 | 类别 | 生成组 | 有效且有差异 | 同分组 | 不可用于采样组 | 实际优化组 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
{table}

V8普通12组中7组全购买成功且同分、4组包含无效成员、1组有效。全成功并不必然同分；这里是逐组查看实际奖励后的结论。原始20步曾优化38普通/2恢复组且开发指标未提升，说明需要改善恢复曝光；随后用1＋1硬配额又把有效信号供应绑定到了普通组。这两者应同时处理。

## 二、四个组不是四次同一种错误

组内 rollout_index 从0开始；6条异常成员使4个完整 n=4 组被过滤，不能只删异常成员后凑组。

| 来源任务 | 异常成员 | CPU与日志证据 | 判断 |
| --- | --- | --- | --- |
| 20206 | 0、3 | 购买Gold商品779642313554时未确定有效价格规格；原生 effective_price_axis_unselected，13个带价选项 | 两条真实终端价格不可核验；另两条模型轨迹正确选规格，488≤490并Gold成功，不是整题缺价 |
| 8653 | 2 | 三次 click_not_in_previous_observation 后 too_many_guard_rejections；已接受动作重放不终止 | 工具合法性失败；不是原生终端价格未知。同题另有134≤140的Gold轨迹 |
| 783 | 2 | 同样三次guard拒绝，已接受动作末尾仍浏览；未产生原生终端 | 工具合法性失败；同题另三条Gold成功，价格2998 |
| 19581 | 0、2 | 0购买替代商品821351421887未选价格规格，49个带价选项；2为 assistant_finished_without_environment_done | 分别为原生终端价格未知、父循环返回但未终止；缺少最终finish_reason/预算结束原因，不能断言模型主动提前结束 |

因此6条异常拆为 **3条原生价格不可核验＋2条guard耗尽＋1条非终态循环结束**。runtime 对无 reward-v3 终态的回退把后一类也标成 reward_unverifiable/infrastructure_invalid；顶层并无实际基础设施失败证据。这是诊断标签混合，不是放行这些轨迹的依据。当前 sampling_invalid 和整组过滤保持不动。

现有日志没有拒绝工具调用的原始参数及最终助手/父循环停止原因；只能重放已接受动作，不能补造缺失信息。下一版应在采样前记录分离的 native_reward_status、runtime_error、guard拒绝类别、父循环停止原因及token/turn剩余量；未知原因保留unknown，诊断字段不能反过来改奖励或泄露私有Gold给actor。

## 三、19581还存在独立标注问题

Gold商品896557873027需求为12色60ml带收纳盒、预算30。任务标注值是“常用12色60ml【绘画入门+收纳盒】”，库内唯一近匹配选项末尾多一个`;`，实际价格29。compile_reward_features留有 axis_not_found，未正确绑定这项规格。

用库存中的精确带分号选项执行合法CPU购买后，冻结原生判分仍是 **partial_alternative_purchase**，不是Gold；默认最低价候选为6色23元，更不能当作满足12色需求的见证。这个匹配缺陷与上述替代商品未选规格是两个问题。

处理方案：单列可复核的训练标注修订候选，保留旧标注、库存值、价格、源码SHA与原生partial结果；本轮不应用修订、不删任务、不全局去分号、不改Final/dev协议。只有以后独立审查并版本化训练数据/标注，才能将其作为另一项数据修正；不能混入本次采样消融。

## 四、建议的修正协议

1. **恢复普通/恢复均衡候选生成**，不再因已有一个恢复待配对组而停止生成所有恢复题。同一1129题池、同seed；每候选批最多2个prompt，每prompt四条。
2. **有效信号优先接纳**：继续原有限、有效、非恒定奖励和完整 n=4 过滤；一批实际优化仍需2组/8条。两类均有可用组时优先1＋1，只有一类有信号时允许2＋0或0＋2，不制造同分组的方差，不把未知奖励改成负例。
3. 待配对最多2组，只在相同已提交权重版本内保留；组UID去重、更新前清空，禁止跨版本重放。固定3批检查/连续10次无更新限制保留。日志分别记录候选、实际生成、合格、暂存、丢弃、实际优化；不能以生成批数或梯度调用数冒充optimizer step。
4. **预算不变**：两步smoke最多12候选批/96条rollout，20步pilot最多120批/960条；45分钟会话、25分钟trainer、30分钟外层，以及真实2步/保存/备份票据门槛均保留。这是上限不变；恢复均衡提案可能比V8实际52条多生成，不能宣称实际耗时/成本一定下降。
5. 普通旧题保留用冻结old24单独监控；恢复首页36、checkout36分别统计，失败与缺失分母不变；保持SFT起点、lr/KL、奖励、观察、工具、模型及数据哈希、评测ChatV5不变。KL或混合提案都不构成旧能力不下降的保证。
6. 以上提案/接纳共同作为一项采样策略修正，不能把两个变化分别归因，更不是新算法已获提升。下一次真实小试仍可能信号不足，届时如实停止，不增加预算。

协议来源检查还确认：工作区通用 `evaluation/protocol.json` 是不同的暂存协议（SHA 1cc113…）；已真实评测并冻结的ChatV5协议位于V8包 `eval_workspace/experiments/grpo_recovery/evaluation/protocol.json`（SHA 1e43f3…）。本方案绑定后者，没有覆盖任何文件；下一版打包必须显式复用冻结协议，不可误复制通用暂存文件后声称对照一致。

## 五、回放能证明与不能证明的事

按**记录时的相同权重版本**统计可组成批次的静态容量，硬配额=min(普通有效组,恢复有效组)，非阻塞=floor(两类有效组总数/2)。V7后段有1普通＋3恢复，容量为1对2；这说明硬门槛会闲置可用完整组，不是执行第二次更新后的反事实收益预测。

V8总共只有1普通＋1恢复有效组，两种规则容量均为1；被跳过的11个恢复提案没有真实生成结果，保持未知。**不能把V8日志重新拼成“两步通过”，也不能合并不同policy版本的组。** 全局普通池饱和程度、未来有效组率、梯度/收益和成本均未由本地审计测出。

## 六、代码、命令与产物

- `../../audit_training_signal.py`：三会话只读审计、997绑定核对、原生CPU重放、价格/标注取证。
- `../../audit_signal_capacity.py`：按记录policy版本复核原过滤器与静态完整批容量。
- `../../signal_admission.py`：非阻塞接纳的纯CPU候选，**未接入veRL SDK**。
- `../../test_signal_audit.py`：新增17项，覆盖原因拆分、13条数值一致、分号仍判partial、整组过滤、不制造方差、类别优先、同policy/UID/分区保护及V8只有一批。
- `../../run_delivery_checks.py`：隔离真实repo的tests/scripts命名空间，避免模拟器scripts包遮蔽CLI；不改训练代码。
- `native-certified/audit.json`、`native-certified.log`：本轮最终真实CPU模拟环境证据。
- `signal-summary.csv`、`unverifiable-rollouts.csv`：分会话统计和6条异常逐条清单。
- `recorded-policy-capacity.json`、`correction-proposal.json`、`ACCEPTANCE.json`：容量、修正协议与SHA验收。
- `tests-certified-final.log`、`junit-final.xml`：最终69项通过记录。

在workspace根目录执行（PowerShell）：

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
# audit输出目录必须新建；第一次已用native-certified，复跑请换新名。
experiments/buy_switch_abstain_cpu/.venv/Scripts/python.exe experiments/grpo_recovery/audit_training_signal.py --output experiments/grpo_recovery/checks/signal-audit-local-20261129/replay-new
```

容量重算命令为：

```powershell
python -c "import sys,runpy;sys.path[:0]=['upstream/src','experiments/grpo_recovery'];runpy.run_path('experiments/grpo_recovery/audit_signal_capacity.py',run_name='__main__')"
$env:TEMP=(Resolve-Path experiments/grpo_recovery/checks/signal-audit-local-20261129/tmp).Path
$env:TMP=$env:TEMP
python experiments/grpo_recovery/run_delivery_checks.py experiments/grpo_recovery/test_signal_audit.py upstream/tests/test_verl_dynamic_sampling.py upstream/tests/test_approved_tasks.py -q --basetemp=experiments/grpo_recovery/.pytest-signal-final --junitxml=experiments/grpo_recovery/checks/signal-audit-local-20261129/junit-final.xml
python experiments/grpo_recovery/write_signal_audit_report.py
```

初次本地默认Python缺gym、GBK读取失败及“误以为四题都有Gold见证”的断言失败日志均保留；最后一项促成19581真实标注缺陷定位，没有伪造成功。测试初跑遇Windows临时目录ACL/沙箱asyncio回环限制，随后使用workspace临时目录及已批准本机CPU执行；还修正测试导入中模拟器scripts包遮蔽repo脚本的问题。69项通过是上述修正后的选定回归，无删断言或跳过失败。

## 七、下一步与当前停点

本轮目标“有证据的原因审计＋修正方案＋回归测试”已完成。**现在继续保持GPU关闭**；接下来在本地将候选接入真实SDK待配对/张量对齐/更新清空流程，补充诊断来源字段，冻结新配置和部署包后，再单独通知是否具备上机条件。当前没有新训练包，没有新两步验收、检查点备份、20步pilot或新模型评测。
'''
    (OUT/'REPORT.md').write_text(report,encoding='utf-8')
    receipt={'status':'LOCAL_SIGNAL_AUDIT_AND_CPU_CANDIDATE_COMPLETE','tests':tests,
             'new_test_cases':17,'native_accepted_action_replays':16,'matching_terminal_rewards':13,
             'ordinary_task_bindings':997,'cause_counts':audit['cause_counts'],
             'gpu_training':'NOT_RUN','remote_access':'NOT_RUN','reward_changed':False,
             'budget_changed':False,'training_data_changed':False,'sdk_integrated':False,
             'ready_to_open_gpu':False,'inputs_sha256':audit['inputs_sha256'],
             'source_sha256':audit['source_sha256'],
             'artifacts_sha256':{str(p.relative_to(OUT)):sha(p) for p in (
                 OUT/'native-certified/audit.json',OUT/'recorded-policy-capacity.json',
                 OUT/'correction-proposal.json',OUT/'signal-summary.csv',OUT/'unverifiable-rollouts.csv',
                 OUT/'junit-final.xml',OUT/'tests-certified-final.log',OUT/'REPORT.md')},
             'local_code_sha256':{p.name:sha(p) for p in [HERE/name for name in (
                 'audit_training_signal.py','audit_signal_capacity.py','signal_admission.py',
                 'test_signal_audit.py','run_delivery_checks.py','write_signal_audit_report.py')]}}
    (OUT/'ACCEPTANCE.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':receipt['status'],'tests':tests,'ready_to_open_gpu':False}))


if __name__=='__main__':
    main()
