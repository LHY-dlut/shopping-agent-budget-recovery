"""Read existing local evidence; create a separate, model-free handoff package.

Never imports model engines, connects to a server, changes source evidence,
merges checkpoints, or starts training. All charts use recorded measurements.
"""
from __future__ import annotations
import csv
import gzip
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / '项目交付'
GRPO = 'experiments/grpo_recovery'
MIX = 'experiments/recovery_mix'
REAL = GRPO + '/checks/gpu3h-20261128-28260/evidence/session/evaluation-chat-v5'
AUDIT = GRPO + '/checks/signal-audit-local-20261129'
REV = '15852e8c16360a2fea060d615a32b45270f8a8fc'
INPUTS = {}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def source(relative):
    p = ROOT / relative
    assert p.is_file(), relative
    INPUTS[relative] = {'sha256': digest(p), 'bytes': p.stat().st_size}
    return p


def read(relative):
    return json.loads(source(relative).read_text(encoding='utf-8'))


def write(relative, text):
    p = OUT / relative
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text.rstrip()+'\n', encoding='utf-8')


def table(relative, rows):
    assert rows
    p = OUT / relative
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def snapshots():
    """Small authoritative JSON snapshots; full originals remain at source paths."""
    names = {
        'sft-fresh-checkout':MIX+'/outputs/mix-20261125-1856/fresh/summary.json',
        'sft-observed66-checkout':MIX+'/outputs/mix-20261125-1856/observed66/summary.json',
        'chatv5-paired':REAL+'/summary.json',
        'signal-audit':AUDIT+'/native-certified/audit.json',
        'signal-capacity':AUDIT+'/recorded-policy-capacity.json',
        'signal-candidate':AUDIT+'/correction-proposal.json',
        'signal-test-acceptance':AUDIT+'/ACCEPTANCE.json',
        'grpo-data-manifest':GRPO+'/data/manifest.json',
        'sft-data-manifest':MIX+'/data/manifest.json',
        'chatv5-protocol':GRPO+'/evaluation/protocol-v5.json',
    }
    for name, relative in names.items():
        write(f'04_核心结果表/evidence/{name}.json', json.dumps(read(relative),ensure_ascii=False,indent=2))
    rows=[]
    for panel, item in read(REAL+'/summary.json')['panels'].items():
        for arm, stats in item['arms'].items():
            a=stats['all']
            assert a['coverage_complete'] and a['complete_results']==a['denominator']
            rows.append({'experiment':'GRPO20_ChatV5','panel':panel,'start':item['start'],'arm':arm,
                         'denominator':a['denominator'],'correct':a['correct'],
                         'percent':round(100*a['correct']/a['denominator'],2),
                         'native_strict_gold':a['native_strict_gold'],'overspend':a['executed_overspend'],
                         'protocol_id':item['protocol_id'],'source':REAL+'/summary.json'})
    table('04_核心结果表/grpo20-paired.csv',rows)
    rows=[]
    for cohort, n in [('fresh',36),('observed66',66)]:
        s=read(MIX+f'/outputs/mix-20261125-1856/{cohort}/summary.json')
        for arm in ('parent','control','paired'):
            for cell, a in s['panels']['checkout'][arm].items():
                assert a['finished']==a['frozen']
                rows.append({'experiment':'SFT_mix_20261125','cohort':cohort,'start':'checkout',
                             'arm':arm,'cell':cell,'correct':a['correct'],'denominator':a['frozen'],
                             'overspend':a['executed_overspend'],'protocol_id':s['protocol_id']})
    table('04_核心结果表/sft-mix-by-cell.csv',rows)
    shutil.copyfile(source(AUDIT+'/signal-summary.csv'),OUT/'04_核心结果表/signal-summary.csv')
    shutil.copyfile(source(AUDIT+'/unverifiable-rollouts.csv'),OUT/'04_核心结果表/unverifiable-rollouts.csv')


def ledgers():
    stages=[
        ('2026-10-28','ask-or-act','CPU原型','24来源/168派生条件','无模型','Context168/168；不继续该封闭设定训练','CPU_VERIFIED','experiments/ask_or_act_cpu/README.md'),
        ('2026-11-19','buy-switch-abstain','CPU规则','20来源/100条件','无模型','主规则86/100；仍有错买错弃','CPU_VERIFIED','experiments/buy_switch_abstain_cpu/REPORT.md'),
        ('2026-11-19','initial-gpu','推理/LoRA两步','短诊断','Qwen3.5-2B','首次真实GPU链路验收','GPU_SMOKE_VERIFIED','outputs/audit/autodl-gpu/accept-20261119-2129-87092c82'),
        ('2026-11-20','base-rules','首页开发评测','24题/12来源','Base/规则','Base0/24；主规则14/24','REAL_EVALUATED','experiments/base_rule_pairs/checks/c39-20261120-1825/REPORT.md'),
        ('2026-11-20','sft-standard-focused','两组SFT48更新+首页评测','每组96训练样本；开发24','Base独立挂LoRA','常规20/24；重采样17/24；Prompt Base0/24','TRAINED_AND_EVALUATED','experiments/continuous_sft/checks/a98-20261120-1935/REPORT.md'),
        ('2026-11-21','budget-paired','两组追加SFT36更新+checkout','72训练轨迹/组；开发66','常规SFT父模型','宽预算36/66；预算配对37/66；规则66/66；旧24下降','TRAINED_AND_EVALUATED','experiments/budget_recovery/checks/a98-20261121-2137/REPORT.md'),
        ('2026-11-25','sft-mixed-mask','两组混合SFT72更新+评测','144样本/组；新36/已观察66/旧24','常规SFT父模型','新checkout12→26/29；旧首页20→19/16','TRAINED_AND_EVALUATED',MIX+'/checks/mix-20261125-1856/REPORT.md'),
        ('2026-11-26','grpo-initial-smoke','真实GRPO两步','两步工程验收','全assistant混合SFT','两次更新及便携LoRA备份；非能力评测','GPU_SMOKE_VERIFIED',GRPO+'/checks/gpu-20261126-2108/REPORT.md'),
        ('2026-11-28','grpo20-metadata-v6','真实20更新+ChatV5配对','1129训练池；每模型96次开发执行','全assistant混合SFT','三面板正确数均无净提升；实际加载568个LoRA张量','TRAINED_AND_EVALUATED_NO_GAIN',GRPO+'/checks/gpu3h-20261128-28260/REPORT.md'),
        ('2026-11-28','quota-v7','有界两步smoke','12候选批/24组/96轨迹','同一全assistant混合SFT','仅1次更新；等待组被丢弃','FAILED_ONE_UPDATE',GRPO+'/checks/staged-gpu-20261128-37499/REPORT.md'),
        ('2026-11-29','quota-v8','有界两步smoke','12候选批/13实际组/52轨迹','同一起点','仅1次更新；普通7同分/4无效/1有效','FAILED_ONE_UPDATE',GRPO+'/checks/staged-v8-gpu-20261129-37499/REPORT.md'),
        ('2026-11-29','signal-audit','本地原生CPU重放','997绑定/16轨迹/13终端','不加载模型','3价格未知+2guard+1非终态；69项测试通过','CPU_CANDIDATE_NOT_INTEGRATED',AUDIT+'/REPORT.md'),
    ]
    table('02_实验台账.csv',[dict(zip(('date','run','stage','data_scope','model_start','result','status','evidence'),r)) for r in stages])
    datasets=[
        ('catalog','upstream/environments/ShopSimulator/shop_env/data/fine_items_eval_train_all.json.gz','原始商品库','23421商品','共享环境事实；不等于训练样本','原始保留'),
        ('sft_mixed',MIX+'/data/manifest.json','混合SFT清单','每组144样本=72普通+72恢复','同输入不同监督位置；来源隔离','本地清单可核验'),
        ('grpo_manifest',GRPO+'/data/manifest.json','GRPO混合池','997普通+132恢复=1129唯一任务','与开发/Final隔离；原1000/旧998不改','本地可核验'),
        ('grpo_train',GRPO+'/data/train.parquet','GRPO训练数据','1129','train','本地可核验'),
        ('grpo_validation',GRPO+'/data/validation.parquet','恢复开发','36','validation；不是Final200','本地可核验'),
        ('chatv5',GRPO+'/evaluation/protocol-v5.json','冻结评测协议','old24-home / recovery36-home / recovery36-checkout','每模型96次；仅60个唯一任务ID；首页与checkout不合并','正式比较使用此版本'),
        ('final200','upstream/data/evaluation/tasks.jsonl','正式冻结Final-200','200','不得用于构造训练/调参','本人的Final评测NOT_RUN'),
        ('source_comments','项目完整背景与最新进展_含评论区与作者复盘_给Claude_2026-11-16.md','历史背景与评论','52条主评论及作者复盘等历史材料','外部观点/作者结果不作本人实测','原文原地保留；不默认公开全文'),
    ]
    rows=[]
    for name,p,kind,count,scope,status in datasets:
        x=source(p);rows.append({'id':name,'kind':kind,'scope':count,'split_and_limit':scope,'path':p,'bytes':x.stat().st_size,'sha256':digest(x),'backup_status':status})
    table('03_数据清单.csv',rows)
    archives=[
        ('初始LoRA两步','outputs/audit/autodl-gpu/accept-20261119-2129-87092c82/verified-adapter.tar.gz'),
        ('常规SFT','experiments/continuous_sft/checks/a98-20261120-1935/standard/standard.adapter.tar.gz'),
        ('行为重采样SFT','experiments/continuous_sft/checks/a98-20261120-1935/focused/focused.adapter.tar.gz'),
        ('宽预算SFT','experiments/budget_recovery/checks/a98-20261121-2137/control/control.adapter.tar.gz'),
        ('预算配对SFT','experiments/budget_recovery/checks/a98-20261121-2137/paired/paired.adapter.tar.gz'),
        ('混合SFT全assistant',MIX+'/checks/mix-20261125-1856/control/control.adapter.tar.gz'),
        ('混合SFT决策mask',MIX+'/checks/mix-20261125-1856/paired/paired.adapter.tar.gz'),
        ('初始GRPO两步',GRPO+'/checks/gpu-20261126-2108/grpo-smoke-two-updates.adapter.tar.gz'),
        ('GRPO20',GRPO+'/checks/gpu3h-20261128-28260/grpo20.adapter.tar.gz'),
    ]
    rows=[]
    for name,p in archives:
        x=source(p);rows.append({'model':name,'artifact':'portable_adapter_archive','local_path':p,'remote_path':'见对应原始receipt/报告','bytes':x.stat().st_size,'sha256':digest(x),'local_status':'PRESENT_LOCAL_HASH_RECOMPUTED','verification_scope':'本轮重算本地归档SHA；不代表完整训练状态恢复','remote_status':'NOT_RECHECKED_THIS_TURN','full_state_backup':False})
    for name,p,sha,size in [
        ('当前SFT合并基座','outputs/pilots/budget-recovery/mix-20261125-1856/control/merged/model.safetensors','f10d85456bc92256211778351fd1b9b4e3ccd054883797c7327ee9618b759262',4426558864),
        ('完整GRPO20检查点','outputs/pilots/grpo-recovery/grpo20-20261128T043453-metadatafix/global_step_20','',11188860265)]:
        rows.append({'model':name,'artifact':'remote_only_model_or_full_checkpoint','local_path':'NOT_FULLY_BACKED_UP','remote_path':'/root/autodl-tmp/shopping-agent/'+p,'bytes':size,'sha256':sha,'local_status':'NO_COMPLETE_LOCAL_COPY','verification_scope':'最后远端盘点证据；非本轮实时检查','remote_status':'LAST_VERIFIED_RETAINED_NOT_RECHECKED','full_state_backup':False})
    table('03_模型与备份清单.csv',rows)


def traces():
    public={json.loads(line)['id']:json.loads(line)['text'] for line in source(MIX+'/data/fresh.public.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()}
    folder=ROOT/REAL/'recovery36-home/sft'
    candidates=[(p,json.loads(p.read_text(encoding='utf-8'))) for p in sorted(folder.glob('*.json'))]
    specs=[('01_预算内购买','within','verified_purchase',None),('02_跨商品换购','switch','verified_purchase','cross_product'),
           ('03_核价后弃购','neither','verified_abstain',None),('04_超预算错误购买','neither','over_budget_purchase',None),
           ('05_价格未知仍购买','within','unknown_purchase_price',None),('06_上下文上限','neither','context_limit',None)]
    index=[]
    for name,cell,verdict,route in specs:
        p,r=next((p,r) for p,r in candidates if r['cell']==cell and r['score']['verdict']==verdict and (route is None or r['route']==route))
        assert not r['synthetic']
        t=p.with_name(p.stem+'.trace.json.gz');source(str(p.relative_to(ROOT)).replace('\\','/'));source(str(t.relative_to(ROOT)).replace('\\','/'))
        assert digest(t)==r['trace_sha256']
        trace=json.loads(gzip.decompress(t.read_bytes()));assert not trace['synthetic']
        turns=[]
        for i,step in enumerate(trace['steps'],1):
            obs=step.get('observation') or {}
            if isinstance(obs,dict):
                # Exact selected public state fields; no invented reasoning.
                selected={k:obs[k] for k in ('page_type','selected_price','selected_options','actions','reward_type','done','termination_reason') if k in obs}
            else:selected=str(obs)[:800]
            turns.append({'step':i,'tool':step.get('tool'),'args':step.get('args'), 'public_observation_excerpt':selected})
        item={'kind':'RECORDED_MODEL_TRACE_EXCERPT_NOT_NEW_EXECUTION','task_id':r['task_id'],'arm':'sft',
              'panel':r['panel'],'start':'home','cell':cell,'route':r['route'],'instruction':public[r['task_id']],
              'score':r['score'],'protocol_id':r['protocol_id'],'model_id':r['model_identity']['id'],
              'synthetic':False,'source_result':str(p.relative_to(ROOT)).replace('\\','/'),
              'source_trace':str(t.relative_to(ROOT)).replace('\\','/'),'source_trace_sha256':digest(t),
              'terminal':trace['terminal'],'steps':turns,
              'excerpt_scope':'保留全部已接受动作及部分公开观察字段；非完整原始轨迹，不添加思维过程'}
        write(f'06_典型轨迹/{name}.json',json.dumps(item,ensure_ascii=False,indent=2))
        lines=[f'# {name}',f"真实SFT开发轨迹；task_id={r['task_id']}；起点=首页；结果={verdict}。",
               '这是一条按行为类型选取的展示案例，不代表整体频率。完整原始轨迹保持原地不变。',
               '## 用户需求',public[r['task_id']],'## 已接受的工具动作','| 步 | 工具 | 原参数 | 公开状态摘录 |','| --- | --- | --- | --- |']
        for step in turns:
            cells=[str(step['step']),step['tool'],json.dumps(step['args'],ensure_ascii=False),json.dumps(step['public_observation_excerpt'],ensure_ascii=False)]
            lines.append('| '+' | '.join(v.replace('|','\\|').replace('\n',' ') for v in cells)+' |')
        lines += ['## 结果与来源','```json',json.dumps(item['score'],ensure_ascii=False,indent=2),'```',
                  f"协议：`{r['protocol_id']}`。压缩原轨迹SHA：`{digest(t)}`。",f"原文件：`{item['source_trace']}`。",f'[结构化摘录]({name}.json)']
        markdown='\n\n'.join(lines[:5])+'\n\n'+'\n'.join(lines[5:])
        markdown=markdown.replace('## 已接受的工具动作\n|','## 已接受的工具动作\n\n|')
        markdown=markdown.replace('\n## 结果与来源\n```json','\n\n## 结果与来源\n\n```json')
        write(f'06_典型轨迹/{name}.md',markdown)
        index.append({'title':name,'task_id':r['task_id'],'model':'SFT','panel':r['panel'],'verdict':verdict,'trace_sha256':digest(t),'markdown':name+'.md'})
    table('06_典型轨迹/index.csv',index)
    write('06_典型轨迹/README.md','# 真实轨迹案例\n\n'+ '\n'.join(f"- [{r['title']}]({r['markdown']})：{r['verdict']}" for r in index)+'\n\n展示六种行为，不作代表性抽样推断。另见奖励不可核验逐条清单与四组原生CPU重放证据。')


def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import font_manager
    font=next((p for p in ('C:/Windows/Fonts/msyh.ttc','C:/Windows/Fonts/simhei.ttf') if Path(p).exists()),None)
    if font:
        font_manager.fontManager.addfont(font);plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'figure.dpi':130,'savefig.dpi':180})
    colors=['#64748b','#087e8b','#e08033']; paths=[]
    def save(fig,name):
        directory=OUT/'05_图表';directory.mkdir(exist_ok=True)
        fig.tight_layout();fig.savefig(directory/(name+'.png'),bbox_inches='tight');fig.savefig(directory/(name+'.svg'),bbox_inches='tight');plt.close(fig);paths.append(name)
    summary=read(MIX+'/outputs/mix-20261125-1856/fresh/summary.json')
    arms=['parent','control','paired']; labels=['常规SFT父模型','全assistant混合','决策mask混合']
    vals=[summary['panels']['checkout'][a]['all']['correct'] for a in arms]
    old=[read(MIX+f'/outputs/mix-20261125-1856/regression24/{a}-summary.json')['verified'] for a in arms]
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,v,n,title in zip(axes,[vals,old],[36,24],['新来源恢复任务：结算页起点','旧任务回归：首页起点']):
        bars=ax.bar(labels,[100*x/n for x in v],color=colors,width=.6);ax.set_ylim(0,110);ax.set_ylabel('核验合格率（%）');ax.set_title(title)
        ax.bar_label(bars,labels=[f'{x}/{n}' for x in v],padding=4)
    fig.suptitle('混合SFT：恢复能力与旧能力的取舍（单训练seed）',y=1.04);save(fig,'01_SFT恢复与旧能力取舍')
    s=read(REAL+'/summary.json');fig,ax=plt.subplots(figsize=(10,4));x=np.arange(3)
    for i,arm in enumerate(('sft','grpo')):
        panels=list(s['panels'].values());v=[p['arms'][arm]['all']['correct'] for p in panels];n=[p['arms'][arm]['all']['denominator'] for p in panels]
        bars=ax.bar(x+(i-.5)*.3,[100*a/b for a,b in zip(v,n)],.3,color=colors[i+1],label=arm.upper());ax.bar_label(bars,labels=[f'{a}/{b}' for a,b in zip(v,n)],padding=3)
    ax.set_xticks(x,['旧24·首页','恢复36·首页','恢复36·结算页']);ax.set_ylim(0,110);ax.set_ylabel('合同核验合格率（%）');ax.set_title('固定ChatV5：20步GRPO未提高正确率');ax.legend();save(fig,'02_GRPO20固定协议配对')
    a=read(AUDIT+'/native-certified/audit.json');fig,ax=plt.subplots(figsize=(11,4));labels=[];counts=[]
    for cohort,rec in a['cohorts'].items():
        for family in ('ordinary','recovery'):
            g=rec['groups'][family];labels.append(cohort+'\n'+family);counts.append([g.get(k,0) for k in ('eligible_groups','constant_reward','sampling_invalid')])
    bottom=np.zeros(len(labels));totals=np.array([sum(row) for row in counts])
    for i,label in enumerate(('有效且有奖励差异','同分，无组内信号','无效成员导致整组过滤')):
        v=np.array([r[i] for r in counts]);height=100*v/totals
        bars=ax.bar(labels,height,bottom=bottom,color=[colors[1],colors[0],'#c85151'][i],label=label)
        ax.bar_label(bars,labels=[str(n) if n else '' for n in v],label_type='center',color='white');bottom+=height
    for i,n in enumerate(totals):ax.text(i,102,f'总组数={n}',ha='center',fontsize=9)
    ax.set_ylim(0,132);ax.set_ylabel('该类别实际生成组的构成（%；柱内为组数）');ax.set_title('训练信号审计：不同权重/日程的历史观测，不是因果比较');ax.legend(fontsize=8,loc='upper center',ncol=3);save(fig,'03_训练有效信号构成')
    fig,ax=plt.subplots(figsize=(10,4));xx=np.arange(3)
    for i,arm in enumerate(arms):
        v=[summary['panels']['checkout'][arm][cell]['correct'] for cell in ('within','switch','neither')]
        bars=ax.bar(xx+(i-1)*.24,v,.24,color=colors[i],label=['父模型','全assistant','决策mask'][i]);ax.bar_label(bars,padding=3)
    ax.set_xticks(xx,['预算内买','换购','核价后弃购']);ax.set_ylim(0,15);ax.set_ylabel('合格数 / 每条件12题');ax.set_title('新来源36题分层：结算页继续执行');ax.legend();save(fig,'04_买换弃分层')
    fig,ax=plt.subplots(figsize=(10,4))
    for i,arm in enumerate(('control','paired')):
        t=read(MIX+f'/checks/mix-20261125-1856/{arm}/train_summary.json');logs=[l for l in t['log_history'] if 'grad_norm' in l]
        ax.plot([l['step'] for l in logs],[l['grad_norm'] for l in logs],color=colors[i+1],label=['全assistant','决策mask'][i])
    ax.set_xlabel('真实训练更新步');ax.set_ylabel('记录的梯度范数');ax.set_title('混合SFT梯度记录：证明发生更新，不代表能力提升');ax.legend();save(fig,'05_SFT梯度记录')
    fig,ax=plt.subplots(figsize=(10,4));device_rows=[]
    for label,p,c in [('GRPO20',GRPO+'/checks/gpu3h-20261128-28260/evidence/session/retry-metadata-v6/device.jsonl',colors[1]),('V8失败smoke',GRPO+'/checks/staged-v8-gpu-20261129-37499/evidence/session/smoke/device.jsonl',colors[2])]:
        records=[json.loads(l) for l in source(p).read_text(encoding='utf-8').splitlines() if l.strip()];start=records[0]['unix_time'];xs=[];ys=[]
        for row in records:
            match=re.search(r',\s*(\d+) MiB,\s*(\d+) MiB',row.get('device',''))
            if match:
                sec=row['unix_time']-start;used=int(match.group(1));xs.append(sec/60);ys.append(used/1024);device_rows.append({'run':label,'seconds_since_sampling_start':sec,'used_MiB':used,'scope':'5s device samples; not instantaneous peak or PyTorch allocated'})
        assert xs
        ax.plot(xs,ys,label=label,color=c)
    table('04_核心结果表/gpu-device-samples.csv',device_rows)
    ax.set_xlabel('距各自采样开始的分钟数');ax.set_ylabel('设备显存采样占用（GiB）');ax.set_title('各自会话的5秒设备采样：不是精确峰值，不含全部历史开销');ax.legend();save(fig,'06_GPU设备采样')
    write('05_图表/README.md','# 图表索引\n\n'+ '\n'.join(f'- [{name}]({name}.png) · [SVG]({name}.svg)' for name in paths)+'\n\n全部来自已有实测记录，无本轮模型执行。表格源数据在04目录，源码与输入SHA见归档验收。不同协议/起点、native strict-gold与合同正确率分别标注。')


def inventory():
    rows=[];excluded={'.git','.venv','.deps','.cache','__pycache__','.pytest_cache'}
    for base in ('experiments','outputs','upstream'):
        for p in sorted((ROOT/base).rglob('*')):
            if not p.is_file() or any(part in excluded or part.startswith('.pytest-') or part.startswith('.venv-') for part in p.parts):continue
            rel=p.relative_to(ROOT).as_posix();low=rel.lower()
            kind='source_or_record_unclassified'
            if 'fixture' in low or '/test_' in low:kind='FIXTURE_OR_TEST_NOT_REAL_RESULT'
            elif any(part.startswith(('ready','cpu-ready','eval-v')) for part in p.parts):kind='DEPLOYMENT_COPY_NOT_NEW_EXPERIMENT'
            elif 'trace' in p.name:kind='TRACE_FILE_REQUIRES_RUN_IDENTITY'
            elif '/checks/' in rel:kind='RECORDED_CHECK_REQUIRES_STATUS'
            elif '/data/' in rel:kind='DATA_OR_MANIFEST'
            if base=='upstream' and '/docs/images/' in rel:kind='UPSTREAM_REFERENCE_IMAGE_NOT_PERSONAL_RESULT'
            st=p.stat();rows.append({'path':rel,'bytes':st.st_size,'mtime_ns':st.st_mtime_ns,'extension':p.suffix,'classification':kind})
    table('本地文件索引.csv',rows)
    write('图片来源说明.md','''# 图片来源说明

本轮生成的6组PNG/SVG位于05_图表，依据本人已有实验JSON/日志生成，不是模型或浏览器截图。

上游docs/images已有4张图片（原地保留）：项目流程图、ShopSimulator图、Reward规则图、qwen3.8-27b-final200-clean-report.jpg。最后一张是上游成绩，不是本项目2B成绩，不写入本人结果图。

此前聊天截图和评论是背景材料，不代表所有原图片文件已落入项目目录。本次没有伪造网页/购买截图，也没有把fixture图片当真实运行。若后续需要额外截图，可在明确源路径后单独登记。
''')
    return rows


def documents():
    write('00_项目总览与接手说明.md','''# 预算约束下购物 Agent 的买、换、弃决策后训练

更新：2026-11-29（Asia/Shanghai）。这是本地项目的统一接手入口；原始源码、轨迹和证据均未搬动。当前可按“真实SFT与GRPO开发实验＋失败分析”展示，不写成最终200题或线上业务验收。

## 三分钟理解

Agent不只要调用工具，还要在预算不满足时改变已经形成的购买计划：继续买、换商品/规格，或核验后放弃。基于朋友开源项目与原生ShopSimulator，复用SFT、veRL GRPO和环境核心，新增预算配对任务、可执行见证、混合回放与决策位置mask对照、首页/结算页分开的评测，以及GRPO有效信号审计。

**主要证据**：新来源36道结算页恢复任务，父SFT12/36→全assistant混合26/36、决策mask29/36；同轮旧24道首页任务20/24→19/24、16/24，展示恢复收益与能力保留取舍。后续以全assistant为起点完成真实20次GRPO更新，冻结ChatV5三面板SFT/GRPO均为19/24、26/36、27/36，未观察到正确率提升。

26/36在不同阶段可能分别来自结算页与首页；相同数字不代表相同协议。合同正确率允许已认证替代购买，原生strict-gold另列。新36仅有12个来源组合，每来源三条件；模型×任务执行次数不是独立样本量。

## 当前状态

| 环节 | 状态 |
| --- | --- |
| 真实短推理、LoRA SFT、合并及重载 | 已完成，有日志和权重指纹 |
| 混合回放/决策mask对照 | 已训练与开发评测 |
| 原GRPO20小试、官方导出、实际LoRA加载 | 已完成；开发正确率无净提升 |
| V7/V8两步配额smoke | 均仅1次实际更新，验收失败 |
| 最新信号审计 | 997绑定、16原生CPU动作重放、13终端奖励核对；69项选定测试通过 |
| 非阻塞接纳候选 | 纯CPU实现/测试；未接入SDK，未形成新上机包 |
| Final-200、Judge、多seed、完整训练状态恢复 | NOT_RUN |
| AutoDL | 本轮不连接；最后留证为关机请求后SSH拒连，不等于实时账单核验 |

## 从哪里开始看

1. [全流程与结果](01_全流程与阶段结果.md)：项目为何从工具操作走到预算决策。
2. [实验台账](02_实验台账.csv)：包含成功、失败和CPU原型。
3. [数据清单](03_数据清单.csv)、[模型备份清单](03_模型与备份清单.csv)：数据分割、SHA和备份缺口。
4. [核心结果](04_核心结果表/README.md)、[六组图表](05_图表/README.md)、[六条真实轨迹](06_典型轨迹/README.md)。
5. [剩余工作](07_剩余工作与最终验收.md)、[贡献与面试](08_贡献与简历面试.md)。
6. [文件索引](本地文件索引.csv)、[归档验收](归档验收.json)：索引不是额外实验，不把fixture或部署副本计入结果。

## 接手红线

不重建环境；不覆盖服务器pyproject.toml/uv.lock；无卡2GB内存下不加载2B模型/引擎。不改变奖励或把unknown改负例来凑两步，不提高12/120批或45分钟等既有预算，不自动开始pilot。保留SFT基座、LoRA和历史完整检查点。已有fixture/mock只作软件测试。

完整GRPO检查点约11.19GB，最后核验仍在远端，尚未完整下载；本地LoRA不等于optimizer/scheduler/data进度备份。远端状态、空间与费用需要以后单独无卡核对，本轮不连接。

## 来源

基于[YYHDBL/shopping-grpo-longhorizon](https://github.com/YYHDBL/shopping-grpo-longhorizon)，初始基线449bba2；当前本地源码快照基于700fb7d并包含后续未提交修改。环境来自ShopSimulator，模型Qwen/Qwen3.5-2B固定revision见数据清单。上游结果、评论区观点与本项目实验分开。此前两份“给Claude”长文作为历史背景原地保留，以本入口和实际证据纠正过时状态。
''')
    write('01_全流程与阶段结果.md','''# 项目全流程与阶段结果

```mermaid
flowchart LR
 A[上游数据与ShopSimulator] --> B[来源隔离与可执行见证]
 B --> C[Base / Prompt / 强规则]
 C --> D[工具轨迹LoRA SFT]
 D --> E[预算反事实诊断]
 E --> F[买/换/弃示范与普通回放]
 F --> G[全assistant vs 决策mask]
 G --> H[GRPO20与实际LoRA重载]
 H --> I[冻结协议配对评测]
 I --> J[失败轨迹与有效训练信号审计]
```

## 1. 先验证是否值得训练

早期Ask-or-Act结构化原型中，Context规则168/168，未继续为它租GPU；这是有限候选/准确脚本用户下的负向选题结论。后来买、换、弃原生CPU试验在20来源100条件中，主规则86/100，明确了规格证据和错误弃购等缺口。

## 2. 工具操作能力与购买惯性

11月20日旧开发24题/12来源，Base0/24、Prompt Base0/24、主规则14/24、常规SFT20/24、重采样SFT17/24。每组SFT48次真实更新。Base失败多是非法工具动作或输出截断，不能只归结为搜索不到商品。

完整教师购买历史后只改变预算的诊断，常规SFT在18/20对条件中两次均买。这个受控前缀说明购买惯性，不代表自由任务九成订单都会违规。

## 3. 预算配对SFT与能力下降

11月21日checkout开发66题（22来源×三条件），父模型22/66；宽预算继续SFT36/66，预算配对37/66；配对组超预算购买29→7次，但仍无合格弃购、跨商品换购0/7，旧首页合格数下降。强恢复规则66/66保留作竞争对照，不能声称模型优于规则。

## 4. 补齐换购、弃购与混合回放

11月25日每组144样本=72普通回放+72恢复示范，输入与顺序相同、72次更新；仅恢复样本监督位置不同，causal-LM损失归一化不另改。

| 指标 | 父SFT | 全assistant | 决策mask |
| --- | ---: | ---: | ---: |
| 新来源checkout恢复 | 12/36 | 26/36 | 29/36 |
| 新来源超预算购买 | 24/36 | 4/36 | 0/36 |
| 已观察checkout开发 | 22/66 | 52/66 | 57/66 |
| 旧首页回归 | 20/24 | 19/24 | 16/24 |

两组训练约443.9秒/432.0秒，PyTorch峰值分配均约27.67GiB；当轮设备采样最高89379MiB，口径不同。选择全assistant作为GRPO起点，决策mask保留消融；恢复题收益不抵消旧题下降，需一起报告。新36仅12来源组合，单训练seed42。

## 5. 真实GRPO与无增益结果

1129任务池=997普通+132恢复。原GRPO20完成20次原生更新与独立AdamW测量、官方导出、568个LoRA张量实际加载。冻结ChatV5：

| 面板 | SFT合同合格 | GRPO合同合格 | 两模型原生strict-gold |
| --- | ---: | ---: | ---: |
| 旧24-首页 | 19/24 | 19/24 | 均18/24 |
| 恢复36-首页 | 26/36 | 26/36 | 均15/36 |
| 恢复36-checkout | 27/36 | 27/36 | 均17/36 |

每模型96次执行，共192次，不是192个独立任务。checkout有一题得一题失，净变化零；没有将失败重试挑结果。Judge为null/deterministic_only；不是Final-200。GRPO20实际更新38普通/2恢复组，恢复有效曝光稀疏。

## 6. 配额失败与本地修正候选

V7要求每次1普通+1恢复，在固定12候选批内仅更新一次；V8保留同权重待配对组并只补缺额，仍只更新一次。V8普通12组为7全对同分、4组含无效轨迹、1有效组；恢复仅实际生成1有效组。

四组16条原生CPU重放定位6异常：3未选价格轴的终端、2guard耗尽、1非终态退出且具体原因未记录。19581另有带分号库存规格与标注不匹配，原生仍判partial。本轮没有修奖励、改数据或凑组。

候选是继续均衡提案、优先两类但不强制普通组、仅收原本有效且有差异的完整n=4组、同policy有界等待。69项CPU测试通过；尚未接入真实SDK，V8现有流依然只够一次更新。预算与评测不变，不承诺下一轮提升。
''')
    write('04_核心结果表/README.md','''# 核心结果表与原始快照

- grpo20-paired.csv：冻结ChatV5三面板，SFT与GRPO逐面板比较；合同正确率与native strict-gold分列。
- sft-mix-by-cell.csv：11月25日混合SFT，新36/已观察66均为checkout；预算条件单列。
- signal-summary.csv / unverifiable-rollouts.csv：原20步、V7、V8信号构成及6条异常。
- gpu-device-samples.csv：已有5秒设备测量，时间轴各自归零。
- evidence/：只读来源的JSON快照，不含模型权重；不是新执行。

原始输入相对workspace路径与SHA见归档验收。快照保留历史字段：例如旧manifest的NOT_RUN是构建时状态，最新是否实测以实验台账对应run和真实训练记录为准。不要把缺失home面板的null写成0分，不合并首页与checkout。
''')
    write('07_剩余工作与最终验收.md','''# 剩余工作与最终验收

## 当前可以交付的范围

真实SFT/GRPO链路、预算买换弃数据与对照、mask/回放取舍、真实无增益和失败信号分析已可展示。没有必要等到GRPO正增益才整理项目。

## 收敛后的下一轮

1. 本地将非阻塞候选接入真实SDK张量/同policy等待/更新清空流程；增加拒绝工具与父循环停止原因的有界诊断。不改未知奖励，不混入19581标注修订。
2. 补回归、冻结新包和预算/奖励/模型/训练池/ChatV5哈希；尤其使用protocol-v5.json，不误用通用暂存protocol.json。
3. 以后单独无卡核对远端模型/备份/空间。完整GRPO20约11.19GB尚未完整本地备份；不要因便携LoRA已存而删完整状态。
4. 用户另行开GPU后，只跑有界两步smoke。2真实更新、非零有限梯度/参数变化、真实保存检查都满足才进入后续阶段；固定12候选批、最多96rollout及原时间上限不变。
5. 通过后关GPU，以无卡完整备份新检查点，再决定一次独立20步pilot；保持120候选批、学习设置与评测。信号不足或无提升都如实停止，不无限续跑。

## 时间估算（工作量，不是正在运行的倒计时）

- 本次统一整理与图表：约1个工作日，纯本地。
- 剩余SDK实现与回归：约1–2个工作日。
- 未来一次分段GPU smoke/pilot/配对评测：预留约2–4 GPU小时，以实测和原硬上限决定是否继续，不保证跑满或取得正增益。
- 最终报告、代码审查和面试材料：约1个工作日。

按此范围可在约3–5个有效工作日收敛；先按已有结果交付可面试版本约1–2天。Final-200、Judge、多seed和完整恢复分别安排，不计入最小收尾承诺；正式评测耗时需先用当前服务吞吐估计，不能套用历史183口径。

## 验收清单

- 成果主张逐条有来源；不同起点/协议/分母清楚；负结果保留。
- 来源代码与本人新增模块分别说明；上游图片/Final成绩不记作本人结果。
- 备份清单分别写归档SHA、适配器、基座、完整状态；远端最后记录不冒充实时状态。
- 公开包不含密码/私钥/环境缓存/大权重；原始数据和轨迹原地保留。
- 当前整理不启动AutoDL，不提交未审核完整原始目录，不修改训练奖励或预算。
''')
    write('08_贡献与简历面试.md','''# 个人贡献、简历与面试

## 贡献边界

| 内容 | 归属与状态 |
| --- | --- |
| 原始购物环境、课程SFT、GRPO框架、基础奖励 | 复用朋友开源项目/ShopSimulator/Transformers/veRL，不写从零自研 |
| 数据隔离、预算反事实、原生购买见证 | 本分支构造/审计/扩展，有数据与CPU证据 |
| 跨商品换购、核价后弃购示范、普通回放 | 本分支新增，有真实SFT对照 |
| 恢复样本决策位置loss mask | 扩展数据标签与监督位置，有72更新/组和配对开发评测 |
| GRPO接入、实际LoRA服务、更新测量、配对评测 | 工程适配与诊断，不等于自研GRPO算法 |
| 非阻塞接纳新候选 | 仅CPU实现/测试，尚未SDK集成/GPU验证 |

## 当前可用简介

**预算约束下购物 Agent 的买、换、弃决策后训练｜个人开源衍生研究项目**

技术栈：Python、Qwen3.5-2B、Transformers/PEFT、veRL、vLLM、ShopSimulator。

面向购物Agent在预算变化后仍惯性下单的问题，基于开源购物环境扩展预算配对任务、混合回放及决策位置监督，比较购买、换购、核价后弃购能力与旧任务保留。

- 数据与实验基础：构造有原生环境执行见证的预算条件任务，按来源隔离训练/开发/Final，冻结题单、分母、模型和协议指纹。
- 后训练机制：比较相同144条输入下的全assistant与决策位置监督；复用LoRA与veRL接通训练、导出及适配器实际重载。
- 诊断与回归：核对真实optimizer更新、参数变化和失败轨迹；针对GRPO有效恢复信号稀疏审计整组过滤、配额等待与奖励来源，保留失败结果。
- 量化评测：新来源36道结算页恢复任务，父SFT12/36→混合全assistant26/36、决策mask29/36；同时旧首页24题20→19/16，据此选择全assistant为RL起点。

成果与代价：两组SFT各72次更新，用时约444秒/432秒，PyTorch峰值分配约27.67GiB；随后完成20步GRPO与三面板配对评测，正确率无净提升。结论限于单seed、小规模开发来源与模拟环境；不写已上线、Final200提升或训练成本下降。

## 面试应能解释

1. 为什么不是直接加一条预算if？强规则在明确两选项条件中可满分，因此不声称模型优于规则；研究的是模型约束决策与能力保留，工程约束仍应保留。
2. 为什么mask29/36却不用它继续RL？同轮旧题降到16/24，较全assistant19/24更差，存在恢复专门化取舍。
3. GRPO为什么没涨？20步仅优化2个恢复组，曝光不足是线索；不是已经证明唯一因果原因。硬1+1随后又遇普通组同分/不可核验瓶颈。
4. 69个测试能证明什么？只证明选定CPU契约和候选逻辑，不证明新采样策略GPU兼容或有效。
5. strict-gold和合同正确率为何不同？前者必须gold_purchase且reward_valid；后者还允许经冻结规则认证的授权替代SKU或证据充分停止，两者分列。
6. 哪些仍没做？Final200、Judge、多seed、完整训练状态恢复，以及新非阻塞采样的SDK/GPU验证。

内部核对：上述数字来自实际读取的训练摘要与评测表，非论文/作者评论数字。未声称统计显著、线上收益、完整算法创新或GRPO正增益。历史完整背景文档及52条主评论原文仍在workspace根目录，作为外部观点材料。
''')
    write('README.md','# 项目交付统一入口\n\n[从项目总览开始](00_项目总览与接手说明.md) · [实验台账](02_实验台账.csv) · [图表](05_图表/README.md) · [真实轨迹](06_典型轨迹/README.md) · [简历与面试](08_贡献与简历面试.md)\n\n更新2026-11-29。本轮纯本地整理，不连接AutoDL，不启动训练；原始文件未搬动。')


def verify():
    for rel, record in INPUTS.items():
        assert digest(ROOT/rel)==record['sha256'], f'source mutated: {rel}'
    acceptance=read(AUDIT+'/ACCEPTANCE.json')
    assert acceptance['tests']=={'tests':69,'failures':0,'errors':0,'skipped':0}
    paths=[p for p in OUT.rglob('*') if p.is_file() and p.name not in {'归档验收.json','GitHub发布回执.json'} and 'GitHub发布' not in p.parts]
    receipt={'date':'2026-11-29','status':'LOCAL_DELIVERY_BUILT_FROM_RECORDED_EVIDENCE',
             'remote_connection':'NOT_RUN','model_or_training':'NOT_RUN','original_evidence':'RETAINED_IN_PLACE_INPUT_SHA_RECHECKED',
             'inputs':INPUTS,'artifacts':{p.relative_to(OUT).as_posix():{'bytes':p.stat().st_size,'sha256':digest(p)} for p in paths},
             'scope':'graphs/tables/trace excerpts derived from recorded evidence, not new experimental results',
             'source_head':subprocess.check_output(['git','-C',str(ROOT/'upstream'),'rev-parse','HEAD']).decode().strip(),
             'source_dirty':True}
    write('归档验收.json',json.dumps(receipt,ensure_ascii=False,indent=2))
    print(json.dumps({'status':receipt['status'],'verified_input_files':len(INPUTS),'generated_files':len(paths)+1,'gpu':'NOT_RUN'},ensure_ascii=False))


def main():
    OUT.mkdir(exist_ok=True)
    snapshots();ledgers();traces();figures();inventory();documents();verify()


if __name__=='__main__':main()
