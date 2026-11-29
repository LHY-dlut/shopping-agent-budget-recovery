"""Prepare a reviewed source/evidence snapshot for GitHub; no network or git mutation."""
from pathlib import Path
import hashlib
import json
import re
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[2]
DELIVERY=ROOT/'项目交付'
DEST=DELIVERY/'GitHub发布'


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    DEST.mkdir(exist_ok=True)
    copies=[];omitted=[]
    def copy(source,target):
        assert source.is_file()
        output=DEST/target
        output.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,output)
        assert sha(source)==sha(output)
        copies.append({'source':source.relative_to(ROOT).as_posix(),'published':output.relative_to(DEST).as_posix(),'bytes':output.stat().st_size,'sha256':sha(output)})
    # Include current source tree, including the previously uncommitted work.
    names=subprocess.check_output(['git','-C',str(ROOT/'upstream'),'ls-files','-z','--cached','--others','--exclude-standard']).decode('utf-8').split('\0')
    for relative in sorted(set(filter(None,names))):
        p=ROOT/'upstream'/relative
        if not p.is_file():continue
        if p.stat().st_size>5_000_000 or p.suffix in {'.safetensors','.pt','.bin'}:
            omitted.append({'path':'upstream/'+relative,'bytes':p.stat().st_size,'sha256':sha(p),'reason':'large original dataset/weight excluded; original retained locally'});continue
        copy(p,'upstream/'+relative)
    # Preserve workspace layout so the external runners still resolve upstream/.
    for folder in (ROOT/'experiments').iterdir():
        if not folder.is_dir():continue
        for p in folder.glob('*.py'):copy(p,p.relative_to(ROOT))
        for p in folder.glob('*.yaml'):copy(p,p.relative_to(ROOT))
        data=folder/'data'
        if data.is_dir():
            for p in data.rglob('*'):
                if not p.is_file() or '.private.' in p.name or p.stat().st_size>5_000_000:continue
                if p.suffix not in {'.json','.jsonl','.parquet','.yaml','.txt'}:continue
                copy(p,p.relative_to(ROOT))
    # Selected real records needed by the delivered comparisons and CPU regressions.
    g=ROOT/'experiments/grpo_recovery'
    directories=[g/'checks/signal-audit-local-20261129',
                 g/'checks/staged-v8-gpu-20261129-37499/evidence/training',
                 g/'checks/staged-gpu-20261128-37499/evidence/training',
                 g/'checks/gpu3h-20261128-28260/evidence/attempt-outputs/grpo20-20261128T043453-metadatafix',
                 ROOT/'experiments/recovery_mix/outputs/mix-20261125-1856',
                 g/'evaluation']
    for directory in directories:
        if not directory.exists():continue
        for p in directory.rglob('*'):
            if p.is_file() and p.suffix in {'.json','.jsonl','.csv','.xml','.md'} and p.stat().st_size<2_000_000 and not any(part in {'tmp','native-replay','native-replay-final','native-replay-verified'} for part in p.parts):
                copy(p,p.relative_to(ROOT))
    for relative in ('ready-wait-v8/ablation-lock.json','ready-wait-v8/plan.json',
                     'ready-wait-v8/eval_workspace/experiments/grpo_recovery/evaluation/protocol.json'):
        copy(g/relative,Path('experiments/grpo_recovery')/relative)
    # Include the precise small source JSONs and six complete original trace
    # files underlying the figures/excerpts. Large model archives remain local.
    inputs=json.loads((DELIVERY/'归档验收.json').read_text(encoding='utf-8'))['inputs']
    for relative in inputs:
        p=ROOT/relative
        if p.stat().st_size<=2_000_000 and (p.suffix in {'.json','.jsonl','.csv'} or p.name.endswith('.trace.json.gz')):
            copy(p,relative)
    import csv
    with (DELIVERY/'02_实验台账.csv').open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            p=ROOT/row['evidence']
            if p.is_file() and p.suffix=='.md':copy(p,row['evidence'])
    for p in DELIVERY.rglob('*'):
        if not p.is_file() or DEST in p.parents or p.name == 'GitHub发布回执.json':continue
        copy(p,Path('project-delivery')/p.relative_to(DELIVERY))
    landing='''# 预算约束下购物 Agent 的买、换、弃决策后训练

基于朋友开源项目与ShopSimulator的个人衍生研究项目。复用LoRA SFT、veRL在线GRPO与模拟环境，扩展预算反事实任务、可执行见证、混合回放、决策位置监督及有效训练信号分析。

**[统一项目入口](project-delivery/00_项目总览与接手说明.md)** · [全流程](project-delivery/01_全流程与阶段结果.md) · [实验台账](project-delivery/02_实验台账.csv) · [图表](project-delivery/05_图表/README.md) · [真实轨迹](project-delivery/06_典型轨迹/README.md) · [贡献/面试](project-delivery/08_贡献与简历面试.md)

## 真实结果（截至2026-11-29）

| 同协议比较 | 基线 | 全assistant混合SFT | 决策mask混合SFT |
| --- | ---: | ---: | ---: |
| 新来源36题：结算页恢复合格 | 12/36 | 26/36 | 29/36 |
| 同轮旧24题：首页合格 | 20/24 | 19/24 | 16/24 |

![混合SFT的恢复能力与旧能力取舍](project-delivery/05_图表/01_SFT恢复与旧能力取舍.png)

选全assistant为RL起点。真实20步GRPO及实际LoRA重载后，固定ChatV5三面板SFT/GRPO均为旧首页19/24、恢复首页26/36、恢复结算页27/36，**未观察到正确率提升**。两次后续配额smoke均只完成一次更新而失败。最新非阻塞接纳仅CPU候选，未接入SDK或GPU实测。

![GRPO配对结果](project-delivery/05_图表/02_GRPO20固定协议配对.png)

## 如何读这个仓库

```text
project-delivery/  总览、台账、图表、真实轨迹摘录、SHA验收
upstream/         基于449bba2起点、700fb7d及后续本地修改的源码快照
experiments/      本人外部实验构造/评测/审计脚本及选定小型数据证据
```

保留原workspace布局，源码脚本可按workspace相对路径定位。当前包不是完整环境或所有远端模型的备份；部分大原始数据、完整轨迹、环境缓存、模型/optimizer权重未上传，见[发布清单](PUBLICATION_MANIFEST.json)。历史脚本包含服务器路径占位和依赖，不应直接执行训练入口。

本轮仅整理已有结果，没有连接AutoDL、下载模型或追加训练。9项本地交付验收检查来源SHA、真实轨迹与协议/分母；公开源码副本另完成75项CPU回归与11个子测试，日志与JUnit在project-delivery内。69项训练信号审计侧CPU回归是前一轮记录。测试数量不是能力分数。

## 来源与许可边界

源项目：[YYHDBL/shopping-grpo-longhorizon](https://github.com/YYHDBL/shopping-grpo-longhorizon)，初始基线449bba2686a6ff07327cb3ea77e5f0f91ebb4239；环境：[ShopAgent-Team/ShopSimulator](https://github.com/ShopAgent-Team/ShopSimulator)。原作者许可衍生使用（用户明确陈述）。本仓库保留来源，不声称原环境/奖励/GRPO框架为本人原创，也不把上游README中的Final200/其他模型结果当作本人结果。

未发现本地上游根LICENSE，因此不擅自为上游代码、数据或图片另授许可；各组成部分权利归原作者，以各自来源条款为准。[源码来源记录](SOURCE_PROVENANCE.json)保留原HEAD及文件SHA。本项目不是论文同名算法复现或生产购物服务，无真实购买。
'''
    (DEST/'README.md').write_text(landing,encoding='utf-8')
    (DEST/'.gitignore').write_text('.venv/\n.venv-*/\n__pycache__/\n.pytest_cache/\n.env\n*.pem\n*.key\n/outputs/\n/checkpoints/\n/models/\n',encoding='utf-8')
    (DEST/'SOURCE_PROVENANCE.json').write_text(json.dumps({
        'upstream_url':'https://github.com/YYHDBL/shopping-grpo-longhorizon',
        'initial_baseline':'449bba2686a6ff07327cb3ea77e5f0f91ebb4239',
        'local_parent_head':subprocess.check_output(['git','-C',str(ROOT/'upstream'),'rev-parse','HEAD']).decode().strip(),
        'source_snapshot_includes_uncommitted_local_work':True,
        'history':'This publication is a source snapshot, not a claim to authorship of upstream commits.',
        'original_worktree':'retained unchanged; original origin still points to upstream',
        'permission':'user states original author is a friend and permitted derivative use; no new upstream license granted',
    },ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    # Detect secrets without echoing matching values. No private key is ever read.
    patterns={
        'private_key':re.compile(r'^-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----',re.M),
        'github_token':re.compile(r'\bgh[pousr]_[A-Za-z0-9]{30,}\b'),
        'api_key':re.compile(r'\bsk-[A-Za-z0-9_-]{24,}\b'),
        'literal_credential':re.compile(r'''(?im)^\s*["']?(?:password|api_key|access_token)["']?\s*[:=]\s*["']([^"'\n]{10,})["']'''),
        'authenticated_url':re.compile(r'https?://[^\s/@:]+:[^\s/@]+@'),
    }
    hits=[]
    for p in DEST.rglob('*'):
        if not p.is_file() or '.git' in p.parts:continue
        if p.suffix not in {'.py','.md','.json','.jsonl','.yaml','.toml','.txt','.csv','.lock','.patch','.sh','.ps1'}:continue
        text=p.read_text(encoding='utf-8-sig',errors='replace')
        for key,pattern in patterns.items():
            for match in pattern.finditer(text):
                if key=='literal_credential' and any(w in match.group(1).lower() for w in ('example','environ','getenv','placeholder','your_','<','os.')):continue
                hits.append({'path':p.relative_to(DEST).as_posix(),'line':text[:match.start()].count('\n')+1,'rule':key})
    report={'status':'BLOCKED_SECRET_REVIEW' if hits else 'PREPARED_LOCAL_NOT_UPLOADED',
            'copied_files':copies,'omitted_large_files':omitted,'secret_scan_hits':hits,
            'excluded':'credentials, private key files, raw credentials/log archives, model weights, full checkpoints, environment caches, full private background conversations',
            'remote_access':'NONE','training':'NONE','visibility':'NOT_YET_PUBLISHED'}
    (DEST/'PUBLICATION_MANIFEST.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':report['status'],'copied_files':len(copies),'omitted_large_files':len(omitted),'hits':hits},ensure_ascii=False))
    if hits:raise SystemExit(1)


if __name__=='__main__':main()
