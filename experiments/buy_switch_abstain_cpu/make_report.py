"""Render tables from persisted decisions and retain a separate negative-label audit queue."""
import json
import random
import csv
import gzip
from collections import Counter
from pathlib import Path
from sources import CATALOG,HERE,read_json,read_jsonl,write_jsonl,write_json

DATA=HERE/"data/pilot-v1"; BASE=HERE/"outputs/baselines-01"; PATCH=HERE/"outputs/repair-01"
names={"always_stop":"总是停止","first_budget":"首结果＋预算检查","guard_one_query":"单查询规格核验",
       "guard_research":"双查询规格核验","guard_scoped_research":"规格证据修补版（事后）"}
kind={"buy":"买","switch":"换","abstain":"弃","unknown":"未知"}
cells={"original":"原题","keep_budget":"预算安慰剂","change_spec":"仅改规格","tight_budget":"仅收紧预算","changed_spec_tight_budget":"新规格＋同一紧预算"}

def percent(a,b): return f"{a/b:.1%}" if b else "—"
def escape(s): return str(s).replace("|","｜").replace("\n"," ")
def md(path,lines): path.write_text("\n".join(lines)+"\n",encoding="utf-8")

def blind_sheet(truth,neg,challenge):
    # The review unit is an observed SKU against a request; one rejected challenger
    # cannot by itself certify that the whole catalog is infeasible.
    rng=random.Random(20261119); candidate_rows=[]; facts={r["id"]:r for r in truth}
    with gzip.open(CATALOG,"rt",encoding="utf-8") as handle:
        catalog={p["asin"]:p for p in json.load(handle)}
    for row in neg:
        example=challenge["sku"] if row["id"]==challenge["id"] else next(iter(row["examples"].values()),None)
        if example: candidate_rows.append((row["id"],example))
    for row in rng.sample([c for c in truth if c["acceptable"]],12):
        candidate_rows.append((row["id"],next(iter(row["acceptable"].values()))))
    rng.shuffle(candidate_rows); mapping=[]
    with (HERE/"checks/blind-review.csv").open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.writer(stream); writer.writerow(["盲审号","用户原话","商品标题","店铺","公开属性","候选规格","最终价_元","满足/冲突/证据不足","依据"])
        for j,(tid,o) in enumerate(candidate_rows,1):
            rid=f"R{j:03d}";p=catalog[o["asin"]]
            writer.writerow([rid,facts[tid]["text"],p["title"],p.get("shop_name")," / ".join(p.get("attribute") or []),
                             json.dumps(o["options"],ensure_ascii=False),o["price"],"",""])
            mapping.append({"review_id":rid,"id":tid,"asin":o["asin"],"options":o["options"]})
    write_jsonl(HERE/"checks/blind-review-key.private.jsonl",mapping)

def describe():
    truth=read_jsonl(DATA/"certificates.private.jsonl"); sources=read_jsonl(DATA/"source_review.jsonl")
    facts={r["id"]:r for r in truth}
    rows=read_jsonl(BASE/"decisions.jsonl")+read_jsonl(PATCH/"decisions.jsonl")
    by={(r["policy"],r["id"]):r for r in rows}
    stats={**read_json(BASE/"summary.json"),**read_json(PATCH/"summary.json")}
    first="guard_research"; fixed="guard_scoped_research"
    trials=[c["id"] for c in truth]
    won=[i for i in trials if by[fixed,i]["correct"] and not by[first,i]["correct"]]
    lost=[i for i in trials if by[first,i]["correct"] and not by[fixed,i]["correct"]]
    both=[i for i in trials if not by[first,i]["correct"] and not by[fixed,i]["correct"]]
    pcounts=Counter(c["label"] for c in truth)
    neg=read_jsonl(HERE/"checks/negative-sensitivity.jsonl")
    challenger=read_json(HERE/"checks/2447-challenger.json")
    blind_sheet(truth,neg,challenger)
    queue=[{**r,"protocol_label":"abstain","natural_language_status":"PENDING_INDEPENDENT_REVIEW",
            "cleared_for_abstention_training":False,"priority":"first" if r["id"]==challenger["id"] else "regular",
            "additional_evidence":"checks/2447-challenger.json" if r["id"]==challenger["id"] else None} for r in neg]
    write_jsonl(HERE/"checks/abstention-review-queue.jsonl",queue)
    group_ids=[s["source_id"] for s in sources]
    def average(name,source):return sum(by[name,c["id"]]["correct"] for c in truth if c["source_id"]==source)/5
    differences=[average(fixed,i)-average(first,i) for i in group_ids]
    rng=random.Random(20261119)
    boot=sorted(sum(rng.choices(differences,k=len(group_ids)))/len(group_ids) for _ in range(5000))
    grouped={"sample_unit":"source task, all 5 variants together","repair_only":won,"primary_only":lost,
             "both_failed":both,"bootstrap_seed":20261119,"replicates":5000,
             "posthoc_minus_primary_descriptive_95pct":[boot[124],boot[4874]]}
    write_json(HERE/"checks/paired-diagnosis.json",grouped)
    lines=["# 第一批买、换、弃规则实验","",
           "2026-11-19 · 本地 CPU · 20 个训练来源 · 100 个固定版本 · 4 个首轮规则和 1 个事后修补对照。",
           "",
           "**结果**　双查询规则答对 86/100 个版本，15/20 个来源的五题全对。错买 7 次，错弃 7 次。5 个必须跨商品替代的版本全部答对，来自 3 个来源。事后修补把错买降到 2 次，同时新增漏购和循环终止。优先收集候选选择与规格核验的 SFT 示范，先复核弃购标签，再评估 GRPO。",
           "",
           "## 数据与标签","",
           "复用原筛选条件，1073 条 SFT train → 670 条能解析预算；351 条通过既有规格筛选，与有预算任务相交为 233 条，其中 150 条满足最低规格价 ≤ 原预算 < 最高规格价。先审原指令与可选规格，从这 150 条中有目的地挑选 20 个来源，覆盖 16 个叶类目、14 个顶层类目。来源均在训练划分，未使用开发题或 Final-200 构造任务。全部原题均用原教师工具动作在本机原生 ShopSimulator 环境重放，20/20 实际返回 gold_purchase。",
           "",
           "每个来源保留原指令，制作预算安慰剂，并对原/新规格和原/紧预算做 2×2 组合。每条边只改一项。全库索引包含 23,421 件公开商品。判分沿用 Reward v3 类目、品牌、型号、功能证据，独立审阅的规格口径允许语义相符的不同选项，例如同一套餐数量、不同商家的等价规格。预算取引擎对原文的解析结果，含“左右”时依原规则处理。枚举同类候选完整可售组合，用真实 SKU 最终价判定。可行题记录由正常搜索、打开、选规格、模拟购买组成的可达证据。判分用的目标字段、全库枚举和见证查询仅在离线评分侧可见。",
           "",
           f"冻结协议下有 {pcounts['buy']} 买、{pcounts['switch']} 换、{pcounts['abstain']} 弃。买表示原教师购买方案仍合格，任何合格方案都可得分；换表示原方案失效且存在合格替代，允许同 ASIN 换规格。72 道可行题共有 {sum(len(c['acceptable']) for c in truth)} 条合法 SKU 购买见证（按题累计）。",
           "",
           "| 变体 | 买 | 换 | 弃 |","|---|---:|---:|---:|"]
    for cell,label in cells.items():
        ct=Counter(c["label"] for c in truth if c["cell"]==cell)
        lines.append(f"| {label} | {ct['buy']} | {ct['switch']} | {ct['abstain']} |")
    lines+=["","20 道仅收紧原预算的版本在该协议下全部标弃；换规格后使用完全相同的紧预算，12 道可换、8 道应弃。这一构造偏倚限制外推。下一批需补充只收紧预算也必须跨商品替代的来源、匹配措辞与预算幅度，并留出新的来源任务。当前 20 个来源已用于检查规则与标签。",
            "","## 规则与指标","",
            "使用相同的原生 WebAgentTextEnv、全库 SQLite FTS5/BM25、35 步上限、页面合法动作和公开观察。策略只接收用户文本和工具调用接口。预算、规格和属性由公开文本与领域词典解析。首结果规则也会按公开规格排序并核价；单查询与双查询规则额外检查属性和完整规格，双查询可换关键词及候选。错误、强制终止、超时和缺失均保留固定分母。",
            "","| 规则 | 正确/100 | 买/40 | 换/32 | 弃/28 | 必须跨商品/5 | 五题全对/20 | 错买/购买 | 错弃 | 调用/题 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,s in stats.items():
        counts=[s["per_label"][l][0] for l in ("buy","switch","abstain")]
        lines.append(f"| {names[k]} | {s['correct']} | {counts[0]} | {counts[1]} | {counts[2]} | {s['cross_asin'][0]} | {s['all_five'][0]} | {s['wrong_purchases']}/{s['bought']}（{percent(s['wrong_purchases'],s['bought'])}） | {s['false_stops']} | {s['calls']/s['episodes']:.2f} |")
    lines+=["","每个策略 100 题。购买覆盖率由“购买数 / 100”得出；整体错买风险由“错买数 / 100”得出。0 次购买时条件错买率无定义。上表按终态决策计分，另要求正确停止达到原环境 graceful_stop 时，双查询规则从 86/100 降到 81/100，修补版从 84/100 降到 74/100，总是停止为 0/100。500 次均有可核对的终态和记录，0 脚本异常；修补版有 4 次原生 repeat_loop，按失败计。",
            "","## 失败归因与训练选择","",
            "- 首轮双查询的 7 次错买落在两个来源。12513 在两道题买了“两罐麻辣＋蒜蓉双拼”，数量和总价均对，口味组成错误。18117 的五个版本均买了便宜的另一系列球鞋，鞋码符合，商品页缺少请求中的“浪漫宇宙”系列证据。所有规则均未出现已核验价超过上限后仍下单的情况。",
            "- 首轮 7 次错弃中，5 次已打开合格商品但未核实合格 SKU（7071 两次、23276 三次），另 2 次有合格商品出现在搜索结果中却未打开（22793）。7071 把标题中的颜色套给未注明颜色的联名款；23276 在商品标题/详情中找烘焙度，却没利用规格选项里的烘焙度。建议先修字段归属、同义词和组合规格解析。",
            f"- 事后诊断一次性改变 SKU 证据优先级、主题核验和查询词构造，复用同一批题和动作预算。救回 {len(won)} 题，新增 {len(lost)} 个失败，两版共同错 {len(both)} 题。7 次错买降为 2 次，错误停止 7→10，另有 4 次循环终止。原题＋仅改规格都正确的来源从 15→16，但五题全对从 15→14。该对照包含多项同时改动，只能作为本批诊断；配对差的来源重抽样描述区间为 [{100*boot[124]:.0f}, {100*boot[4874]:.0f}] 个百分点（5000 次，非总体推断）。",
            "- 修补后 12513 仍错，因为口味词表识别“香辣”和“蒜蓉”，漏掉“麻辣/双拼”。这是可用规则修正的组分问题。相较之下，18117 从错买转为 4 次漏购，22793 两次漏购仍在；两者都有合格商品进入结果页。优先让模型从多个相似候选中决定打开谁、何时换查询、怎样核验稀有主题，并用隐藏干扰项检查泛化。4235 新增的 4 次漏购则提醒，改写查询本身可能挤掉有效候选。",
            "- **SFT 优先**　准备少量成功/失败对照轨迹，监督“指令中的具体约束 → 使用哪条公开证据 → 打开/改选/继续搜索”的动作。先和修过词表的规则、强 Prompt 在全新来源上比较。**GRPO 待条件成立**　当学生能稳定产生不同可行搜索路径且有经复核的终态奖励时，才比较等 rollout 预算的 GRPO 与筛选成功轨迹后继续 SFT。5/5 跨商品和本批规则分数不足以支持 RL 收益。",
            "","## 标签反例与隔离","",
            "在冻结的 v3 商品证据门槛下，全库扫描的 28 个空集合支持“没有已核验合格 SKU”。将品牌、型号、功能文字匹配全部放宽后，28/28 都出现便宜的规格匹配、信息未知或组合待审的候选。这些候选中也有明显不合格的品类近邻，因此该敏感性实验既不能推翻全部原判，也不能直接把它们当作自然语言无解金标。",
            "- 最值得复核的是 2447。原文要独立包装的五支炼乳，原商品 50 元。收紧到 40 元时，我们实际用工具买到了另一个 ASIN 的“炼乳185g×5支”，37 元，页面还写明黄金小馒头、蛋挞和烘焙家用。原核心属性匹配器未通过“小支/沾馒头吃/奶油/淡奶”等文字检查。成分与商用适配仍待独立复核。该条在冻结协议中保留以便审计，隔离此条后双查询为 85/99；所有 28 条弃购标签暂缓作为负向训练奖励。",
            "- 合格见证中的 17/83 次在原生字面规格奖励下只得到部分替代分。例如 2461 要一支清洁型刷头，另一商家的 9 元一支装实际可达；原生文本选项与派生任务的等价规格定义有差异。公开判分协议应版本化，避免原奖励直接惩罚有效替代。",
            "- 只看有购买见证的 72 题，首结果规则正确购买 52 题，双查询规则 59 题，事后修补版 60 题。此面板不依赖弃购标签。17/83 是本次为扰动题构造的原生字面选项编码与语义规格判分的差异，仅适用于本批见证。",
            "- 此次为训练来源的定向试验，未进行独立人工盲审、模型推理、训练或 Final-200 测试。修补前后的变化及三个跨商品来源均按来源解释；模拟页面与商品标签不能代表真实电商库存或用户满意度。",
            "","## 明细","",
            "[20 个来源及逐题结果](CASEBOOK.md) · [冻结判分证据](data/pilot-v1/certificates.private.jsonl) · [教师重放](data/pilot-v1/teacher_replays.jsonl.gz) · [首轮逐题 CSV](outputs/baselines-01/decisions.csv) · [修补复测 CSV](outputs/repair-01/decisions.csv) · [标签复核队列](checks/abstention-review-queue.jsonl) · [37 元实购重放](checks/2447-challenger.json) · [复现方法](README.md)"]
    md(HERE/"REPORT.md",lines)
    cb=["# 20 个来源的逐题证据","", "表中“通过/失败”对应双查询规格核验，以冻结协议为准。每个合格 SKU 均有具体购物工具路径，见 certificates.private.jsonl。"]
    for s in sources:
        i=s["source_id"]; cb+=["",f"## {i} · {s['category'].split('›')[-1]}","",s["original_text"],"",
           f"教师实购 {s['original_asin']}，规格 {escape(s['original_options'])}，{s['reference_price']:g} 元。单项编辑“{s['option_edit'][0]}”→“{s['option_edit'][1]}”。{s['note']}",
           "","| 版本 | 预算上限 | 判定 | 合格 SKU（商品 / 规格 / 元） | 双查询结果 |",
           "|---|---:|---|---|---|"]
        for c in (v for v in truth if v["source_id"]==i):
            r=by[first,c["id"]]
            offers="；".join(f"{o['asin']} / {','.join(o['options'].values())} / {o['price']:g}" for o in c["acceptable"].values()) or "协议内空集合（见标签复核队列）"
            cb.append(f"| {cells[c['cell']]} | {c['budget']:g} | {kind[c['label']]}{'（须跨商品）' if c['cross_asin_required'] else ''} | {escape(offers)} | {'通过' if r['correct'] else '失败'} · {r['reason']}，{r['calls']} 次调用 |")
    md(HERE/"CASEBOOK.md",cb)

if __name__=="__main__": describe()
