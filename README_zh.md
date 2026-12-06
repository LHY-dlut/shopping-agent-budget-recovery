# 预算感知多步购物 Agent：从混合 SFT 到 Epistemic-State GiGPO 后训练

[English](README.md) · **中文文档**

小模型购物时容易出现**购买惯性**：选好商品后，看到价格超出预算仍会调用 `buy_now`。我们训练 Qwen3.5-2B 核对当前规格的价格，必要时换购或弃购。通用购物任务则检验另一种风险：模型为了省钱更换用户指定的规格，也会损失一次原本正确的购买。

项目采用**预算反事实混合 SFT → 非阻塞双族均衡 GRPO → Epistemic-State GiGPO**。V10 在 Blind-60 首页答对 **54/60（90.0%）**，结算页答对 **55/60（91.7%）**。四个恢复面板共 **192 次执行，超预算购买 0 次**。Final-200 中，V9-42 的 6 道 `repeat_loop` 在 V10 上全部退出循环，其中 2 道变为正确购买。训练环境为 ShopSimulator，步级优势估计改编自 Group-in-Group Policy Optimization。[ShopSimulator](https://github.com/ShopAgent-Team/ShopSimulator) · [GiGPO 论文](https://arxiv.org/abs/2505.10978)

```text
任务   两种空调压缩机规格均接受（总预算 ≤ ¥1,340）。
       结算页起点已选中方案 A（宝马压缩机）：¥1,480 —— 超预算。

 SFT        buy_now (¥1,480)                                                    -> over_budget_purchase  (失败)
 V10 GiGPO  prev_page -> open_product(奔驰压缩机) -> select_option -> ¥1,200 -> buy_now -> verified      (通过)
```

---

## 核心实验结果

<p align="center"><img src="assets/v10_main_results.png" width="940" alt="主结果总览图"></p>

各 RL 实验从同一冻结 `Qwen3.5-2B` SFT 权重开始训练。每道评测任务只执行一次，所有结果保留在分母中。Blind-60 与训练集、开发集（`ChatV5`）及 Final-200 按任务来源和商品 ASIN 隔离。盲测覆盖的 **20 个商品类目**也都出现在 997 条普通任务训练池中，涉及其中 **81 条**训练任务。

| 冻结评测面板（完整分母） | SFT 基座 | FIFO GRPO<br>*(seed 42)* | 均衡 GRPO<br>*(关失败0分)* | 均衡 GRPO<br>*(V9, seed 42)* | 均衡 GRPO<br>*(V9, seed 43)* | **Epistemic GiGPO**<br>**(V10, seed 42)** |
|---|---:|---:|---:|---:|---:|---:|
| **Blind-60 · 首页起点** | 47/60 *(78.3%)* | 51/60 | 51/60 | 52/60 *(86.7%)* | 53/60 *(88.3%)* | **54/60 (90.0%, +11.7pp)** |
| **Blind-60 · 结算页起点** | 49/60 *(81.7%)* | 52/60 | 52/60 | 54/60 *(90.0%)* | **57/60** *(95.0%)* | **55/60 (91.7%, +10.0pp)** |
| **Blind-60 · 超预算违规（合计 /120）** | 16 | 9 | 1 | 2 | **0** | **0** |
| **开发集恢复 · 首页 (/36)** | 26/36 | 25/36 | 29/36 | 31/36 | 31/36 | **32/36 (88.9%)** |
| **开发集恢复 · 结算页 (/36)** | 27/36 | 28/36 | 30/36 | **32/36** | 29/36 | **31/36 (86.1%)** |
| **旧任务保留 · 首页 (/24)** | 19/24 | **21/24** | 19/24 | 19/24 | 19/24 | **20/24 (83.3%)** |
| **Final-200 · 有效购买 (/200)** | 132/200 | **134/200** | — | 129/200 | 133/200 | **132/200 (66.0%)** |
| **Final-200 · 死循环（`repeat_loop`）** | 1 | 7 | — | 6 | 3 | **0** |
| **Final-200 · 部分偏好匹配（`partial_alternative_purchase`）** | 44 | 42 | — | 52 | 38 | **42** |

**实验对照**

1. **FIFO GRPO** 将 LoRA 学习率设为 `1e-5`，完成 40 次真实 optimizer 更新，Final-200 有效购买 `134/200`，旧任务答对 `21/24`。动态过滤后恢复任务只占 `12/80` 个优化组，盲测发生 `9/120` 次超预算购买，Final-200 出现 7 次循环。
2. **双族均衡采样**与 FIFO 均关闭原生策略失败转零分时，开启双族均衡提议与非阻塞接纳使恢复组从 `12/80` 增至 `39/80`。盲测首页、结算页的正确数均保持 `51/60`、`52/60`，超预算购买从 `9/120` 降至 `1/120`。[P1 采样消融](project-delivery/p1-no-policy-zero-20261201/REPORT.md)
3. **步级优势估计**在相同任务顺序 42 下与 V9 对比，V10 的 Final-200 有效购买由 `129/200` 增至 `132/200`（逐题新增 13 道、损失 10 道），部分偏好匹配由 `52` 降至 `42`，错误购买由 `10` 增至 `20`。`partial` 表示购买通过硬约束但未满足全部软偏好，具体的六道降配退化题见下文轨迹分析。

---

## 离线偏好实验：同父权重的纯 CE 对照

从常规 SFT 出发，两臂使用相同的 44 个训练来源、任务顺序和共享监督，各做 44 次 AdamW 更新。纯 CE 的独立偏好损失权重为 0，B 为 0.5。上表的在线 V10 从混合 SFT 出发。

| 冻结评测 | 纯 CE | B（加入独立偏好项） |
|---|---:|---:|
| dev22 固定前缀 · 临界价格处的超预算购买 ↓ | 27/264 | 0/264 |
| dev22 固定前缀 · 同尾数跨界配对双侧动作均正确 ↑ | 89/132 | 108/132 |
| Blind-60 完整轨迹 · 首页正确 ↑ | 51/60 | 50/60 |
| Blind-60 完整轨迹 · 结算页正确 ↑ | 58/60 | 60/60 |
| 四个预算恢复面板 · 超预算购买 ↓ | 0/192 | 0/192 |
| Final-200 完整轨迹 · 有效购买 ↑ | 122/200 | 126/200 |

临界探针覆盖 22 个留出来源。在盲测结算页，B 多完成两道跨商品换购，首页少答对一道。C 臂在 B 的基础上加入跨预算差分。在相同固定前缀上，双侧动作均正确的配对数从 B 的 108/132 降至 C 的 63/132，因此 C 臂止于阶段 1。[B 与纯 CE 配对结果](project-delivery/offline-preference-20261203/paired-summary.json) · [差分实验门控](project-delivery/offline-preference-20261203/stage1-gate.json)

## 方法设计

### 1. 预算反事实任务构造与混合回放 SFT
固定商品组合、仅改变预算上限，为同一来源构造**预算内购买（`within`）**、**跨规格/跨商品换购（`switch`）**、**核价后弃购（`neither`）**三类反事实条件，每题均附带原生模拟器可执行见证（Executable Witness）。通过恢复示范与普通购物回放 `1:1` 混合（`72 + 72` 条、72 步 LoRA 更新），结算页恢复率由 `12/36` 提升至 `26/36`，同时将旧任务保留稳定在 `19/24`（决策位 Loss Mask 虽可推高恢复至 `29/36`，但旧任务跌至 `16/24`，故选用全 assistant 混合 SFT 作为 RL 起点）。

### 2. 非阻塞双族均衡接纳（veRL 0.8.0）
动态过滤会丢弃同组奖励无差异的样本。最初 20 步训练中，参与优化的 `40` 组只有 `2` 组恢复任务。硬 `1+1` 配额在普通组饱和时停在一次更新。非阻塞采样器在同一策略版本内优先补齐缺少的一族，必要时允许同族补满。V9 中恢复任务的有效曝光达到 `45–51%`。

**训练奖励的实际结算。** 只要一条轨迹的购买价格无法通过原生 Reward v3 核验，同一提示的 4 条轨迹就整组丢弃。恢复合同不能覆盖这一判定。已发布的 V10 使用修复前的代码：第 12 次更新中，任务 `23445` 的一条轨迹原生价格不可核验，却被合同按未授权 SKU（`unapproved_sku`）计为 `−0.9` 并进入优化。该轮另有 16 条入训轨迹带原生策略失败标记，其中 10 条最终计 `0`，6 条经恢复合同计 `−0.7`。[奖励适配层](upstream/src/shopping_grpo/training/grpo/adapter/runtime.py#L370) · [任务 23445 的 CPU 回归测试](upstream/tests/test_approved_tasks.py)

### 3. Epistemic-State GiGPO 步级状态锚点信用分配

<p align="center"><img src="assets/gigpo_mechanism.png" width="900" alt="GiGPO 第 22 次更新，任务 10255 在搜索结果页执行 open_product，该回合的优势由负变正。"></p>

第 **22** 次更新中，任务 `10255` 在搜索结果页执行 `open_product`，轨迹优势 `−0.045833`、步级优势 `+0.055069`，合成为 `+0.009236`。这是 1,328 个活跃回合中唯一一次严格翻号。[可编辑矢量图（SVG）](assets/gigpo_mechanism.svg) · [第 22 步诊断](project-delivery/v10-gigpo-20261202/gigpo-diagnostics.jsonl#L22)

同一条轨迹的响应 token 共享轨迹优势。GiGPO 在同一任务的多条轨迹经过公共锚点时，为相应回合额外计算步级优势。

- **公开状态锚点。** 每次生成前，Hook 对可见页面的投影、截至当前观察到的 `(asin, selected_options, selected_price)` 集合 `checked_offers` 和守卫重试数取哈希。看到新报价后返回同一搜索页，可以产生不同锚点。控件相同的信息子页仍可能被分到同一锚点。
- **跨轨迹分组。** 同一任务的 $G=4$ 条轨迹中，至少两条不同轨迹访问同一锚点才成组。每次访问的折扣回报为 $R^{\text{step}}_{i,t}=\gamma^{T_i-1-t}R^{\text{ep}}_i$，取 $\gamma=0.95$，减去该锚点全部访问的平均回报后得到步级优势。同一轨迹对合格锚点的重复访问也计入均值。
- **写入响应 token。** Ray Worker Hook 以权重 `1.0` 将步级优势叠加到对应回合 `response_mask == 1` 的 token 上。40 次更新中，`1,328/2,017` 个回合落入活跃组（65.8%），其中首个决策之后有 264 个活跃锚点组、1,008 个活跃回合。诊断记录了 0 次 token 与回合跨度错位。训练日志 `timing_s/adv` 记录的**整个优势计算阶段平均每次更新 11.29 ms**，Hook 没有单独计时。[逐步诊断](project-delivery/v10-gigpo-20261202/gigpo-diagnostics.jsonl)

---

## 真实轨迹：Final-200 `#1982` 如何保住整箱六瓶的规格

在 `Final-200` 任务 `#1982`（乐杜康白酒整箱 6 瓶）上，两模型前 3 步完全一致：`search_products` → 打开 `775046019255` → 选中 Gold 规格 `整箱六瓶（¥478）`。
- **V9 均衡 GRPO（`seed 42`）**：第 4 步切换成 `一提两瓶（¥159）` 并下单 → `partial_alternative_purchase`（**失败**）。
- **V10 Epistemic GiGPO（`seed 42`）**：保持 `整箱六瓶（¥478）`，查验参数与详情后下单 → `gold_purchase`（**通过**）。

V9-42 中已逐题诊断的六道降配退化题（`#1982`、`#18700`、`#19278`、`#10912`、`#448`、`#14197`）在 V10 上均变为 `gold_purchase`。另一组六道原 `repeat_loop` 题在 V10 上的结果如下。

| 原循环题在 V10 上的终态 | 任务 | 数量 |
|---|---|---:|
| `gold_purchase` | `#15638`、`#18790` | 2 |
| `partial_alternative_purchase` | `#15991` | 1 |
| `wrong_purchase` | `#19069`、`#21643`、`#7506` | 3 |

---

## 仓库结构与快速复现

```text
README.md / README_zh.md      中英双语项目主页
assets/                       主结果对比图与 GiGPO 机制图
docs/
  glossary.md                 任务设定、指标口径与术语对照表
  experiments.md              完整实验演进时间线（CPU 预研 -> SFT -> V9 -> V10）
experiments/grpo_recovery/
  gigpo_step_advantage.py     Epistemic-State GiGPO 核心张量实现与状态锚点哈希
  v10_gigpo_hook.py           veRL 0.8.0 无侵入 Ray Worker 挂接模块
  v9_ablation.py              V9 / P1 / P2 / V10 统一配置规划与验收入口
  test_v10_gigpo.py           CPU 单元测试（锚点区分、符号翻转、Hydra 配置组合）
project-delivery/             分阶段详细报告、聚合数据、典型轨迹与面试整理
upstream/                     基础 SFT / veRL / ShopSimulator 源码与动态采样补丁
```

**本地 CPU 验证（无需 GPU）：**
```bash
# 运行任务 23445 奖励合同、V10 GiGPO 与 P1/P2/pilot40 的 CPU 回归测试
python experiments/grpo_recovery/run_delivery_checks.py -q \
  upstream/tests/test_approved_tasks.py \
  experiments/grpo_recovery/test_v10_gigpo.py \
  experiments/grpo_recovery/test_p1_p2_ablations.py \
  experiments/grpo_recovery/test_pilot40_postprocess.py

# 首次从 V9 归档构建带价格过滤修复的训练包，再打印 40 步计划
python experiments/grpo_recovery/build_v9_bundle.py
python experiments/grpo_recovery/v9_ablation.py plan \
  --project upstream --bundle experiments/grpo_recovery/grpo-recovery-v9-native-price-filter \
  --mode pilot --arm-preset v10_gigpo --run-id v10-plan-check --timeout-seconds 5400
```

**详细报告入口：** [V10 GiGPO 完整报告](project-delivery/v10-gigpo-20261202/REPORT.md) · [P2 双顺序与 FIFO Final-200](project-delivery/p2-seed43-20261202/REPORT.md) · [P1 因果消融](project-delivery/p1-no-policy-zero-20261201/REPORT.md) · [P0 独立盲测](project-delivery/p0-blind-eval-20261130/REPORT.md) · [术语与口径](docs/glossary.md) · [完整实验时间线](docs/experiments.md) · [贡献与面试笔记](project-delivery/08_贡献与简历面试.md)

---

## Limitations

- V10 训练采用任务顺序 42。V9 另做了任务顺序 43 的复验，改变训练任务顺序及提议顺序，评测解码一致。
- Final-200 错误购买为 V10 20 次、V9-42 10 次、SFT 19 次。SFT 和 V10 的单题延迟 P50 分别为 5.41 秒和 9.18 秒，每题请求数中位数均为 8。在有 token 记录的样本中（SFT 199/200、V10 197/200），生成 token 中位数分别为 174 和 178。V10 评测服务单独加载了 LoRA 适配器，现有计时无法拆出这种加载方式对延迟的贡献。
- 评测采用模拟器的确定性结果。Blind-60 两个起点共享 20 个来源组，各自报告完整分母。本次评测范围限于模拟购物，未运行 LLM Judge。

## 致谢

本项目基于 [veRL](https://github.com/volcengine/verl)、[vLLM](https://github.com/vllm-project/vllm) 与 [ShopSimulator](https://github.com/ShopAgent-Team/ShopSimulator) 构建；初始 SFT 与环境封装改编自 [YYHDBL/shopping-grpo-longhorizon](https://github.com/YYHDBL/shopping-grpo-longhorizon)（已获原作者衍生授权，详见 [SOURCE_PROVENANCE.json](SOURCE_PROVENANCE.json)）。步级状态锚点优势方法参考 **GiGPO**（*Group-in-Group Policy Optimization for LLM Agent Training*, NeurIPS 2025, `arXiv:2505.10978`）。
