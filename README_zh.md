# 预算感知多步购物 Agent：从混合 SFT 到 Epistemic-State GiGPO 后训练

[English](README.md) · **中文文档**

小参数量多步购物 Agent 存在明显的**购买惯性**：一旦进入商品详情页，即使价格突破用户预算，模型仍倾向直接点击 `buy_now`。普通的轨迹级 GRPO 虽然能学到一定的预算回避，但因为把末端单个标量奖励均匀广播给所有中间步，容易引发两类副作用——**核价犹豫死循环（`repeat_loop`）**与通用购物场景下的**过度降配（`partial_alternative_purchase`）**。

本项目在 [ShopSimulator](https://github.com/ShopAgent-Team/ShopSimulator) 环境中对 **Qwen3.5-2B（LoRA）** 构建了完整的三阶段后训练链路：**预算反事实混合 SFT → 非阻塞双族均衡 GRPO → Epistemic-State GiGPO**（复现并适配 NeurIPS 2025 前沿 Agent RL 算法 *Group-in-Group Policy Optimization*, [`arXiv:2505.10978`](https://arxiv.org/abs/2505.10978)）。在零重叠未知品类盲测（Blind-60）上达到 **90.0% / 91.7%** 正确率且**全部恢复面板零超预算（0/192）**，同时在不改动任何原生奖励的前提下，将 `Final-200` 死循环由 **6 → 0** 彻底清零、过度降配由 **52 → 42** 压回正常水平。

```text
任务   两种空调压缩机规格均接受（总预算 ≤ ¥1,340）。
       结算页起点已选中方案 A（宝马压缩机）：¥1,480 —— 超预算。

 SFT        buy_now (¥1,480)                                                    -> over_budget_purchase  (失败)
 V10 GiGPO  prev_page -> open_product(奔驰压缩机) -> select_option -> ¥1,200 -> buy_now -> verified      (通过)
```

---

## 核心实验结果

<p align="center"><img src="assets/v10_main_results.png" width="940" alt="主结果总览图"></p>

全部模型共享同一冻结 `Qwen3.5-2B` SFT 起点、同一冻结原生 `ShopSimulator Reward v3` 与完整单次分母；训练集、开发集（`ChatV5`）与独立盲测集（`Blind-60`，20 个未见商品品类）按来源与 ASIN 严格隔离。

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
| **Final-200 · 过度降配（`partial`）** | 44 | 42 | — | 52 | 38 | **42** |

**单变量因果拆解结论：**
1. **仅调大学习率与步数（`FIFO GRPO`）**：通用购物表现强劲（`Final-200` `134/200`、`Old-24` `21/24`），但恢复任务在动态过滤后只占 `12/80` 组，盲测仍留有 `9/120` 次超预算购买与 `7` 次 Final-200 死循环。
2. **非阻塞双族均衡采样（`V9`）**：将恢复任务有效曝光由 `15%` 提升至 `45–51%`，双任务顺序（`seed 42 / 43`）下盲测超预算均压至 `0–2/120`；但轨迹级统一优势仍导致 `seed 42` 在 Final-200 上出现 `6` 次死循环与 `52` 次过度降配。
3. **Epistemic-State GiGPO（`V10` vs `V9`，同 `seed 42` 单变量对照）**：在不修改一行环境奖励代码的情况下，仅将优势估计替换为步级锚点优势，即将 Final-200 死循环**彻底清零（6 → 0）**、过度降配大幅压回（**52 → 42**，修复全部 6 道已知降配失分题）、`Final-200` 有效购买恢复至 **132/200**，同时 `Blind-60 首页` 刷新全系列最高的 **54/60（90.0%）**，全部 4 个恢复面板（192 次执行）**零超预算**。

---

## 方法设计

### 1. 预算反事实任务构造与混合回放 SFT
固定商品组合、仅改变预算上限，为同一来源构造**预算内购买（`within`）**、**跨规格/跨商品换购（`switch`）**、**核价后弃购（`neither`）**三类反事实条件，每题均附带原生模拟器可执行见证（Executable Witness）。通过恢复示范与普通购物回放 `1:1` 混合（`72 + 72` 条、72 步 LoRA 更新），结算页恢复率由 `12/36` 提升至 `26/36`，同时将旧任务保留稳定在 `19/24`（决策位 Loss Mask 虽可推高恢复至 `29/36`，但旧任务跌至 `16/24`，故选用全 assistant 混合 SFT 作为 RL 起点）。

### 2. 非阻塞双族均衡接纳（veRL 0.8.0）
早期 20 步 GRPO 零增益，经轨迹信号审计发现：零方差整组过滤导致 `40` 个优化组中仅 `2` 组为恢复任务；而硬 `1+1` 配额又因普通组饱和在首步即阻塞。我们在 `veRL` 中实现**同策略有界缓存 + 非阻塞双族均衡接纳**（`v9_ablation.py` + V6 补丁）：优先配平普通与恢复两族，同时允许在单族无方差时灵活补满，将有效恢复曝光由 `5%` 提升至 `45–51%`。

### 3. Epistemic-State GiGPO 步级状态锚点信用分配

<p align="center"><img src="assets/gigpo_mechanism.png" width="900" alt="Epistemic-State GiGPO 机制图"></p>

面向多步交互购物场景，我们复现并改进了 NeurIPS 2025 **GiGPO（`arXiv:2505.10978`）**：
- **Epistemic 状态锚点（`gigpo_step_advantage.py`）**：在每个 assistant 决策回合前，仅基于公共可见信息构造状态指纹——当前页面规范状态 `(page_type, asin, selected_options, selected_price)`（或搜索结果商品列表）+ 本轨迹此前已核验的 `(asin, options, price)` 集合 `checked_offers` + 守卫重试计数。这严格区分了选规格前后、核价前后的搜索页，且不泄露任何环境私有真值。
- **跨轨迹步级子组与折扣回报**：同一 Prompt 的 $G=4$ 条轨迹中，仅当同一状态锚点被 **$\ge 2$ 条不同轨迹**访问（`min_distinct_rollouts=2`，防止单轨迹自循环伪造锚点组）时构成步级子组。每步计算折扣回报 $R^{\text{step}}_{i,t} = \gamma^{(T_i - 1) - t} R^{\text{ep}}_i$（$\gamma=0.95$），并采用与 Dr.GRPO 一致的均值中心化计算步级相对优势 $A^{\text{step}}_{i,t}$。
- **双层优势融合**：通过轻量 Ray `worker_process_setup_hook`（`v10_gigpo_hook.py`）在不侵入冻结框架补丁的前提下，将 $A_{i,p} = A^{\text{ep}}_{i,p} + \omega \cdot A^{\text{step}}_{i,t}$（$\omega=1.0$）严格叠加到对应回合的 `response_mask == 1` token 上。真实 40 步训练（`2,017` 个决策回合）中激活了 **264 个非首页锚点组**（`1,008` 个非首页步，总回合激活率 `65.8%`），**`0` 次 token-turn 对齐错位**，单步计算开销仅 `4.3 ms`。

---

## 真实轨迹案例：精准修复分叉步误判（`Final-200 #1982`）

在 `Final-200` 任务 `#1982`（乐杜康白酒整箱 6 瓶）上，两模型前 3 步完全一致：`search_products` → 打开 `775046019255` → 选中 Gold 规格 `整箱六瓶（¥478）`。
- **V9 均衡 GRPO（`seed 42`）**：第 4 步把软参考价误当硬预算，主动降配切换为 `一提两瓶（¥159）` 下单 → `partial_alternative_purchase`（**失败**）。
- **V10 Epistemic GiGPO（`seed 42`）**：保持 `整箱六瓶（¥478）`，查验参数与详情后下单 → `gold_purchase`（**通过**）。

V9-42 在 Final-200 上全部 6 道降配退化题（`#1982, #18700, #19278, #10912, #448, #14197`）与全部 6 道 `repeat_loop` 死循环题（`#15638, #15991, #18790, #19069, #21643, #7506`）均在 V10 GiGPO 上得到修复。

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
# 运行 V10 GiGPO 与 P1/P2/pilot40 核心契约及数学回归测试
python experiments/grpo_recovery/run_delivery_checks.py -q \
  experiments/grpo_recovery/test_v10_gigpo.py \
  experiments/grpo_recovery/test_p1_p2_ablations.py \
  experiments/grpo_recovery/test_pilot40_postprocess.py

# 打印完整 V10 GiGPO 40 步训练配置计划
python experiments/grpo_recovery/v9_ablation.py plan \
  --project upstream --bundle experiments/grpo_recovery/ready-v9 \
  --mode pilot --arm-preset v10_gigpo --run-id v10-plan-check --timeout-seconds 5400
```

**详细报告入口：** [V10 GiGPO 完整报告](project-delivery/v10-gigpo-20261202/REPORT.md) · [P2 双顺序与 FIFO Final-200](project-delivery/p2-seed43-20261202/REPORT.md) · [P1 因果消融](project-delivery/p1-no-policy-zero-20261201/REPORT.md) · [P0 独立盲测](project-delivery/p0-blind-eval-20261130/REPORT.md) · [术语与口径](docs/glossary.md) · [完整实验时间线](docs/experiments.md) · [贡献与面试笔记](project-delivery/08_贡献与简历面试.md)

---

## Limitations

- **V10 GiGPO 目前为单 seed（`seed 42`）**：与同 `seed 42` 的 V9 构成严格单变量算法对照，跨 seed 复验留待后续补充（V9 本身已在 `seed 42` 与 `seed 43` 完成复验）。
- **通用任务延迟与软预算权衡**：V10 在消除 Final-200 死循环（`6 → 0`）与过度降配（`52 → 42`）的同时，软参考价下的 `wrong_purchase`（`20`）与 SFT（`19`）接近、高于 V9-42（`10`）；且 RL 模型的单题推理 P50 延迟高于 SFT（Blind-60 首页 `7.75s` vs `4.35s`）。
- **模拟环境边界**：全部评测基于确定性原生 `ShopSimulator Reward v3`（未运行 LLM Judge，无真实交易）；Blind-60 两个起点共享 20 个未见来源组合。

## 致谢

本项目基于 [veRL](https://github.com/volcengine/verl)、[vLLM](https://github.com/vllm-project/vllm) 与 [ShopSimulator](https://github.com/ShopAgent-Team/ShopSimulator) 构建；初始 SFT 与环境封装改编自 [YYHDBL/shopping-grpo-longhorizon](https://github.com/YYHDBL/shopping-grpo-longhorizon)（已获原作者衍生授权，详见 [SOURCE_PROVENANCE.json](SOURCE_PROVENANCE.json)）。步级状态锚点优势方法参考 **GiGPO**（*Group-in-Group Policy Optimization for LLM Agent Training*, NeurIPS 2025, `arXiv:2505.10978`）。
