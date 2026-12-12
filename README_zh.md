<div align="center">

# Shopping Agent Budget Recovery

**简体中文** · [English](README.md)

面向预算约束多步购物 Agent 的后训练、归因消融与反事实评测

<p align="center">
  <a href="https://huggingface.co/Qwen"><img src="https://img.shields.io/badge/Model-Qwen3.5--2B-4B5563" alt="Model"></a>
  <a href="https://github.com/volcengine/verl"><img src="https://img.shields.io/badge/veRL-0.8.0-0E8A16" alt="Framework"></a>
  <a href="https://arxiv.org/abs/2505.10978"><img src="https://img.shields.io/badge/RL-GRPO%20%2F%20GiGPO-7B61FF" alt="Algorithm"></a>
  <a href="https://github.com/ShopAgent-Team/ShopSimulator"><img src="https://img.shields.io/badge/Env-ShopSimulator%20v2.1-4C78A8" alt="Environment"></a>
  <a href="docs/glossary.md"><img src="https://img.shields.io/badge/Eval-Blind--60%20%26%20Final--200-F59E0B" alt="Benchmark"></a>
</p>

</div>

---

## 背景与研究问题

当购物 Agent 选好规格后才发现超预算，它能返回换购吗？如果两个备选都超预算，它能在核实报价后主动弃购吗？我们在 [ShopSimulator](https://github.com/ShopAgent-Team/ShopSimulator) 中训练 Qwen3.5-2B，并用通用购物任务检查模型是否为省钱而牺牲用户指定的规格。

```text
任务   两种空调压缩机规格均接受（总预算 ≤ ¥1,340）。
       结算页起点已选中方案 A（宝马压缩机）：¥1,480 —— 超预算。

 SFT        buy_now (¥1,480)                                                    -> over_budget_purchase (失败)
 V10 GiGPO  prev_page -> open_product(奔驰压缩机) -> select_option -> ¥1,200 -> buy_now -> verified     (通过)
```

---

## 实验总览

箭头表示各实验使用的起始权重。在线各臂从混合 SFT 出发，离线各臂从常规 SFT 独立训练。

```mermaid
flowchart LR
    Base["常规 SFT（Qwen3.5-2B）"] --> Mix["混合 SFT"]
    Mix --> FIFO["FIFO GRPO"]
    Mix --> P1["均衡 GRPO（关闭失败转零）"]
    Mix --> V9["均衡 GRPO（V9）"]
    Mix --> V10["Epistemic-State GiGPO（V10）"]
    Base --> CE["离线纯 CE"]
    Base --> B["离线独立偏好 B"]
    Base --> C["离线跨预算差分 C"]
    Base --> D["离线同侧约束 D"]
```

---

## 在线主线结果

各在线 RL 实验以同一冻结混合 SFT 为起点。主表采用训练任务顺序 42，每道评测题执行一次并保留完整分母。Blind-60 衡量熟悉类目中的未见来源与未见商品（ASIN）的预算恢复能力。[评测口径](docs/glossary.md)

| 冻结评测面板（完整分母） | 混合 SFT | FIFO GRPO<br>*(顺序 42)* | 均衡 GRPO<br>*(关闭失败转零)* | 均衡 GRPO<br>*(V9, 顺序 42)* | **Epistemic GiGPO**<br>**(V10, 顺序 42)** |
|---|---:|---:|---:|---:|---:|
| **Blind-60 · 首页起点** | 47/60 *(78.3%)* | 51/60 | 51/60 | 52/60 *(86.7%)* | **54/60 (90.0%, +11.7pp)** |
| **Blind-60 · 结算页起点** | 49/60 *(81.7%)* | 52/60 | 52/60 | 54/60 *(90.0%)* | **55/60 (91.7%, +10.0pp)** |
| **Blind-60 · 超预算违规（合计 /120）** | 16 | 9 | 1 | 2 | **0** |
| **开发集恢复 · 首页 (/36)** | 26/36 | 25/36 | 29/36 | 31/36 | **32/36 (88.9%)** |
| **开发集恢复 · 结算页 (/36)** | 27/36 | 28/36 | 30/36 | **32/36** | **31/36 (86.1%)** |
| **旧任务保留 · 首页 (/24)** | 19/24 | **21/24** | 19/24 | 19/24 | **20/24 (83.3%)** |
| **Final-200 · 有效购买 (/200)** | 132/200 | **134/200** | — | 129/200 | **132/200 (66.0%)** |
| **Final-200 · 死循环（`repeat_loop`）** | 1 | 7 | — | 6 | **0** |
| **Final-200 · 部分偏好匹配（`partial_alternative_purchase`）** | 44 | 42 | — | 52 | **42** |

**任务顺序敏感性。** V9 改用顺序 43 后，盲测首页和结算页分别为 `53/60`、`57/60`，Final-200 有效购买为 `133/200`。[P2 顺序复验](project-delivery/p2-seed43-20261202/REPORT.md) · [完整结果图](assets/v10_main_results.png)

- **P1 采样对照**　两臂均关闭原生策略失败转零，训练 40 步。相比 FIFO，均衡采样使恢复组从 `12/80` 增至 `39/80`，盲测超预算购买从 `9/120` 降至 `1/120`，两个起点正确数各自持平。[P1 报告](project-delivery/p1-no-policy-zero-20261201/REPORT.md)
- **V10 与 V9 同顺序对照**　V10 在四个恢复面板共 `0/192` 次超预算购买。Final-200 循环终态从 6 次降至 0 次，原 6 题中有 2 题转为正确购买。[逐题去向](project-delivery/v10-gigpo-20261202/REPORT.md)
- **跨预算一致性（事后分析）**　同一来源在三档预算、两个起点下全部合规的数量从混合 SFT 的 **9/20** 增至 V10 的 **13/20**。原 16 次超预算中，11 次转为合规购买或弃购。[错误迁移与逐题复算](project-delivery/blind60-analysis/REPORT.md)

---

## 在线方法

### 1. 反事实预算数据与混合 SFT

固定两款获准商品或规格，只改变预算，构造可回放的购买、换购、核价后弃购任务。将 72 条恢复示范与 72 条普通购物轨迹混合训练。只监督恢复决策时，开发集结算页和旧任务分别答对 `29/36`、`16/24`，监督全部助手回合时分别为 `26/36`、`19/24`。为保留通用能力，在线实验采用后者。[混合 SFT 对照](experiments/recovery_mix/checks/mix-20261125-1856/REPORT.md)

### 2. 非阻塞双族均衡接纳与奖励规则

均衡采样为普通题和恢复题保留提议机会。动态过滤后，接纳器在同一策略版本内优先补齐缺额族，一类暂缺时允许另一类补满后继续更新。[非阻塞接纳实现](upstream/src/shopping_grpo/training/grpo/group_quota.py#L196)

任一轨迹的购买价格无法由原生 Reward v3 核验时，当前适配器整组丢弃该提示的 4 条轨迹，原生价格有效性优先于恢复合同。[价格过滤适配器](upstream/src/shopping_grpo/training/grpo/adapter/runtime.py#L370) · [CPU 回归测试](upstream/tests/test_approved_tasks.py#L127) · [V10 历史运行与修复说明](project-delivery/v10-gigpo-20261202/REPORT.md)

### 3. Epistemic-State GiGPO

返回搜索页后，商品列表可能相同，模型看到的规格和价格却已改变。Hook 将可见页面、历史选规与报价状态（`checked_offers`，含缺价状态）和守卫重试次数编码为锚点。

同一提示下，锚点需要至少两条轨迹访问，并且折扣回报存在差异。对终局回报做折扣 $R^{\text{step}}_{i,t}=\gamma^{T_i-1-t}R^{\text{ep}}_i$（$\gamma=0.95$），减去锚点内所有访问的平均回报。局部优势按权重 `1.0` 加到对应回合 `response_mask == 1` 的 token 优势上。

<p align="center"><img src="assets/gigpo_mechanism.svg" width="900" alt="GiGPO 第 22 次更新的步级优势合成示例"></p>

第 22 次更新中，任务 `10255` 的 `open_product` 回合优势由 `−0.045833` 加上 `+0.055069` 后变为 `+0.009236`。基于终局反馈的局部优势估计参与了 `1,328/2,017` 个决策回合的优势调节，其中 `1,008` 个在首步之后。[逐步诊断](project-delivery/v10-gigpo-20261202/gigpo-diagnostics.jsonl#L22)

---

## Final-200 案例

**任务 `#1982` · 乐杜康白酒整箱 6 瓶**

两模型前 3 步相同，依次调用 `search_products`、打开 `775046019255`、选中 `整箱六瓶（¥478）`。

- **V9（`seed 42`）**：第 4 步改选低价 `一提两瓶（¥159）` 下单 → `partial_alternative_purchase`（失败）。
- **V10（`seed 42`）**：保持 `整箱六瓶（¥478）`，核验参数与详情后下单 → `gold_purchase`（通过）。

V9-42 上已逐题诊断的 6 道降配退化题（`#1982`、`#18700`、`#19278`、`#10912`、`#448`、`#14197`）在 V10 上全部恢复为 `gold_purchase`。

---

## 离线边界偏好对照

纯 CE 和 B 从同一常规 SFT 权重出发，按相同顺序各训练 44 步。加入独立偏好项后，临界价格探针上的超预算购买从 **27/264 降至 0/264**。完整盲测中，B 在结算页多完成 2 题，在首页少完成 1 题。

C 臂加入跨预算差分后，固定前缀下预算线两侧都生成正确动作的配对数从 B 的 `108/132` 降至 `63/132`。C 和加入同侧约束的 D 均止于阶段 1。[训练对照、动作门控与完整轨迹](project-delivery/offline-preference-20261203/REPORT.md)

---

## 个人贡献与核心代码索引

| 个人贡献 | 实现与证据 |
|---|---|
| 反事实预算任务与混合 SFT | [可执行见证构造](experiments/recovery_mix/build_native.py#L36) · [混合训练数据](experiments/recovery_mix/make_data.py#L48) |
| 非阻塞双族均衡接纳与原生价格过滤 | [均衡提议与接纳器](upstream/src/shopping_grpo/training/grpo/group_quota.py#L196) · [价格过滤适配器](upstream/src/shopping_grpo/training/grpo/adapter/runtime.py#L370) · [P1 匹配对照](project-delivery/p1-no-policy-zero-20261201/REPORT.md) |
| Epistemic-State GiGPO | [状态哈希](experiments/grpo_recovery/gigpo_step_advantage.py#L73) · [步级优势计算](experiments/grpo_recovery/gigpo_step_advantage.py#L130) · [veRL Hook](experiments/grpo_recovery/v10_gigpo_hook.py#L108) |
| 离线边界偏好训练与探针评测 | [损失](experiments/csi_po/csi_loss.py) · [训练器](experiments/csi_po/train_csi_po.py) · [生成探针](experiments/csi_po/run_fixed_prefix_probe.py) · [首回合重判](experiments/csi_po/rescore_turns.py) · [门控指标](experiments/csi_po/eval_csi_metrics.py) |
| 跨预算一致性与错误迁移 | [匿名逐题表](project-delivery/blind60-analysis/decisions.csv) · [按来源复算](project-delivery/blind60-analysis/analyze.py) |

---

## 复算评测结果

在仓库根目录用 Python 标准库复算两组已保存的评测结果。输入为脱敏后的动作与终态。[离线代码与数据说明](experiments/csi_po/README.md)

```bash
python experiments/csi_po/verify_dev22.py
python project-delivery/blind60-analysis/analyze.py
```

<details>
<summary>在线训练的 CPU 回归测试与配置预检</summary>

```bash
# 1. 运行价格过滤、GiGPO 与 P1/P2/pilot40 的 CPU 回归测试
python experiments/grpo_recovery/run_delivery_checks.py -q \
  upstream/tests/test_approved_tasks.py \
  experiments/grpo_recovery/test_v10_gigpo.py \
  experiments/grpo_recovery/test_p1_p2_ablations.py \
  experiments/grpo_recovery/test_pilot40_postprocess.py

# 2. 从 V9 归档构建含价格过滤修复的训练包，并打印 V10 40 步执行计划
python experiments/grpo_recovery/build_v9_bundle.py
python experiments/grpo_recovery/v9_ablation.py plan \
  --project upstream --bundle experiments/grpo_recovery/grpo-recovery-v9-native-price-filter \
  --mode pilot --arm-preset v10_gigpo --run-id v10-plan-check --timeout-seconds 5400
```

</details>

**分阶段报告**　[V10 GiGPO](project-delivery/v10-gigpo-20261202/REPORT.md) · [P2 顺序复验与 FIFO Final-200](project-delivery/p2-seed43-20261202/REPORT.md) · [P1 采样消融](project-delivery/p1-no-policy-zero-20261201/REPORT.md) · [P0 独立盲测](project-delivery/p0-blind-eval-20261130/REPORT.md) · [术语与口径](docs/glossary.md) · [实验时间线](docs/experiments.md) · [离线评测](project-delivery/offline-preference-20261203/REPORT.md)

---

## Limitations

- V10 的对照覆盖任务顺序 42 的整套步级优势估计，`checked_offers` 的独立作用尚待消融。[V10 报告](project-delivery/v10-gigpo-20261202/REPORT.md)
- Blind-60 两个起点共享 20 个来源组。评测按模拟器的冻结规则判分，各起点分别报告完整分母。[评测口径](docs/glossary.md)

---

## 致谢

本项目基于 [veRL](https://github.com/volcengine/verl)、[vLLM](https://github.com/vllm-project/vllm) 与 [ShopSimulator](https://github.com/ShopAgent-Team/ShopSimulator) 构建；初始 SFT 与环境封装改编自 [YYHDBL/shopping-grpo-longhorizon](https://github.com/YYHDBL/shopping-grpo-longhorizon)（已获原作者衍生授权，详见 [SOURCE_PROVENANCE.json](SOURCE_PROVENANCE.json)）。步级状态锚点优势参考 **GiGPO**（*Group-in-Group Policy Optimization for LLM Agent Training*, NeurIPS 2025, `arXiv:2505.10978`）。
