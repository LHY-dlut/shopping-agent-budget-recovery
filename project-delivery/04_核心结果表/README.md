# 核心结果表与原始快照

- grpo20-paired.csv：冻结ChatV5三面板，SFT与GRPO逐面板比较；合同正确率与native strict-gold分列。
- sft-mix-by-cell.csv：11月25日混合SFT，新36/已观察66均为checkout；预算条件单列。
- signal-summary.csv / unverifiable-rollouts.csv：原20步、V7、V8信号构成及6条异常。
- gpu-device-samples.csv：已有5秒设备测量，时间轴各自归零。
- evidence/：只读来源的JSON快照，不含模型权重；不是新执行。

原始输入相对workspace路径与SHA见归档验收。快照保留历史字段：例如旧manifest的NOT_RUN是构建时状态，最新是否实测以实验台账对应run和真实训练记录为准。不要把缺失home面板的null写成0分，不合并首页与checkout。
