# P2 独立验证协议与 dry-run 入口

> 状态：**协议预注册完成，尚未执行任何外部验证**。入口只做本地 dry-run 校验，不训练模型、
> 不调用外部接口、不采集或生成比赛数据、不生成视频、不 commit/push。
>
> 运行日期：2026-11-24（Asia/Shanghai）。对象是 A05、Dapan 独立捕获数据、专家六层决策栈。
> 本协议不改变部署，也不把既有代理指标升级为胜率或决策质量证据。

## 1. 目标、证据层级与完成定义

P2 要回答的是：**现有 A05 与六层栈是否能在真正隔离的未来数据上，保持可复现的行为侧能力；
Dapan 新捕获数据是否提供真实的标签与聚类结构；专家盲测是否能识别七类信息、Level-K 推理、
逐层消融、价值校准、对手分布和系列赛规划。** 三个验证块各自独立，不能互相借证据。

证据只允许分为：

| 层级 | 含义 | 当前是否可宣称 |
|---|---|---|
| A 行为一致性 | 命中教练/专家选择、Top-k、概率 NLL | 仅在各块自己的隔离数据上 |
| B 决策质量 | 经结果或独立专家协议支持的价值/反事实 | 需对应闸门；不能由 A 自动推出 |
| C 实战/系列赛收益 | 前瞻训练赛、随机化试验或合法在线评估 | 本协议不提供 |

**P2 的完成定义**：三块各自的输入 manifest、冻结版本和测试数据都通过 dry-run；按协议完成
真实评估/盲测/消融并产出逐簇配对结果、置信区间和 Holm 校正；缺失输入明确记 BLOCKED。
dry-run 成功、代码可运行、旧结果显著都**不等于** P2 完成。

默认 dry-run 故意不声明“就绪”：它验证冻结协议本身，同时把尚未提供的未来窗、独立捕获
与专家标注包列为 `BLOCKED` 输入。此时 `protocol_ok=true`、`input_readiness=false`，退出码 3。
只有提供真实输入 manifest 后，入口才检查本地文件/哈希并报告就绪；这仍不证明数据真实。

## 2. 全局规则（结果前锁定）

### 2.1 预注册与冻结

1. 第一次查看任何未来窗结果前，生成 `P2-VALIDATION-v1.0-<UTC timestamp>` manifest，冻结：
   协议哈希、入口哈希、代码 commit、数据快照哈希、窗口、队伍/账号集合、seed、候选池、
    estimand、效应阈值、检验族、bootstrap 参数、模型/特征/关系表版本、标注方案与答案密钥哈希。
2. manifest 只能追加修订；改窗口、阈值、估计量、删簇、换模型、换标签均是新协议修订，
   不得覆盖原修订或把已看结果重新标成盲测。
3. 模型权重、代码、prompt、关系知识、特征 schema 在窗口开始前冻结。训练/验证数据截止时间
   必须严格早于窗口起点；静态知识快照也必须在该截止时间可得。
4. 所有标签、真实分路、rating 快照、赛后结果按 `available_at` 分开保存。预测与评分代码
   只能访问 `available_at <= decision_at` 的字段；事后标签只进入评分侧。

### 2.2 时间、队伍与版本隔离

- 时间是主隔离轴：每个未来窗必须完整结束并封存后才可评分，不能滚动一天看一天结果后
  继续调参。推荐至少三个连续、互不重叠的窗口；不足三个只能报告单窗，不得称“多个未来窗”。
- 训练/调参队伍与评估队伍不相交；同一系列赛不能跨窗。每个 manifest 提供已知训练队伍清单
  `train_teams`，入口检查各窗 `evaluation_teams` 与其不相交，并检查窗口之间 evaluation 队伍
  的重叠率不超过 20%。若必须做队伍留出（LOTO），另立明确的检验族，不能与时间窗结果混为
  同一证据。
- `series_id` 是最小聚类单位；`series_id` 包含其中所有 game。`team`、`coach`、`player/account`
  不得跨 train/test 身份复用。缺少真实 identity 的匿名 id 不能解决重复账号问题。
- 每个窗口记录比赛版本/patch、规则、赛制与可用英雄表。窗口内版本变更需分层；跨版本汇总
  不得抹掉变化。不同规则集（KPL global BP / training room / ranked / fearless / G7 blind）
  不得混池，G7 盲选允许镜像且全局 BP 不适用，必须单列。

### 2.3 候选池与固定 seeds

- A05 与所有逐手预测臂统一 `full_legal_pool`（代码常量 `full_legal_pool`）：候选为当前规则下
  全部合法英雄，不用 Top-15 union、教练动作并集或部署 selector 候选冒充全池。
- 预测输出必须给完整合法池上的概率、排名、Top-k 与 mask 摘要；非法质量必须为 0，概率
  归一化误差 ≤1e-8。最终阵容反推的顺序、无显式逐手字段的重建、同队连选块内人为排序
  都不得作为未来窗逐手 ground truth。
- 训练 seeds 固定为 `[42,43,44,45,46,47,48,49]`，bootstrap seed=`20261124`，样本数 `5000`，
   Holm α=`0.05`。不得新增 seed 后挑最好几个。随机算法须报告单 seed 与汇总结果。

### 2.4 统计口径

1. **层级 cluster bootstrap**：先按最大依赖簇重采样（A05/Dapan 通常为 series/game cluster；
   账号或教练可作为更外层稳健性检查），簇内所有决策、标注者和相关指标一起重采样。
   配对臂必须使用同一组簇抽样。不能对决策行做 iid bootstrap。
2. 每个 estimand 给出点估计、95% percentile CI、簇数、有效样本数。比例另给 Wilson 区间；
   seed 间差异另给 mean±sd，不能把 seed 当独立样本膨胀 n。默认重采样 `5000` 次；≤200 个簇时
   用 `10000` 次。CI 与 TOST 必须用同一批重采样簇，Holm 校正与重采样相互独立。
3. **Holm step-down** 在预注册检验族内控制 FWER。主检验族：A05 三个窗的 A05−A01 Top-3；
   Dapan 三个 estimand 的对应效应；专家块的 pairwise 主比较。次要探索结果明确标 EXPLORATORY，
   不得借 Holm 显著性升级结论。
4. **最小有意义效应（SESOI）与等价检验**：每个主 estimand 在看结果前写死 `margin`。低于
   margin 的业务差异不追。优越性检验关注 CI 下界是否超过 +margin；等价检验用两个单侧
   TOST 区间，要求 90% CI 完全落在 `[-margin,+margin]`。未通过优越性也未通过等价只能记
   inconclusive，不能写成“无差异”或“无效”。

## 3. A05：多个真正未来窗的预注册入口

### 3.1 设计

A05 仍与同 seed、同训练截止、同特征/as-of、同候选池的 A01 频率基线配对。主 estimand 为：

```text
ΔTop3_w,s = mean_{i in series in window w, seed s}
            [1(coach_action_i in A05_top3_i) - 1(coach_action_i in A01_top3_i)]
```

estimand 是行为一致性，不是胜率。先按 series 聚合成配对差，再做层级 bootstrap；八个 seed
先各自估计，再对 seed 求均值并报告离散度。禁止只看最好 seed。

### 3.2 未来窗规格

下面是**候选窗口**，不是已存在的数据。首次开跑前必须选择至少三个连续真实完成的窗口，
填入 manifest；不允许从旧 blind 集中重命名或回填。

| 窗 | 起点（含） | 终点（不含） | 数据截止 | 版本/队伍要求 |
|---|---|---|---|---|
| W1 | 2026-12-01 | 2027-01-01 | < 2026-12-01 | 完整真实逐手序列；记录 patch 与赛制 |
| W2 | 2027-01-01 | 2027-02-01 | < 2027-01-01 | 与 W1 队伍/系列赛隔离；版本分层 |
| W3 | 2027-02-01 | 2027-03-01 | < 2027-02-01 | 与 W1/W2 队伍/系列赛隔离；版本分层 |

- 每个窗独立预注册和封存。允许在同一协议下追加 W4+，但不能因前三窗结果不好而替换某窗。
- 每窗至少 30 个独立系列赛/200 个可验证决策点；未达到只报描述统计与“功效不足”。
- 版本重叠、队伍重叠、系列赛跨窗、训练截止晚于窗口、预测时用到赛后信息均直接 FAIL。
- 旧 2026-11 BLIND、FINAL、R1–R3、8-seed 稳定性结果只能作为历史背景，不能充当 W1–W3。

### 3.3 预注册判据

- SESOI=`0.02`（Top-3 绝对差 2 个百分点）。主假设 H_A：三个窗的 ΔTop3 均 >0.02，
  且各自 Holm 校正后 CI 下界 >0.02。
- 辅助等价假设 H_Aeq：对每个窗检验 ΔTop3 是否落在 `[-0.02,+0.02]`。只有优越性失败且
  TOST 通过才可写“在该窗无有意义差异”；CI 跨边界则写“不确定”。
- seed 稳定性：8/8 seed 点估计同号才可写“跨 seed 方向稳定”；否则标 `SEED_FRAGILE`。
- 负结果按“条件不成立 / 方法错误 / 信息缺失”归类。Top-k 改善但 NLL 恶化需单独报告，
  不得用 Top-3 单独支持概率模型或部署结论。

### 3.4 A05 dry-run 必须提交的输入

```yaml
protocol_id: P2-VALIDATION-v1.0
a05:
  baseline: A01
  seeds: [42,43,44,45,46,47,48,49]
  candidate_policy: full_legal_pool
  bootstrap: {cluster: series_id, resamples: 5000, seed: 20261124}
  multiplicity: {method: holm, alpha: 0.05}
  sesoi_top3: 0.02
  windows:
    - id: W1
      start: "2026-12-01"
      end: "2027-01-01"
      training_cutoff: "2026-11-30T23:59:59+08:00"
      version: "<patch-id>"
      ruleset: kpl_global_bp
      team_disjoint_from: []
      train_teams: ["<training-team-id>"]
      evaluation_teams: ["<held-out-team-id>"]
      series_count: 30
      decision_count: 200
      data_manifest: {path: "<local-data>", sha256: "<data-sha>", game_order_source: explicit_event_log}
      model_manifest: {code_commit: "<sha>", a05_sha256: "<sha>", a01_sha256: "<sha>"}
```

实际数据文件还需逐 game 提供真实 `team_label`、`series_id`、`decision_at`、`available_at`、
`action`、完整合法候选、`coach_action_order_source` 与冻结模型输出。`data_manifest.sha256`
必须能被入口校验；dry-run 只读取该 JSON sidecar 中的隔离/簇/计数声明，不读取比赛内容，
也不生成它。sidecar 需含 `window_id`、`training_cutoff`、`window_start`、`window_end`、
`game_cluster_column`、`account_cluster_column`、真实两队标签字段、`series_ids`、`series_count`、
`decision_count`、`game_count`、`cluster_disjointness`（`series_ids_vs_other_windows` 与
`game_cluster_ids_vs_other_windows` 均声明 `declared_disjoint`）、`train_teams`、`evaluation_teams`
与 `game_order_source=explicit_event_log`。真实簇级不交集仍需数据方审计，不能由声明代替。

## 4. Dapan：真正独立捕获的数据契约

### 4.1 独立性定义

“独立捕获”不是换一个文件名，也不是把旧 `peak`/`fresh` 数据重新 join。必须满足：

1. 新捕获的 game 不在 KPL 训练/验证/旧 blind/A05 未来窗中；捕获账号、设备、会话和 selection
   规则独立记录。捕获账号不能只看自己胜局后上报，否则样本选择依赖结果。
2. 同一 game 的 10 名玩家记录合并为两个**真实 team label**，并提供 blue/red/camp 映射。
   `target_won` 是抓取账号视角，不是队伍胜负；`winCamp` 必须按 battle 层核对，不能从
   match 层固定队名或阵营推断。
3. 所有玩家行共享稳定的 `game_cluster_id`；同一真实账号跨局共享 `account_cluster_id`。
   `account_cluster_id` 需由数据方提供稳定、去标识化映射，不能只用当局哈希。重复局按
   `(gameSeq, gameSvr, relaySvr)` 或官方 game id 去重，冲突标签整局丢弃。
4. 赛前 rating/分数必须在 BP 开始前采集并带 `captured_at`。`masterScore` 已知含赛后
   +12.98/−11.49 增量，**禁止作为 rating 特征**；Elo、胜负、`target_won`、`winCamp`、
   `gameresult`、赛后统计也只能进入结果侧。任何 `available_at > decision_at` 的特征直接 FAIL。
5. 捕获协议记录账号覆盖、抓取频率、成功/失败/跳过局、selection 规则与时间窗。无法证明
   近似随机/全量捕获时，只能报告“该捕获队列描述统计”，不得外推大盘。封存 selection/coverage
   审计并提供 `selection_audit_sha256`；入口只检查声明，不把声明当成真实性证明。

### 4.2 最小数据 schema

| 字段 | 要求 |
|---|---|
| `capture_id`, `captured_at`, `source_version` | 每次捕获可追溯；时间带时区 |
| `game_id`, `game_cluster_id`, `series_id` | 游戏级簇；系列赛可空但不得伪造 |
| `team_label_blue`, `team_label_red` | 真实两队身份；同队 5 行一致，两队不同 |
| `account_cluster_id`, `player_slot`, `camp` | 稳定账号簇 + 逐局阵营/槽位 |
| `decision_at`, `step`, `action_type`, `hero_id` | 真实 BP 顺序；不可从同队连选块伪造 |
| `pre_bp_rating`, `rating_captured_at`, `rating_source` | 赛前值；赛后 rating 分离存放 |
| `as_of_features` | 每个特征带来源与 `available_at`；截止后字段禁止 |
| `team_win`, `win_label_source`, `win_available_at` | 仅结果侧；由真实 team/camp 映射得到 |
| `patch`, `ruleset`, `mode`, `queue` | 版本与规则隔离 |

入口校验 schema、时间、阵营/队伍一致性、去重与禁入字段；不校验外部真实性。数据方需另附
捕获审计与账号/游戏簇覆盖报告，才能把 dry-run PASS 升级为独立捕获 PASS。

### 4.3 三个 estimand 与效应门槛

三者都是预注册主 estimand，必须分别报告，不能合成一个“推荐质量分”。

| estimand | 定义 | 建议 SESOI / 方向 | 必要设计 |
|---|---|---|---|
| **style（风格）** | 控制 patch、合法池、阶段后，模型对真实 team 下一手分布的增益（ΔTop-3 或 ΔNLL） | Top-3 +0.02；NLL −0.02 | train/test team 与 account cluster 不重叠；队伍级配对/留出 |
| **counter（克制）** | 在真实可见对手前缀上，counter 证据相对无 counter 基线的增量 | Top-3 +0.02；NLL −0.02 | 方向定义预先锁定；只允许决策时可见 counter 表 |
| **win（胜负）** | 只用赛前 rating/as-of 特征预测真实 team win 的校准与区分度 | AUC +0.02；Brier 改善至少 0.005 | 不做把胜负当 BP 输入的循环模型；按 game/account 双层簇 |

- style/counter 的“优越性”要求 Holm 后 CI 超过对应 SESOI；若只排除 0 但未超过 SESOI，
  只能记“统计显著但业务效应未达门槛”。
- win 的 Brier/NLL 用于校准，AUC 用于区分；校准改善不能替代区分，反之亦然。低 AUC 但校准
  好不是价值模型可信。用于搜索前仍需通过独立价值闸门。
- 三个 estimand 的 bootstrap 都以 game cluster 为主、account cluster 为外层敏感性；
  同一 game 的 10 行不得拆到不同重采样簇。

### 4.4 Dapan dry-run 输入

```yaml
dapan:
  capture_id: "<new-capture-id>"
  data_manifest: {path: "<local-data>", sha256: "<sha>", captured_at: "<UTC>"}
  independent_from: [kpl_train, kpl_val, old_blind, a05_windows]
  selection_audit_sha256: "<capture-selection-coverage-audit-sha256>"
  real_team_labels: true
  cluster_columns: [game_cluster_id, account_cluster_id]
  pre_bp_rating: {field: pre_bp_rating, captured_at_field: rating_captured_at}
  forbidden_post_game_fields: [masterScore, target_won, winCamp, gameresult, post_game_rating]
  estimands:
    style: {metric: top3, sesoi: 0.02, comparison: with_team_style_vs_without}
    counter: {metric: top3, sesoi: 0.02, comparison: counter_vs_no_counter}
    win: {metric: brier, sesoi: 0.005, comparison: rating_asof_vs_base_rate}
  bootstrap: {cluster: game_cluster_id, outer_cluster: account_cluster_id,
              resamples: 5000, seed: 20261124}
```

## 5. 专家 / 六层栈：series-disjoint 盲测契约

### 5.1 盲测单位与隔离

- 单位是**整个系列赛**，不是同一系列赛里的单局或决策点。同一 `series_id` 的题目、复盘、
  标注、pairwise 比较不能跨 train/calibration/test；同一队伍/教练的系列赛尽量整体留出。
- 至少有 30 个独立 test 系列赛、每系列赛至少 4 个关键决策点；优先覆盖不同 patch、BO5/BO7、
  先后手与 G1/后期局。G7 盲选单列。
- 盲测材料只含决策时可见信息。文件名、队名、日期、模型名、版本号、来源臂、生成方式、
  专家身份等可泄漏字段全部匿名化；随机选项顺序与题序在封卷时固定并记录。
- 测试集和答案密钥在首位标注者提交前封存。模型/prompt/六层栈权重冻结；不能用标注反馈
  改 prompt 后仍在同一 test 上复测。开发集与 test 集系列赛完全不相交。

### 5.2 七类信息与 L0–L4 标签

七类信息沿用需求定义，标注为“存在 / 缺失 / 不适用”，并写证据与置信度：

1. 意图信号：ban/pick 在针对什么、锁定哪条路；
2. 信息暴露：这个动作向对手暴露/隐藏了什么；
3. 组合状态：已成型组合、反占有、配套件所有权；
4. 阵容缺口：前排/输出/控制/前期/后期缺口；
5. 真实分路：从阵容推断的位置与摇摆，而非英雄静态标签；
6. 跨局资源：后续局可用性、ban 预算、系列赛机会成本；
7. 对手信念：对手被引导相信什么，伪装/欺骗是否成立。

Level-K 标签与七类信息分开标注：

| 标签 | 含义 | 判定要求 |
|---|---|---|
| L0 | 频率/静态基线 | 未利用特定对手或后续结构 |
| L1 | 针对 L0 | 预判对手 ban/抢 L0 强点并提前/隐藏 |
| L2 | 针对 L1 | 预判对手知道我要抢，处理伪装/反欺诈 |
| L3 | 跨局逆向归纳 | 从后续局资源/ban 预算倒推当前动作 |
| L4 | 对手状态/让子 | 根据对手状态/强弱选择放弃或诱导 |

每题还需记录 `decision_quality`（好/可接受/差/不可判）、`counterfactual_alternative`、
`reason_quality` 与 `source_hidden` 检查。L0–L4 不是互斥事实标签：同一个决策可以有多种
推理，但主标签唯一；多标签与冲突必须保留并报告。

### 5.3 多标注者一致性

- 至少 3 名互相独立、盲态的标注者；其中至少 2 名领域专家。先在不属于 test 的系列赛上
  用统一 codebook 培训并计算校准一致性，达标后才开 test。
- 每道 test 题至少 2 人独立标注，10%–20% 重复题用于估计标注者内一致性；分歧由第三人
  仲裁，但不得用系统输出作为“标准答案”。
- 七类信息多标签用 Krippendorff α（nominal，可另报 IOC）；L0–L4 用 ordinal α 或加权 κ；
  pairwise 偏好用 Krippendorff α。预设 α≥0.67 为可用，0.60–0.67 为边缘，<0.60 说明
  codebook/标签不足以支撑结论。仲裁前后的分歧率必须同时报告。
- 专家本身不是绝对真理；一致率只说明标注可靠性。最终 pairwise 以多数/预先写死的聚合
  规则生成，不能挑某个标注者的意见。
- 标注包封存后提供 `attestation_sha256`：哈希绑定盲态标注、一致性计算、仲裁记录与 pairwise
  答案。入口只检查声明，不读取答案，也不证明 attestation 内容真实。

### 5.4 人类 pairwise 与逐层消融

 pairwise 主比较为“六层完整栈 vs L0 基线”，候选来自同一步合法池，双盲、左右随机、允许
平局。以系列赛为簇估计偏好率与差值；随机基线为 0.5，需报告平局率、弃权率与一致性。

```text
偏好 estimand = P(expert prefers full stack over L0) - 0.5
SESOI = 0.10（10 个百分点）
```

只有 Holm 后 CI 下界 >0.10 才可写“专家偏好达到有意义门槛”。CI 完全落入 ±0.10 才可写
“未发现有意义偏好差异”。pairwise 不能证明真实胜率提升。

消融必须逐层进行并共享同一 test 系列赛：

| 臂 | 移除内容 | 目的 |
|---|---|---|
| full | 无 | 完整六层栈 |
| −knowledge | 结构化知识/组合/counter 先验 | 知识层增量 |
| −value | 局面价值/校准 | 价值层增量 |
| −opponent | 对手策略与 NLL 信念 | 对手层增量 |
| −search | MCTS/交替推演 | 搜索层增量 |
| −series | 跨局资源/series DP | 系列赛层增量 |
| L0 | 仅频率/静态基线 | 总增益参照 |

- 每个消融都是 full 与该臂的配对比较，不能把各层独立增益相加当总增益。
- 主比较族为 full vs L0、full vs 各单层消融；Holm 校正。任何移除后显著变差才支持该层
  有增量；若 full 与 L0 无可辨别差异，则不得宣称六层栈整体有效。
- 解释文本只评“是否忠于已观测信息与标签”，不用流畅度冒充正确性。不得让评审看到
  full 臂生成的“价值提升”故事后影响其 pairwise 选择。

### 5.5 价值、对手与零和/系列赛判据

这些是六层栈的机制闸门，结果必须与专家 pairwise 分开报告：

1. **value 校准**：用独立未来系列赛的真实 team win 校准代理价值。报告 Brier、log loss、
   ECE（10 个等频 bin）、可靠性曲线与按 patch/赛制分层。校准通过门槛预设为 ECE≤0.05 且
   Brier 不劣于赛前基础率 +0.005；不满足只能写“代理未校准”。AUC/校准不能从 pairwise
   推出。
2. **opponent NLL**：在真实按阵营标注的“对手下一手”上，报告 full-legal-pool NLL、
   Top-3 与基线差；必须使用决策时可见前缀和 series-disjoint test。SESOI=`0.02` nats；
   Holm 后 CI 上界 <−0.02 才算有意义改善。用行动方下一手冒充对手响应直接 FAIL。
3. **MCTS 交替零和**：树中双方严格交替，收益以蓝方胜率为正、红方为其负；合法 mask 覆盖
   ban/pick 与全局/fearless 规则。搜索价值与评判价值分离，报告利用度/best-response 或
   固定对手池 exploitability、非法率、归一化误差与模拟预算曲线。代理奖励下的 exploitability
   改善不能写成真实博弈优势。
4. **series DP**：递推 `V(a,b)=p_{a+b}V(a+1,b)+(1-p_{a+b})V(a,b+1)`，终态正确；
   后续局 p 与资源池必须来自冻结 as-of 模型。报告 vs flat-future/marginal 的配对差、资源
   约束一致性与概率和为一。若 p 未校准，只能称“DP 递归机制通过”，不能称最优系列赛策略。

### 5.6 专家块 dry-run 输入

```yaml
expert_stack:
  series_cluster_column: series_id
  test_series_min: 30
  decisions_per_series_min: 4
  information_classes: [intent, exposure, combo, gap, real_lane, resource, opponent_belief]
  level_k_labels: [L0, L1, L2, L3, L4]
  annotators_min: 3
  expert_annotators_min: 2
  repeat_fraction: 0.15
  agreement: {alpha_min: 0.67, method: krippendorff}
  pairwise: {sesoi: 0.10, comparison: full_stack_vs_L0, blind: true}
  attestation_sha256: "<blinded-annotations-agreement-pairwise-sha256>"
  ablations: [knowledge, value, opponent, search, series]
  mechanism_gates:
    value: {ece_max: 0.05, brier_margin: 0.005}
    opponent_nll: {sesoi: 0.02, direction: lower_is_better}
    mcts: {alternating_zero_sum: true, illegal_rate_max: 0, probability_error_max: 1e-8}
    series_dp: {calibrated_p_required_for_quality_claim: true}
  manifest: {code_commit: "<sha>", answer_key_sha256: "<sha>", test_manifest_sha256: "<sha>"}
```

## 6. 当前缺失输入与阻塞规则

截至 2026-11-24，以下是协议/入口层面的状态，不代表外部数据不存在；dry-run 不会代替真实性审计。

| 输入 | 当前状态 | 阻塞后果 |
|---|---|---|
| A05 W1–W3 完整未来窗、真实逐手顺序、版本/队伍清单 | **未提供**；旧 BLIND 仅 2026-11 单窗 | 不能宣称多个未来窗泛化 |
| A05/A01 冻结权重与 manifest、训练截止证明 | 需正式运行前提供/锁定 | 不能开跑正式 A05 验证 |
| Dapan 新独立捕获 game/account 簇、真实 team label、selection 审计 | **未提供**；旧 fresh 需 join peak，且仅部分可还原队伍胜负 | 不能称独立捕获 |
| Dapan selection/coverage 审计的封存哈希 | **未提供** | 无法确认捕获选择规则与覆盖率 |
| Dapan BP 前 10 人 rating 快照与时间戳 | **未提供**；`masterScore` 是赛后分 | win estimand 与赛前实力特征 BLOCKED |
| 七类信息/L0–L4 codebook、≥3 标注者（≥2 专家）、test 系列赛答案密钥 | 需求文档已有定义，正式标注包未提供 | 不能做一致性或 human pairwise |
| 标注/一致性/仲裁/pairwise 的封存 attestation | **未提供** | 不能宣称专家盲测输入已就绪 |
| 六层栈冻结版本、逐层消融产物、独立校准/对手 NLL/MCTS/DP 输入 | 未作为本协议输入提供 | 六层栈质量结论 BLOCKED |
| 前瞻训练赛或合法在线实验 | 未提供 | 不宣称实战/胜率收益 |

### 不得用旧数据冒充的规则

1. 旧 KPL/FINAL/R1–R3/2026-11 BLIND/8-seed 结果不能改名成未来窗；同一样本重复 bootstrap
   不能增加独立性。
2. 旧 `peak_bp_fresh` 与 `peak` 的重叠、join 还原、账号视角 `target_won` 不能冒充新独立捕获；
   同一 game 的 10 行不是 10 个独立样本。
3. `masterScore`、赛后 Elo/rating、胜负、`winCamp`、`gameresult`、赛后经济/推塔/分钟曲线
   不得进入 BP 时特征；91m 当日快照回填历史也禁止。
4. 最终 10 人阵容按模板重建的顺序、静态英雄分路、队伍固定阵营、无逐手字段的 list 顺序
   不得冒充真实逐手标签或真实分路。
5. 代理 V、meta 胜率、exploitability、专家 pairwise、Top-k 都不能互相替代真实胜率证据。
6. 缺少输入写 `BLOCKED`，不能填 0、用旧值、造随机样本或把“未观察到”写成“证明为零”。

## 7. dry-run 入口

入口：[`research/experiments/independent_validation.py`](../research/experiments/independent_validation.py)。
单测：[`tests/test_independent_validation.py`](../tests/test_independent_validation.py)。

```bash
# 仓库根目录；不读取/生成比赛数据，不训练，不联网
python research/experiments/independent_validation.py --dry-run
python research/experiments/independent_validation.py --dry-run --strict
python research/experiments/independent_validation.py --dry-run --manifest <protocol-manifest.yaml>
python -m pytest tests/test_independent_validation.py -q
```

入口只做：

1. 校验三块协议的预注册字段、窗口顺序/最小数量、训练截止、队伍/系列赛隔离声明；
2. 校验 full-legal-pool、固定 seeds、层级 bootstrap、Holm、SESOI 与 estimand；
3. 校验 Dapan 真实 team label、game/account cluster、rating 时间与禁入的 post-game 字段；
4. 校验七类信息、L0–L4、series-disjoint、多标注者、pairwise 与六层机制门槛；
5. 检查 manifest 引用的本地文件是否存在、SHA-256 是否匹配，并读取 A05/Dapan JSON sidecar
   的隔离/簇/计数声明；不读取比赛内容；
6. 输出 `protocol_ok`、`input_readiness`、`errors`、`warnings` 与逐项 `checks`。

退出码：`0`=协议通过且所有声明输入就绪；`2`=协议错误；`3`=结构通过但真实输入未就绪。
default dry-run 在当前仓库返回 3：这是预期的“协议已落地、验证被真实输入阻塞”，不是失败。
即使本地 sidecar、哈希与标注 attestation 都齐，入口仍要求 A05 簇级不交集审计与专家标注/
pairwise 真实性确认；`READY_FOR_SEPARATE_EXECUTION` 只能由后续正式执行门在完成这些外部审计后
授予，本 dry-run 不伪造 ready。
`--strict` 将输入未就绪也视为非零；它仍然不会抓数据或调用接口。

dry-run PASS 只证明声明与文件哈希一致，**不证明**捕获真实、无选择偏差、标注可靠或结果有效。
正式执行必须另行实现只读评分/训练入口，并在结果前封存 manifest；本入口没有正式运行模式。
