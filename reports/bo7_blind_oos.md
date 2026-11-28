# 纯 OOS 完整 BO7 全局 BP 盲测（2026-11-19）：v29np vs 无策 D4.0

> 补齐项目最关键的证据短板：此前完整 BO7 盲测（[bo7_blind_20261119.md](bo7_blind_20261119.md)）
> 用 2026-10 比赛，处于/接近训练时窗、非纯 OOS。本轮用 **2026-11 总决赛期比赛**
> （selector 的 OOS 边界之后，归档截止 2026-10-27 之后），做**真正的 OOS** 完整 BO7 全局 BP 验证。

测试日期：2026-11-19
网站：`https://wucebp.top/`（Pro 3.0 / D4.0，网页接口 `/api/ai/decide`）

---

## 1. 方法（与 10 月轮一致，仅换 OOS 数据）

- 数据：本地 archive 中 **8 场 2026-11 BO7 系列赛**（11-01~08，总决赛期），
  共 44 局、880 个决策状态；其中 **845 手双方均有候选输出，可配对**；
  均在 selector 的 OOS 边界之后；
- **完整全局 BP**：逐局重放，`blue_used/red_used` 跨局 Fearless 累积，`game_index`、`series_score` 随局更新
  （例：2026110101 从 g1 可用池 124 收缩到 g6 约 79）；
- 无策侧：实时调 `/api/ai/decide`，传 `seriesUsage`（系列赛双方已用）、`usedHeroes`、
  `seriesRoundNumber`（局号）、当前局内 picks/bans、aiSide；
- 我方侧：当前部署 v29np（ban=v29 attention，pick=v29np MLP），forward serve 路径打分，
  unknown-player embedding（与部署路径及无策侧信息对等）；
- 指标：**与教练实际 BP 决策的一致率**（Top-1/Top-3），不是胜率；
- **配对口径**：880 手中，Wuce 有 **35 手 `top=[]`**，其中 **1 手同时记录
  `err=<HTTPError 502: 'Bad Gateway'>`**；按报告阶段规则，这些手未进入双方配对。
  我方 880 手均有 `top`，故共同配对集为 **845 手**。这是 **Wuce 响应缺候选导致的未配对**，
  **不是非法动作过滤**；原始状态与 JSON 均不改写。

## 2. 结果（845 共同配对决策，纯 OOS）

| 完整 BO7 全局 BP（OOS） | 整体 Top-1 | 整体 Top-3 | Ban Top-3 | Pick Top-3 | g1 Top-3 | g2-7 Top-3 |
|---|---:|---:|---:|---:|---:|---:|
| 无策 D4.0 | 14.1% | 23.6% | 22.6% | 24.5% | 32.3% | 21.5% |
| **ours v29np（当前部署）** | **16.3%** | **35.6%** | **36.7%** | **34.5%** | **41.1%** | **34.4%** |
| 差（ours − D4.0） | +2.2pp | **+12.1pp** | +14.1pp | +10.0pp | +8.8pp | +12.9pp |

配对 bootstrap（整体 Top-3，ours − D4.0）：按当前脚本的**系列赛聚类 bootstrap**
（8 clusters、4,000 次、seed=11）在未改动的 raw JSON 上重算，
`+12.07pp, 95% CI [+9.88, +14.31]`，不跨 0。
[bo7_blind_oos.json](bo7_blind_oos.json) 所存的 `[+8.64, +15.62]` 是旧
**decision-level** 历史口径；它忽略系列内相关，CI 过窄，不再作为主 CI。
原始 JSON 保持不动。

**与 in-sample 轮对比**：

| 轮次 | 数据 | ours Top-3 | 无策 Top-3 | 差（ours−无策） | CI（系列聚类） |
|---|---|---:|---:|---:|---|
| 10 月轮（in-sample 边缘） | 2026-10，11 场 | 36.9% | 22.2% | +14.7pp | [+12.1,+17.1] |
| **11 月轮（纯 OOS）** | 2026-11，8 场 | **35.6%** | **23.6%** | **+12.1pp** | **[+9.9,+14.3]** |

**敏感性：880 全量 vs 845 共同子集**

| 口径 | Wuce n | ours n | Wuce Top-1 | ours Top-1 | Wuce Top-3 | ours Top-3 | Top-3 差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 各自可用全量（880 个状态） | 845 | 880 | 14.1% | 16.1% | 23.6% | 35.5% | +11.9pp（描述性，未配对） |
| **共同子集** | **845** | **845** | **14.1%** | **16.3%** | **23.6%** | **35.6%** | **+12.1pp（配对）** |

| 口径 / 模型 | Ban Top-3 | Pick Top-3 | g1 Top-3 | g2-7 Top-3 |
|---|---:|---:|---:|---:|
| 全量 / Wuce（n=845） | 22.6% | 24.5% | 32.3% | 21.5% |
| 全量 / ours（n=880） | 36.6% | 34.3% | 40.6% | 34.3% |
| 共同 845 / Wuce | 22.6% | 24.5% | 32.3% | 21.5% |
| 共同 845 / ours | 36.7% | 34.5% | 41.1% | 34.4% |

Wuce 缺候选的 35 手中，ours 的 Top-3 命中 **11/35（31.4%）**、Top-1 命中
**4/35（11.4%）**。把 ours 的全部 880 手纳入后，Top-3 从 35.6% 变为 35.5%
（−0.2pp），描述性差距从 +12.1pp 变为 +11.9pp；方向与量级不变。
全量行分母不同，只作敏感性描述，不计算配对 CI。

**结论**：
1. **v29np 在纯 OOS 完整 BO7 全局 BP 下仍显著领先无策 D4.0**（+12.1pp，CI 不跨 0）。
2. **优势稳健**：OOS 的 +12.1pp 与 in-sample 的 +14.7pp 方向一致、量级接近，
   说明结论不是训练时窗的过拟合；绝对值略降是符合预期的泛化 gap。
3. 跨局 Fearless 后期局（g2-7）OOS 优势 +12.9pp，与整体一致——优势不只在首局。

这是项目"模仿教练"轨道的**首个纯 OOS 完整系列赛证据**：部署模型不仅一致率高，
且在未见过的总决赛期 BO7 系列赛上，同局面显著领先商业 BP 产品。

## 3. Caveat

- 指标是“与教练动作一致率”，**不是胜率，不是“AI 打败教练”**；见 [README 0.3 表述边界](../README.md#03-表述边界)；
- Top-1 差距很小（共同 845 为 +2.2pp，16.3% vs 14.1%）：优势主要在 Top-3 覆盖，而非首位命中；
- **候选池不可直接横比**：v29np 两个部署 checkpoint 的 `pool_topk=15`，先在
  base Top-15 union 受限池内重排，再报告 Top-3；Research Lab 的 A05 使用
  `full_legal_pool`（归档 `candidate_policy` 已核对）。因此本报告的 35.6%
  **不能直接与 A05 8-seed 盲测均值 43.10%（seed42 为 42.73%）比较**；
  要比较必须先补全合法池打分与
  `candidate_coverage`，而不能把 base 全池概率当成 selector 分数；
- 无策接口黑盒；我方用 unknown-player embedding；8 场系列赛样本仍有限；
- 接口为一次性实时抓取，结果快照见 [bo7_blind_oos.json](bo7_blind_oos.json)。

## 4. 复现

```text
python scripts/bo7_blind_20261119.py --stage states --oos
python scripts/bo7_blind_20261119.py --stage wuce  --oos
python scripts/bo7_blind_20261119.py --stage ours  --oos
python scripts/bo7_blind_20261119.py --stage report --oos

reports/bo7_blind_states_oos.json     # OOS 系列赛重放状态（含跨局 used）
reports/bo7_blind_wuce_raw_oos.json   # 无策实时结果
reports/bo7_blind_ours_raw_oos.json   # v29np 打分结果
reports/bo7_blind_oos.json            # 旧合并快照（decision-level CI，保留不改）
```

只读复核（不请求接口、不写 JSON）：

```bash
python - <<'PY'
import json
from pathlib import Path
p = Path("reports")
def flat(name):
    return {(m["match_id"], g["game"], r["step"]): r
            for m in json.loads((p / name).read_text(encoding="utf-8"))
            for g in m["games"] for r in g["rows"]}
w, o = flat("bo7_blind_wuce_raw_oos.json"), flat("bo7_blind_ours_raw_oos.json")
missing = [r for r in w.values() if not r.get("top")]
assert len(w) == len(o) == 880 and len(missing) == 35
assert sum(bool(r.get("err")) for r in missing) == 1
assert all(r.get("top") for r in o.values())
common = [k for k, r in w.items() if r.get("top")]
def rate(rows):
    ranks = [(r["top"].index(r["actual"]) + 1) if r["actual"] in r["top"] else None
             for r in rows]
    return sum(x == 1 for x in ranks) / len(ranks), sum(x is not None and x <= 3 for x in ranks) / len(ranks)
print("Wuce full:", rate([r for r in w.values() if r.get("top")]))
print("ours full:", rate(list(o.values())))
print("common:", len(common), rate([w[k] for k in common]), rate([o[k] for k in common]))
PY
```

无策接口仅用于本次低频盲测，不进入训练管线。
