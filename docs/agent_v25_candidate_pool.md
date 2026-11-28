# v25：候选池扩大（负结果）+ 分阶段 selector 部署（正结果）

> 两个问题一次回答：(1) 把候选池从 top-5 union 扩到 top-15/采样集合，能否突破
> 47% Top-3？**不能**——覆盖 62.8%→90.7%，Top-3 反而单调下降。(2) v24 selector
> 能否部署？**能**——冻结双 seed 集成，serve 路径全量验证通过。

---

## 1. 候选池消融（2026-10 留出，v24 协议：Aug 训练 / Sep 验证 / Oct 测试）

候选池变体（其余全部相同：v24 特征集、同一个 MLP、双 seed）：

| 变体 | 候选池 | 平均候选数 | 覆盖 | Ban Top-3 | Pick Top-3 |
|---|---|---:|---:|---:|---:|
| base / base_nofreq | v12 top-5 ∪ v9 top-5 | 6.3 | 62.8% | **50.4–50.6%** | **44.7–45.1%** |
| wide | top-15 union | 17.2 | 86.4% | 49.2–49.5% | 43.8–44.1% |
| wide_sample | wide ∪ 采样命中≥2 | 19.8 | 88.4% | 49.0–49.7% | 43.7–44.4% |
| full | wide_sample ∪ 各先验 top-5 | 27.1 / 31.3 | 90.7% | 48.1–48.8% | 43.2–44.4% |

- 诊断（reports/candidate_sources.md）说覆盖上限是 85%+，这里证实：**覆盖不是
  瓶颈，排序精度才是**。候选翻 4 倍，selector 的排序错误吃掉了全部覆盖收益。
- 采样频率特征：base 池上中性（±0.3pp），大池上也救不回来。
- 软标签（label_smooth 0.15）：中性，不采纳。
- POE 无训练基线（z(v12)+b·z(v9)+c·z(logfreq)，Sep 调权）：小池上 ≈ base，
  大池上崩（同频并列 + 字典序 tie-break）。
- label-shuffle 对照：36.4% Top-3（real 50.4%），信号真实。
- **结论：候选生成这条线正式关闭（v19 融合、v20 selector、v25 扩池三次独立验证）。**

## 2. 部署：冻结集成 + serve 路径验证

部署配置：base 池 + v24 特征集（v9/v12 z-score、rank、先验、camp odds、
选手 pool/form）+ 双 seed (42/43) 集成。**serve 时无需采样**。

| 指标（2026-10，1,650×2 决策） | v12 base | v24 selector | **v25 集成** |
|---|---:|---:|---:|
| Ban Top-3 | 47.88% | 49.82% | **50.55%** |
| Pick Top-3 | 41.82% | 44.55% | **45.15%** |
| 总体 Top-3 | 44.85% | 47.18% | **47.85%** |
| Ban/Pick Top-1 | 27.82 / 22.73 | 28.12 / 22.24 | **29.33 / 23.03** |

### serve 端验证（scripts/verify_selector_runtime.py）

用 parquet 逐场回放（fearless used 集、系列比分、as-of-date patch descriptor
全部复刻 extract），全量 3,300 决策走 `SelectorAssist.topk`：

| | serve base | serve selector | 离线集成 |
|---|---:|---:|---:|
| Ban Top-3 | 43.52% | **47.39%** | 50.55% |
| Pick Top-3 | 39.27% | **43.09%** | 45.15% |

- selector 在 serve 路径上仍然 +3.8pp / +3.8pp，机制正常；
- **已知偏差**：serve 端整体比离线低 ~3–4pp。这不是本次引入的——11-07
  forward test 已有同样落差（runtime v12 full 40.0% vs 离线 44.4%）。头号
  嫌疑是 SeqBlendRuntime 逐状态推理与批量 eval 的特征路径差异（关系先验
  clip/归一化基准、可能的 gf 编码细节），待专项排查。

### 本次修复的 serve bug

- `score_today_match` 之前用**最新** patch descriptor 评分历史比赛；现在按
  比赛日期取 as-of-date descriptor（10 月比赛在 11 月评分会差一个 patch）。

## 3. 产物与用法

```text
src/kplbp/rl/selector_runtime.py        # SelectorAssist serve 模块
runs/selector_v25_ens_ban.pt / _pick.pt # 冻结双 seed 集成 + 归一化常量
scripts/freeze_selector_v25.py          # 重训冻结（缓存秒级重跑）
scripts/verify_selector_runtime.py      # 全量回放验证
reports/selector_v25_{ban,pick}.json    # 池消融明细
reports/selector_v25_ensemble.json      # 冻结指标
reports/verify_selector_runtime.json    # serve 验证
```

```bash
# 比赛评分（v12 + selector）
python scripts/score_today_match.py --match-json <file> \
  --model-dir runs/agent_kpl_v12_patch --raw-games <raw.jsonl> \
  --relations data/processed/camp_hero_relations_ui.jsonl \
  --meta-daily data/processed/91m/meta_prior.npz \
  --selector-ban runs/selector_v25_ens_ban.pt \
  --selector-pick runs/selector_v25_ens_pick.pt

# 交互草稿页（selector 建议出现在 /api/state 的 selector_suggestions）
python scripts/draft_server.py --port 8787 \
  --selector-ban runs/selector_v25_ens_ban.pt \
  --selector-pick runs/selector_v25_ens_pick.pt
```

## 4. 下一步

1. **runtime vs 离线 4pp 偏差专项**：逐特征对比 serve/eval 的 v12 logits，
   修齐后 selector 直接受益（+3pp 上限）；
2. web/app.js 渲染 selector_suggestions（API 已就绪）；
3. 用 11 月比赛做 forward：验收指标 = serve selector Top-3 vs 离线 v12 base；
4. Top-3 这条线到此为止，评估目标转向 BO7 规划 / Ban 助手盲评（原路线 C）。
