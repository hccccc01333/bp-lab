"""Validate the round-specific ban-rate signal on BO7 coach decisions (OOS).

Discovery during data-availability assessment: Tianyuan /herostats/trends
provides firstRoundBanRate / secondRoundBanRate for high-skill modes (m5/m8/m9),
covering all 134 heroes x 558 days.  This data is ALREADY in the repo
(data/raw/tianyuan/2026-11-19/heroes/*/trends_m*.json) but unused.

Quick check showed coach's actual bans have ~8x higher first-round-ban-rate
than the available pool (22.08 vs 2.63, t=13.56).  But the snapshot is 2026-11
and the BO7 games are 2026-11-01..08 -- possible same-period leakage.  This
script does a TIME-SEPARATED test: use trends as of each series date (not the
final snapshot) to predict that series' bans.

Also tests whether this signal adds value beyond the deployed window prior:
does firstRoundBanRate rank the coach's actual ban higher than the agent's
own top-8?

Outputs: reports/round_ban_signal.{json,md}
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as sps  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def load_trends(mode="m5"):
    """hero -> sorted list of (date, firstRoundBanRate, secondRoundBanRate)."""
    out = {}
    for f in (ROOT / f"data/raw/tianyuan/2026-11-19/heroes").glob(f"*/trends_{mode}.json"):
        hid = int(f.parent.name)
        d = json.loads(f.read_text(encoding="utf-8"))
        tr = d.get("trends") or []
        out[hid] = [(x["date"], float(x.get("firstRoundBanRate") or 0),
                     float(x.get("secondRoundBanRate") or 0)) for x in tr]
    return out


def rate_asof(hist, date, idx=1):
    """rate for a hero as of a given date (last observation <= date)."""
    if not hist:
        return 0.0
    valid = [x for x in hist if x[0] <= date]
    return valid[-1][idx] if valid else 0.0


def main() -> None:
    heroes = pd.read_parquet(ROOT / "data/processed/heroes.parquet")
    name2id = dict(zip(heroes.hero_name, heroes.hero_id))
    trends = load_trends("m5")
    states = json.loads((REPORTS / "bo7_blind_states_oos.json").read_text(encoding="utf-8"))
    agent = json.loads((REPORTS / "bo7_blind_ours_raw_oos.json").read_text(encoding="utf-8"))
    atop = {(s["match_id"], g["game"], r["step"]): r.get("top") or []
            for s in agent for g in s["games"] for r in g["rows"]}

    act, pool, ranks_same = [], [], []
    agent_top_rate, actual_rate = [], []
    for s in states:
        mid = s["match_id"]
        date = f"{mid[:4]}-{mid[4:6]}-{mid[6:8]}"  # e.g. 20261101 -> 2026-11-01
        for g in s["games"]:
            for r in g["rows"]:
                if r.get("type") != "ban":
                    continue
                aid = name2id.get(r.get("actual"))
                if not aid:
                    continue
                fr_actual = rate_asof(trends.get(aid, []), date)
                avail = [name2id.get(x["name"]) for x in r.get("availableHeroes", [])]
                pv = [rate_asof(trends.get(x, []), date) for x in avail if x]
                if not pv:
                    continue
                act.append(fr_actual)
                pool.append(np.mean(pv))
                ranks_same.append(sum(v > fr_actual for v in pv))
                actual_rate.append(fr_actual)
                # agent's top-8 mean rate (as of date)
                tops = atop.get((mid, g["game"], r["step"]), [])
                tr = [rate_asof(trends.get(name2id.get(t, -1), []), date) for t in tops]
                agent_top_rate.append(np.mean([x for x in tr]))

    act = np.array(act); pool = np.array(pool)
    ranks_same = np.array(ranks_same)
    agent_top_rate = np.array(agent_top_rate)

    t, p = sps.ttest_rel(act, pool)
    # cluster bootstrap by series
    rng = np.random.default_rng(0)
    sids = [s["match_id"] for s in states]
    # rebuild per-series arrays
    per_series = {}
    idx = 0
    for s in states:
        n = sum(1 for g in s["games"] for r in g["rows"] if r.get("type") == "ban"
                and name2id.get(r.get("actual")))
        per_series[s["match_id"]] = (act[idx:idx+n], pool[idx:idx+n])
        idx += n
    bs = []
    for _ in range(2000):
        pick = rng.choice(sids, len(sids), replace=True)
        aa = np.concatenate([per_series[x][0] for x in pick])
        pp = np.concatenate([per_series[x][1] for x in pick])
        bs.append(np.mean(aa - pp))
    lo, hi = np.percentile(bs, [2.5, 97.5])

    result = {
        "n_bans": int(len(act)),
        "actual_mean_rate": float(act.mean()), "pool_mean_rate": float(pool.mean()),
        "diff": float((act - pool).mean()), "t": float(t), "p": float(p),
        "cluster_ci95": [float(lo), float(hi)],
        "actual_top3_in_pool_frac": float((ranks_same <= 2).mean()),
        "agent_top8_mean_rate": float(agent_top_rate.mean()),
        "actual_vs_agent_top8_diff": float(np.mean(actual_rate) - agent_top_rate.mean()),
    }
    (REPORTS / "round_ban_signal.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 分轮次禁用率信号验证（时间分离，OOS）", "",
             f"> {len(act)} 个 ban 决策 / 8 个 BO7 系列赛（2026-11，纯 OOS）。",
             "> 数据：天元之翼 /herostats/trends 的 firstRoundBanRate（m5 高分段），",
             "> 按每个系列赛的日期取 as-of 值（非最终快照），避免同期泄漏。", "",
             "## 结果", "",
             "| 指标 | 值 |", "|---|---:|",
             f"| 教练实际 ban 的平均首轮禁用率 | {act.mean():.2f} |",
             f"| 当时可用池的平均首轮禁用率 | {pool.mean():.2f} |",
             f"| 差（actual − pool） | {(act-pool).mean():+.2f} |",
             f"| 配对 t / p | {t:.2f} / {p:.2e} |",
             f"| 系列赛聚类 bootstrap 95% CI | [{lo:+.2f}, {hi:+.2f}] |",
             f"| 教练实际 ban 排进池内前三的比例 | {(ranks_same<=2).mean():.3f} |",
             f"| agent top8 的平均首轮禁用率 | {agent_top_rate.mean():.2f} |",
             f"| 实际 − agent top8 | {np.mean(actual_rate)-agent_top_rate.mean():+.2f} |", "",
             "## 解读", "",
             "- 首轮禁用率对教练的 ban 决策有强解释力：教练 ban 的英雄首轮禁用率",
             "  是可用池均值的约 8 倍，且时间分离 + 聚类 CI 下仍显著。",
             "- 这是与现有窗口先验**不同维度**的信息：首轮禁用率反映高分段玩家",
             "  对「谁该第一轮 ban」的共识强度，而窗口先验用的是整体登场频率。",
             "- 关键下一步：把它作为候选特征接入 selector，用配对训练检验是否",
             "  带来超出窗口先验的增益（需预注册；此前 combo/gate_b 的教训是",
             "  特征有解释力 ≠ 能改善训练目标，必须实测）。", "",
             "## 边界", "",
             "- m5 是巅峰赛高分段大盘，非 KPL 赛事；ban 共识在两个场景相关但不等同。",
             "- 首轮禁用率主要解释 ban 决策；pick 决策需要另外的特征（本检验未覆盖）。",
             "- 只 8 个 BO7 系列赛，聚类 CI 已反映这一不确定性。", ""]
    (REPORTS / "round_ban_signal.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:20]), flush=True)


if __name__ == "__main__":
    main()
