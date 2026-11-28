"""巅峰千强英雄强度 vs KPL 出场：相关性审计.

问题：91m「巅峰千强」的英雄数据（胜率 / 出场 / 禁用 / 综合分）和 KPL 的
Pick / Ban / 胜率到底相关多少？能不能当职业 BP 的外部先验？

做法：
- KPL 2025-01 起的全部 5-ban 对局（prematch_games_raw.jsonl），按窗口聚合
  英雄 Pick% / Ban% / 胜率；
- 91m 当前快照（hero_current.parquet，站点默认口径）和逐日「赛事」「巅峰千强」
  两个段位的最近 30 天均值；
- 只保留 KPL Pick >= 5 的英雄，算 Spearman，分 2025-26 / 2026 / 2026H2 三个窗口。

输出：reports/peak_vs_kpl.md（表格）+ 终端摘要。

边界：
- KPL 胜率是按「被选中的局」算的，样本小、受队伍强弱影响，本身噪声大；
- 91m 是第三方聚合，快照没有历史，不能做 as-of 回测；
- 相关性只说明「排序是否一致」，不说明因果，也不说明能提升 BP Top-k。
"""

from __future__ import annotations
import os

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"
CUR = ROOT / "data/processed/91m/hero_current.parquet"
DAILY = ROOT / "data/processed/91m/hero_daily.parquet"
OUT = ROOT / "reports/peak_vs_kpl.md"


def kpl_rates(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df) * 2
    pick: dict[int, int] = {}
    ban: dict[int, int] = {}
    win: dict[int, int] = {}
    for _, r in df.iterrows():
        for side, y in (("picks1", r["y"]), ("picks2", 1 - r["y"])):
            for x in (r[side] if isinstance(r[side], list) else []):
                h = int(x["hero_id"])
                pick[h] = pick.get(h, 0) + 1
                if y == 1:
                    win[h] = win.get(h, 0) + 1
        for side in ("bans1", "bans2"):
            for x in (r[side] if isinstance(r[side], list) else []):
                h = int(x["hero_id"])
                ban[h] = ban.get(h, 0) + 1
    rows = []
    for h in set(pick) | set(ban):
        p = pick.get(h, 0)
        rows.append(
            {
                "hero_id": h,
                "kpl_pick": p / n * 100,
                "kpl_ban": ban.get(h, 0) / n * 100,
                "kpl_win": win.get(h, 0) / p * 100 if p else np.nan,
                "kpl_n": p,
            }
        )
    return pd.DataFrame(rows)


def num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def ban_first(x) -> float:
    try:
        v = json.loads(x) if isinstance(x, str) else x
        return float(v[0])
    except (TypeError, ValueError, IndexError):
        return float("nan")


def main() -> None:
    kpl = pd.read_json(RAW, lines=True)
    kpl["date"] = pd.to_datetime(kpl["date"], errors="coerce")
    kpl = kpl[kpl["date"] >= "2025-01-01"]
    windows = {
        "KPL 2025-26": kpl,
        "KPL 2026": kpl[kpl["date"] >= "2026-01-01"],
        "KPL 2026 H2": kpl[kpl["date"] >= "2026-07-01"],
    }

    cur = pd.read_parquet(CUR)
    snap = pd.DataFrame(
        {
            "hero_id": cur["id"].astype(int),
            "name": cur["name"],
            "快照_pick": cur["allPickRate"].map(num),
            "快照_ban": cur["allBanRate"].map(ban_first),
            "快照_win": cur["allWinRate"].map(num),
            "快照_score": cur["allScore"].map(num),
        }
    )
    daily = pd.read_parquet(DAILY)
    daily["date"] = pd.to_datetime(daily["date"])
    last = daily["date"].max()
    for bracket in ("赛事", "巅峰千强"):
        d = daily[(daily["bracket"] == bracket) & (daily["date"] > last - pd.Timedelta(days=30))]
        g = (
            d.groupby("hero_id")
            .agg(pick=("pick_rate", "mean"), ban=("ban_rate", "mean"),
                 win=("win_rate", "mean"), days=("date", "nunique"))
            .reset_index()
        )
        g.columns = ["hero_id", f"{bracket}_pick", f"{bracket}_ban", f"{bracket}_win", f"{bracket}_days"]
        snap = snap.merge(g, on="hero_id", how="left")

    features = [
        "快照_pick", "快照_ban", "快照_win", "快照_score",
        "巅峰千强_pick", "巅峰千强_ban", "巅峰千强_win",
        "赛事_pick", "赛事_ban", "赛事_win",
    ]
    targets = ["kpl_pick", "kpl_ban", "kpl_win"]
    lines = [
        "# 巅峰千强强度 vs KPL 出场（相关性审计）",
        "",
        f"- 91m 快照日期：{pd.Timestamp(last).date()}；"
        f"逐日窗口：最近 30 天",
        f"- KPL 样本：2025-01 起 {len(kpl)} 局；只保留 KPL Pick ≥ 5 的英雄",
        "- 数值为 Spearman 相关；`n` 为参与计算英雄数",
        "",
    ]
    summary = {}
    for label, df in windows.items():
        k = kpl_rates(df)
        m = snap.merge(k, on="hero_id", how="inner")
        m = m[m["kpl_n"] >= 5]
        rows = []
        for f in features:
            for t in targets:
                d = m[[f, t]].dropna()
                if len(d) < 8 or d[f].nunique() < 3:
                    continue
                r = float(spearmanr(d[f], d[t]).correlation)
                rows.append((f, t, r, len(d)))
        summary[label] = rows
        lines += [f"## {label}（{len(m)} 个英雄）", "",
                  "| 指标 | vs KPL Pick | vs KPL Ban | vs KPL Win |",
                  "|---|---:|---:|---:|"]
        by = {(f, t): (r, n) for f, t, r, n in rows}
        for f in features:
            cells = []
            for t in targets:
                if (f, t) in by:
                    r, n = by[(f, t)]
                    cells.append(f"{r:+.2f}")
                else:
                    cells.append("—")
            lines.append(f"| {f} | " + " | ".join(cells) + " |")
        lines.append("")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for label, rows in summary.items():
        print(f"\n== {label} ==")
        for f, t, r, n in rows:
            if t in ("kpl_pick", "kpl_ban") and "win" in f:
                continue
            print(f"  {f:14s} vs {t:8s}: {r:+.3f} (n={n})")
    print(f"\n[out] {OUT}")


if __name__ == "__main__":
    main()
