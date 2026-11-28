"""Mine within-series one-hero-swap counterfactual cases from KPL history.

A "swap case" is a pair of games in the SAME series (match_id) where:
  * blue/red teams are identical (same sides),
  * exactly one side changes exactly one hero, the other 9 heroes are unchanged.

Because the two games share teams, opponent, patch and (mostly) series context,
the outcome difference is a much cleaner counterfactual than public-data win
rates.  Only 2026 five-ban games are considered (current version, no hero
reworks in the window).

Outputs
-------
data/processed/swap_cases.parquet
reports/swap_cases_report.md
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from kplbp.paths import GAMES_PARQUET, PROCESSED_DIR, REPORTS_DIR  # noqa: E402

LEAGUES_2026 = ("20260002", "20260003", "20260004")
OUT = PROCESSED_DIR / "swap_cases.parquet"
OUT_REPORT = REPORTS_DIR / "swap_cases_report.md"


def main() -> None:
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[games.league_id.astype(str).isin(LEAGUES_2026)]
    games = games[games.picks_blue.map(lambda x: len(x) == 5) & games.picks_red.map(lambda x: len(x) == 5)]
    games = games.sort_values(["match_id", "game_no"])
    print(f"[swap] games={len(games)} series={games.match_id.nunique()}", flush=True)

    rows = []
    for mid, s in games.groupby("match_id", sort=False):
        s = s.reset_index(drop=True)
        if len(s) < 2:
            continue
        for i, j in combinations(range(len(s)), 2):
            a, b = s.iloc[i], s.iloc[j]
            if a.blue_team_id != b.blue_team_id or a.red_team_id != b.red_team_id:
                continue
            ba = [int(h) for h in a.picks_blue]
            ra = [int(h) for h in a.picks_red]
            bb = [int(h) for h in b.picks_blue]
            rb = [int(h) for h in b.picks_red]
            dblue = sorted(set(ba) ^ set(bb))
            dred = sorted(set(ra) ^ set(rb))
            # exactly one changed hero on exactly one side (one out, one in)
            if len(dblue) == 2 and len(dred) == 0:
                side = "blue"
                old = next(h for h in dblue if h in ba)
                new = next(h for h in dblue if h in bb)
            elif len(dred) == 2 and len(dblue) == 0:
                side = "red"
                old = next(h for h in dred if h in ra)
                new = next(h for h in dred if h in rb)
            else:
                continue
            # both games must be decided (winner known)
            if pd.isna(a.blue_win) or pd.isna(b.blue_win):
                continue
            w_a = int(a.blue_win) if side == "blue" else 1 - int(a.blue_win)
            w_b = int(b.blue_win) if side == "blue" else 1 - int(b.blue_win)
            rows.append(
                {
                    "match_id": mid,
                    "league_id": str(a.league_id),
                    "date": a.date,
                    "side": side,
                    "game_no_a": int(a.game_no),
                    "game_no_b": int(b.game_no),
                    "old_hero": int(old),
                    "new_hero": int(new),
                    "won_with_old": w_a,
                    "won_with_new": w_b,
                    "delta_win": w_b - w_a,
                    "blue_team": str(a.blue_team),
                    "red_team": str(a.red_team),
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no within-series one-hero swap cases found")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)

    site = pd.read_parquet(PROCESSED_DIR / "tyzy_heroes.parquet")
    names = dict(zip(site.hero_id, site.hero_name))
    site_df = pd.read_parquet(PROCESSED_DIR / "tyzy_pair_stats.parquet")
    covered = set(int(h) for h in site_df.hero_id.unique())

    lines = [
        "# KPL 历史换人案例（同系列赛，仅换 1 人）", "",
        f"- 赛事：2026 挑杯 / 夏季赛 / 年总（当前版本）",
        f"- 换人案例对：**{len(df):,}** 对，来自 {df.match_id.nunique():,} 个系列赛",
        f"- 涉及英雄：{df.old_hero.nunique()} 个被换下 / {df.new_hero.nunique()} 个被换上",
        f"- 其中两端英雄都在天元之翼池内：{int(df.old_hero.isin(covered).sum() + df.new_hero.isin(covered).sum()):,} 次",
        "",
        "## 整体方向", "",
        f"- 换人后该队胜率：{df.won_with_new.mean():.3f}；换人前：{df.won_with_old.mean():.3f}",
        f"- Δ win（后−前）均值：{df.delta_win.mean():+.4f}，标准误：{df.delta_win.std()/np.sqrt(len(df)):.4f}",
        "",
        "## 各赛事", "",
        "| 赛事 | 案例数 | Δwin 均值 |",
        "|---|---:|---:|",
    ]
    for lg, g in df.groupby("league_id"):
        lines.append(f"| {lg} | {len(g):,} | {g.delta_win.mean():+.4f} |")
    lines += ["", "## 高频换人（出现 ≥3 次）", ""]
    cnt = df.groupby(["old_hero", "new_hero"]).agg(
        n=("delta_win", "size"), d=("delta_win", "mean")
    ).reset_index()
    for r in cnt[cnt.n >= 3].sort_values("n", ascending=False).head(15).itertuples():
        lines.append(
            f"- {names.get(r.old_hero, r.old_hero)} → {names.get(r.new_hero, r.new_hero)} "
            f"：{int(r.n)} 次，Δwin={r.d:+.3f}"
        )
    lines += [
        "",
        "## 边界", "",
        "- 同系列赛但不同局，系列赛比分 / 先手 / BP 顺序可能不同，仍是观察性匹配而非随机实验。",
        "- 教练换人往往是应对上一局失利，存在均值回归混杂。",
        "- 结果只作描述性因果线索，不作训练标签或因果结论。",
        "",
    ]
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"[swap] wrote {OUT} ({len(df)} cases) and {OUT_REPORT}", flush=True)
    print(lines[4:9], flush=True)


if __name__ == "__main__":
    main()
