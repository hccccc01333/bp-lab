"""Build combo-based counterfactual labels for 2026 KPL games.

For a pick `h` at lane `p`, its context value is the mean empirical win rate of
the 2-hero combos `(h, teammate)` in the CURRENT version (from
``scripts/scrape_tyzy_combos.py``).  The counterfactual for swapping `h -> h'`
is the difference of those mean combo win rates.

Only 2026 tournaments 挑杯 / 夏季赛 / 年总 are labelled: the site data is the
current version, so older games (where heroes may have changed) are excluded.

Outputs
-------
data/processed/combo_counterfactual_labels.parquet
reports/combo_counterfactual_report.md

Usage
-----
    python scripts/build_combo_counterfactual.py --min-partners 2
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from kplbp.paths import GAMES_PARQUET, PROCESSED_DIR, REPORTS_DIR  # noqa: E402

COMBOS = PROCESSED_DIR / "tyzy_combo_winrates.parquet"
OUT = PROCESSED_DIR / "combo_counterfactual_labels.parquet"
OUT_REPORT = REPORTS_DIR / "combo_counterfactual_report.md"
LEAGUES_2026 = ("20260002", "20260003", "20260004")
POS_NAMES = {0: "对抗路", 1: "中路", 2: "发育路", 3: "打野", 4: "游走"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--combos", type=Path, default=COMBOS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--report", type=Path, default=OUT_REPORT)
    ap.add_argument("--min-partners", type=int, default=2)
    ap.add_argument("--cap", type=int, default=3000)
    args = ap.parse_args()

    combos = pd.read_parquet(args.combos)
    lut: dict[frozenset[int], tuple[float, int]] = {}
    for r in combos.itertuples(index=False):
        key = frozenset((int(r.hero_a), int(r.hero_b)))
        lut[key] = (float(r.win_rate), int(r.n_matches))
    pos_of: dict[int, int] = {}
    for r in combos.itertuples(index=False):
        pos_of[int(r.hero_a)] = int(r.pos_a)
        pos_of[int(r.hero_b)] = int(r.pos_b)
    candidates: dict[int, list[int]] = defaultdict(list)
    for h, p in pos_of.items():
        candidates[p].append(h)
    print("[cf2] combo LUT:", len(lut), "pairs;", {POS_NAMES[k]: len(v) for k, v in sorted(candidates.items())}, flush=True)

    games = pd.read_parquet(GAMES_PARQUET)
    games = games[games.league_id.astype(str).isin(LEAGUES_2026)]
    games = games[games.picks_blue.map(lambda x: len(x) == 5) & games.picks_red.map(lambda x: len(x) == 5)]
    print(f"[cf2] games={len(games)}", flush=True)

    def value(hero: int, teammates: list[int]) -> tuple[float, int, int]:
        num = den = 0.0
        n_partners = 0
        n_total = 0
        for mate in teammates:
            item = lut.get(frozenset((int(hero), int(mate))))
            if item is None:
                continue
            wr, n = item
            w = float(min(n, args.cap))
            num += wr * w
            den += w
            n_partners += 1
            n_total += n
        return (num / den if den else 0.5), n_partners, n_total

    rows = []
    for game in games.itertuples(index=False):
        for side, picks in (("blue", list(game.picks_blue)), ("red", list(game.picks_red))):
            picks = [int(h) for h in picks]
            # locate each hero's lane from the observed position map
            known = [h for h in picks if h in pos_of]
            if len(known) < 3:
                continue
            lane_of = {h: pos_of[h] for h in known}
            # assign remaining heroes to the unoccupied lanes (greedy by role prior)
            used = set(lane_of.values())
            remaining = [h for h in picks if h not in lane_of]
            free = [p for p in range(5) if p not in used]
            for h in remaining:
                # prefer the lane where this hero has combo data with an already-located mate
                best_p, best_score = free[0] if free else 0, -1.0
                for p in free:
                    score = sum(
                        1 for mate in known if lut.get(frozenset((h, mate))) is not None
                    )
                    if score > best_score:
                        best_p, best_score = p, score
                lane_of[h] = best_p
                if best_p in free:
                    free.remove(best_p)
            for p in range(5):
                own = next((h for h in picks if lane_of.get(h) == p), None)
                if own is None:
                    continue
                mates = [h for h in picks if h != own]
                base, n_part, n_tot = value(own, mates)
                if n_part < args.min_partners:
                    continue
                for cand in candidates[p]:
                    if cand == own:
                        continue
                    v, n2, n_tot2 = value(cand, mates)
                    if n2 < args.min_partners:
                        continue
                    rows.append(
                        {
                            "battle_id": game.battle_id,
                            "date": game.date,
                            "league_id": str(game.league_id),
                            "side": side,
                            "position": p,
                            "position_name": POS_NAMES[p],
                            "original_hero": int(own),
                            "candidate_hero": int(cand),
                            "original_value": base,
                            "candidate_value": v,
                            "delta_value": v - base,
                            "n_partners": min(n_part, n2),
                            "n_matches": min(n_tot, n_tot2),
                            "blue_win": int(game.blue_win),
                        }
                    )
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no combo counterfactual labels produced")
    df.to_parquet(args.out, index=False)
    print(f"[cf2] wrote {args.out} ({len(df):,} rows)", flush=True)

    site = pd.read_parquet(PROCESSED_DIR / "tyzy_heroes.parquet")
    names = dict(zip(site.hero_id, site.hero_name))
    lines = [
        "# 2-英雄组合反事实标签报告",
        "",
        "数据源：天元之弈 `/api/match/find` 的**真实组合胜率**（当前版本 30 天窗口）。",
        "时间窗口：仅 2026 挑战者杯 / 夏季赛 / 年度总决赛。",
        "",
        f"- 标签行数：**{len(df):,}**",
        f"- 覆盖对局：**{df.battle_id.nunique():,}**",
        f"- 组合胜率表：{len(lut):,} 对英雄，中位场次 {int(np.median(combos.n_matches)):,}",
        "",
        "## delta_value 分布（候选 − 原选择）",
        "",
        "```",
        df.delta_value.describe().to_string(),
        "```",
        "",
        "## 各位置",
        "",
        "| 位置 | 标签数 | delta 均值 | delta>0 比例 |",
        "|---|---:|---:|---:|",
    ]
    for pos, g in df.groupby("position_name"):
        lines.append(
            f"| {pos} | {len(g):,} | {g.delta_value.mean():+.4f} | {(g.delta_value > 0).mean():.3f} |"
        )
    lines += ["", "## 示例：赛季内最大正向替换", ""]
    for r in df.nlargest(8, "delta_value").itertuples():
        lines.append(
            f"- {str(r.date)[:10]} {r.league_id} {r.position_name} "
            f"{names.get(r.original_hero, r.original_hero)} → "
            f"{names.get(r.candidate_hero, r.candidate_hero)} "
            f"Δ={r.delta_value:+.4f}（组合场次 {r.n_matches:,}）"
        )
    lines += [
        "",
        "## 边界",
        "",
        "- 这是**己方 2 人组合**的条件胜率，不是完整 10 人阵容；未显式控制对手。",
        "- 大盘为巅峰赛，非职业赛；标签是当前版本统计代理，非因果结论。",
        "- 2025 年对局已排除（英雄 / 版本可能已变动）。",
        "",
    ]
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(f"[cf2] wrote {args.report}", flush=True)


if __name__ == "__main__":
    main()
