"""Analyse hero reworks and their impact on historical BP training data.

Two strictness tiers are computed:
  tier_b (conservative): 重做 / 重塑 / 玩法升级 / 定位调整
  tier_a (broad):        tier_b + 机制调整 / 新增效果 / 移除效果 / 机制

For each hero, ``valid_from`` is the date of its latest major change.  Games
played strictly before that date involve an obsolete version of the hero.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import pandas as pd

TIERS = {
    "tier_b": ["重做", "重塑", "玩法升级", "定位调整"],
    "tier_a": ["重做", "重塑", "玩法升级", "定位调整", "机制", "新增效果", "移除效果"],
}
EXCLUDE = ["品质升级", "修复升级按钮"]


def _parse_list(value: object) -> list[int]:
    if isinstance(value, str) and value.startswith("["):
        try:
            return [int(x) for x in ast.literal_eval(value)]
        except (ValueError, SyntaxError):
            return []
    try:
        if value is None or isinstance(value, (str, bytes)):
            return []
        return [int(x) for x in value]  # list, tuple, numpy array ...
    except (TypeError, ValueError):
        return []


def classify(tianyuan_dir: Path, tier: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    adj = pd.read_csv(tianyuan_dir / "adjustments.csv")
    det = pd.read_csv(tianyuan_dir / "adjustment_details.csv")
    adj["content"] = adj.content.fillna("")
    det["title"] = det.title.fillna("")

    # Join detail titles onto their parent adjustment.
    titles = det.groupby("adjustment_id").title.apply(lambda s: " ".join(s.dropna())).rename("detail_titles")
    adj = adj.merge(titles, left_on="adjustment_id", right_index=True, how="left")
    adj["detail_titles"] = adj.detail_titles.fillna("")
    adj["text"] = adj.content + " " + adj.detail_titles
    adj["change_date"] = pd.to_datetime(adj.modify_time, utc=True).dt.tz_convert("Asia/Shanghai").dt.date

    patterns = TIERS[tier]
    mask = adj.text.apply(lambda t: any(k in t for k in patterns) and not any(x in t for x in EXCLUDE))
    events = adj[mask].copy()
    events["keywords"] = events.text.apply(
        lambda t: [k for k in patterns if k in t],
    )
    events["keywords"] = events.keywords.apply(lambda x: "|".join(x))
    valid = (
        events.groupby("hero_id")
        .agg(last_major_date=("change_date", "max"), n_major_events=("change_date", "size"))
        .reset_index()
    )
    return events, valid


def impact(games: pd.DataFrame, valid: pd.DataFrame) -> dict:
    vm = dict(zip(valid.hero_id, pd.to_datetime(valid.last_major_date)))
    stale_cols = []
    for _, row in games.iterrows():
        gdate = row["date"]
        ids = set()
        for col in ("picks_blue", "picks_red", "bans_blue", "bans_red"):
            ids.update(_parse_list(row[col]))
        stale = [hid for hid in ids if hid in vm and pd.Timestamp(vm[hid]) > gdate]
        stale_cols.append(stale)
    games = games.copy()
    games["stale_hero_ids"] = stale_cols
    games["n_stale"] = games.stale_hero_ids.apply(len)
    strict_bad = games[games.n_stale > 0]
    by_year = (
        games.assign(bad=games.n_stale > 0)
        .groupby("year")
        .agg(total=("battle_id", "size"), dropped=("bad", "sum"))
    )
    by_year["drop_pct"] = (100 * by_year.dropped / by_year.total).round(1)
    contrib: dict[int, int] = {}
    for stale in strict_bad.stale_hero_ids:
        for hid in stale:
            contrib[hid] = contrib.get(hid, 0) + 1
    return {
        "games": games,
        "strict_dropped": len(strict_bad),
        "by_year": by_year,
        "top_heroes": sorted(contrib.items(), key=lambda x: -x[1])[:15],
        "n_stale_slots": int(games.n_stale.sum()),
        "games_with_1_stale": int((games.n_stale == 1).sum()),
        "games_with_2plus_stale": int((games.n_stale >= 2).sum()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tianyuan-dir", type=Path, default=Path("data/processed/tianyuan/2026-11-19"))
    parser.add_argument("--games", type=Path, default=Path("data/processed/games.parquet"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/hero_reworks"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    games = pd.read_parquet(args.games)
    report: list[str] = []
    for tier in TIERS:
        events, valid = classify(args.tianyuan_dir, tier)
        res = impact(games, valid)
        events.to_csv(args.out_dir / f"major_events_{tier}.csv", index=False, encoding="utf-8-sig")
        valid.to_csv(args.out_dir / f"hero_valid_from_{tier}.csv", index=False, encoding="utf-8-sig")

        marked = res["games"]
        audit_cols = ["battle_id", "date", "year", "stale_hero_ids", "n_stale"]
        marked[marked.n_stale > 0][audit_cols].to_csv(
            args.out_dir / f"dropped_games_{tier}.csv", index=False, encoding="utf-8-sig"
        )
        valid_games = marked[marked.n_stale == 0].drop(columns=["stale_hero_ids", "n_stale"])
        valid_games.to_parquet(args.out_dir / f"games_valid_{tier}.parquet", index=False)
        report.append(f"===== {tier}: {len(events)} events, {len(valid)} heroes with major changes =====")
        report.append(f"strict whole-game drop: {res['strict_dropped']}/{len(games)} games")
        report.append(f"valid games written: {len(valid_games)} -> games_valid_{tier}.parquet")
        report.append(f"stale hero-slots: {res['n_stale_slots']} (1 stale: {res['games_with_1_stale']}, >=2: {res['games_with_2plus_stale']})")
        report.append("by year:\n" + res["by_year"].to_string())
        report.append("top offending heroes: " + str(res["top_heroes"]))
        report.append("")
    (args.out_dir / "impact_report.txt").write_text("\n".join(report), encoding="utf-8")
    print(f"report -> {args.out_dir / 'impact_report.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
