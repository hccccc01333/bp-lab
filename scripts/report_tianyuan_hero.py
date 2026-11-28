"""Print a concise Chinese report for one hero from a normalized Tianyuan snapshot."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def load(out: Path, name: str) -> pd.DataFrame:
    path = out / f"{name}.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def show_relations(df: pd.DataFrame, hero_id: int, relation: str, n: int = 5) -> str:
    sub = df[(df.hero_id == hero_id) & (df.relation == relation)]
    if sub.empty:
        return "（无）"
    score = "synergy_index" if "synergies" in relation else "advantage_index"
    sub = sub.dropna(subset=[score]).sort_values(score, ascending=relation in ("countered_by", "bad_synergies"))
    return "、".join(
        f"{r.other_hero_name}({score}={getattr(r, score):.2f}, 场次={int(r.total_matches or 0)})"
        for r in sub.head(n).itertuples()
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("hero", help="Hero ID or exact name")
    parser.add_argument("--snapshot", help="Snapshot date; default = newest local snapshot")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/tianyuan"))
    args = parser.parse_args()

    base = args.data_dir
    snapshot = args.snapshot or max(p.name for p in base.iterdir() if p.is_dir())
    out = base / snapshot
    summary = load(out, "summary")
    if summary.empty:
        print(f"No data in {out}")
        return 1
    row = summary[summary.hero_id.astype(str).eq(args.hero) | summary.hero_name.astype(str).eq(args.hero)]
    if row.empty:
        print(f"Hero {args.hero} not found")
        return 1
    row = row.iloc[0]
    hid = int(row.hero_id)

    print(f"=== {row.hero_name}（ID {hid}，快照 {snapshot}）===")
    print(f"称号: {row.get('hero_title')}")
    print(
        f"分路: 出场率 {row.get('main_position_pick_rate')}% / 胜率 {row.get('main_position_win_rate')}%"
    )
    print(
        f"综合: 胜率 {row.get('total_win_rate')}% / 选取率 {row.get('total_pick_rate')}% / "
        f"禁用率 {row.get('total_ban_rate')}%"
    )
    print(
        f"阵营: 蓝方胜率 {row.get('blue_side_win_rate')}% / 红方胜率 {row.get('redSideWinRate') or row.get('red_side_win_rate')}% / "
        f"早选胜率 {row.get('early_pick_win_rate')}% / 晚选胜率 {row.get('late_pick_win_rate')}%"
    )

    slots = load(out, "bp_slots")
    slots = slots[slots.hero_id == hid]
    for kind in ("pick", "ban"):
        part = slots[slots.slot_type == kind]
        if not part.empty:
            text = "、".join(
                f"{r.slot_label}: {r.rate}%" for r in part.itertuples() if pd.notna(r.rate)
            )
            print(f"{'选用' if kind == 'pick' else '禁用'}顺序: {text}")

    relations = load(out, "relations")
    print(f"克制: {show_relations(relations, hid, 'counters')}")
    print(f"被克制: {show_relations(relations, hid, 'countered_by')}")
    print(f"好搭档: {show_relations(relations, hid, 'good_synergies')}")
    print(f"坏搭档: {show_relations(relations, hid, 'bad_synergies')}")

    adj = load(out, "adjustments")
    adj = adj[adj.hero_id == hid].sort_values("modify_time", ascending=False)
    print(f"调整次数: {len(adj)}；最近: {adj.iloc[0].get('version') if len(adj) else '—'} / "
          f"{adj.iloc[0].get('content') if len(adj) else '—'}")

    trends = load(out, "trends")
    trends = trends[trends.hero_id == hid]
    for mode in sorted(trends.game_mode.dropna().unique()):
        part = trends[trends.game_mode == mode].dropna(subset=["win_rate"])
        if part.empty:
            continue
        last = part.iloc[-1]
        print(
            f"趋势[{int(mode)}] {last.get('date')}: 胜率 {last.win_rate}% / "
            f"出场 {last.pick_rate}% / 禁用 {last.ban_rate}% ({len(part)} 天)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
