"""Build a hero-level 大盘 prior from the Camp hero-rank snapshot.

The public share H5 returns top-10 lists per (segment, position, rankId).
This script collapses them to one row per hero and segment:

    all_*   : 所有段位
    peak_*  : 巅峰赛1350+   (high-skill proxy; public H5 has no 2000-2500)
    top_*   : 顶端排位
    match_* : 赛事（overall event list, segment=5）

A hero is placed in its primary lane: the all-lane row if present, otherwise
the lane row with the highest pick rate.  Missing heroes are left absent so
the consumer can fall back to KPL historical rates.

Usage:
    python scripts/build_dapan_prior.py
    python scripts/build_dapan_prior.py --input data/external/dapan/camp_hero_rank_20261105.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kplbp.paths import PROCESSED_DIR, REPORTS_DIR  # noqa: E402

PREFIX = {1: "all", 3: "peak", 4: "top", 5: "match"}
SEGMENT_NAME = {1: "所有段位", 3: "巅峰赛1350+", 4: "顶端排位", 5: "赛事"}
POSITION_NAME = {0: "全部分路", 1: "对抗路", 2: "中路", 3: "发育路", 4: "游走", 5: "打野"}


def latest_snapshot(dapan_dir: Path) -> Path:
    files = sorted(dapan_dir.glob("camp_hero_rank_*.csv"))
    if not files:
        raise SystemExit(f"no snapshot under {dapan_dir}; run scripts/scrape_dapan.py first")
    return files[-1]


def pick_row(group: pd.DataFrame) -> pd.Series:
    all_lane = group[group["position"] == 0]
    if len(all_lane):
        return all_lane.iloc[0]
    # Primary lane = highest pick rate; tie-break by ban rate.
    return group.sort_values(["pick_rate", "ban_rate"], ascending=False).iloc[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--dapan-dir", type=Path, default=Path("data/external/dapan"))
    parser.add_argument("--out", type=Path, default=PROCESSED_DIR / "dapan_prior.parquet")
    args = parser.parse_args()

    path = args.input or latest_snapshot(args.dapan_dir)
    df = pd.read_csv(path)
    print(f"[dapan] input {path} rows={len(df)}")
    df = df.drop_duplicates(subset=["segment", "position", "event_id", "rank_id", "hero_id"])

    # Heroes that appear multiple times across rankId/position lists: collapse.
    rows: dict[int, dict] = {}
    coverage: dict[str, dict] = {}
    for segment, prefix in PREFIX.items():
        sub = df[df["segment"] == segment]
        if segment == 5:
            # Use the overall event rows when available; fall back to all rows.
            overall = sub[sub["event_id"].isna()]
            sub = overall if len(overall) else sub
        coverage[SEGMENT_NAME[segment]] = {
            "rows": int(len(sub)),
            "heroes": int(sub["hero_id"].nunique()),
            "positions": sorted(int(p) for p in sub["position"].unique()),
        }
        for hid, g in sub.groupby("hero_id"):
            r = pick_row(g)
            entry = rows.setdefault(
                int(hid),
                {
                    "hero_id": int(hid),
                    "hero_name": r["hero_name"],
                    "hero_career": r["hero_career"],
                    "hero_icon": r["hero_icon"],
                },
            )
            entry[f"{prefix}_win_rate"] = float(r["win_rate"]) if pd.notna(r["win_rate"]) else None
            entry[f"{prefix}_pick_rate"] = float(r["pick_rate"]) if pd.notna(r["pick_rate"]) else None
            entry[f"{prefix}_ban_rate"] = float(r["ban_rate"]) if pd.notna(r["ban_rate"]) else None
            entry[f"{prefix}_t_rank"] = r["t_rank"]
            entry[f"{prefix}_position"] = POSITION_NAME.get(int(r["position"]), str(r["position"]))
            entry[f"{prefix}_api_update_time"] = r["api_update_time"]

    prior = pd.DataFrame(rows.values())
    if prior.empty:
        raise SystemExit("empty prior")

    # Attach KPL hero id/name/role for cross-source checks.
    try:
        heroes = pd.read_parquet(PROCESSED_DIR / "heroes.parquet")
        prior = prior.merge(
            heroes[["hero_id", "hero_name", "role"]].rename(
                columns={"hero_name": "kpl_hero_name", "role": "kpl_role"}
            ),
            on="hero_id",
            how="left",
        )
    except Exception as exc:
        print(f"[warn] KPL hero merge skipped: {exc}")

    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    prior.to_parquet(out, index=False)
    prior.to_csv(out.with_suffix(".csv"), index=False, encoding="utf-8-sig")

    # Per-event KPL stats are useful as an independent meta validation.
    match = df[(df["segment"] == 5) & df["event_id"].notna()].copy()
    if len(match):
        match.to_csv(REPORTS_DIR / "dapan_match_events.csv", index=False, encoding="utf-8-sig")

    # Coverage against the simulator's action space.
    missing: list[int] = []
    try:
        spec = json.loads((PROCESSED_DIR.parent / "models" / "feature_spec_full.json").read_text(encoding="utf-8"))
        spec_ids = set(int(x) for x in spec["hero_ids"])
        covered = set(int(x) for x in prior["hero_id"])
        missing = sorted(spec_ids - covered)
        coverage["simulator_pool"] = len(spec_ids)
        coverage["covered_in_simulator_pool"] = len(spec_ids & covered)
        coverage["missing_in_simulator_pool"] = len(missing)
        coverage["missing_hero_ids"] = missing
    except Exception as exc:
        coverage["simulator_pool_error"] = str(exc)

    coverage["snapshot"] = str(path)
    coverage["unique_heroes"] = int(prior["hero_id"].nunique())
    coverage["api_update_times"] = sorted(
        {str(x) for x in df["api_update_time"].dropna().unique()}
    )
    coverage["caveats"] = [
        "公开分享页每次仅返回 Top 10，覆盖的是榜单头部英雄，不是全量英雄。",
        "公开 H5 无精确 2000-2500 巅峰赛分段；peak=巅峰赛1350+，top=顶端排位。",
        "未调用需要登录态的 detail 接口。",
    ]
    (REPORTS_DIR / "dapan_coverage.json").write_text(
        json.dumps(coverage, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(coverage, ensure_ascii=False, indent=2))
    print(f"[dapan] wrote {out} and {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
