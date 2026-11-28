"""Build per-(event, hero) pro stats using ALL position segments (not just top10 overall).

The public Camp endpoint returns top10 per position.  Union across the 6
positions (全部分路 + 5 lanes) covers ~40 heroes per event (vs 10 from 全部分路
alone).  For each hero we prefer its actual-lane row, else the 全部分路 row.

This expands coverage for the version-answer test without any new scraping.

Output: data/processed/hero_event_stats.parquet
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from kplbp.paths import PROCESSED_DIR, REPORTS_DIR  # noqa: E402

RANK = Path("data/external/dapan/camp_hero_rank_20261106.parquet")
OUT = PROCESSED_DIR / "hero_event_stats.parquet"
OUT_MD = REPORTS_DIR / "hero_event_stats.md"

# KPL 2026 positions: 0 对抗路 1 中路 2 发育路 3 打野 4 游走; camp position encode
# camp POSITIONS: 0 全部分路 1 对抗路 2 中路 3 发育路 4 游走 5 打野
CAMP_LANE = {0: 1, 1: 2, 2: 3, 3: 5, 4: 4}  # kpl lane -> camp position


def main() -> None:
    df = pd.read_parquet(RANK)
    pro = df[(df.segment_name == "赛事") & df.event_id.notna()].copy()
    pro["event_id"] = pro["event_id"].astype(str)
    pro["hero_id"] = pro["hero_id"].astype(int)
    pro = pro.dropna(subset=["win_rate", "pick_rate", "ban_rate"])

    # For each (event, hero), pick the row with the most specific position
    # (actual lane preferred over 全部分路). Set specificity: lane=1, overall=0.
    pro["spec"] = (pro["position"] != 0).astype(int)
    pro = pro.sort_values(["event_id", "hero_id", "spec"], ascending=[True, True, False])
    best = pro.drop_duplicates(["event_id", "hero_id"], keep="first").copy()

    out = best[["event_id", "hero_id", "hero_name", "position", "position_name",
                "win_rate", "pick_rate", "ban_rate", "event_pick_count", "event_ban_count"]].copy()
    out = out.rename(columns={"win_rate": "win", "pick_rate": "pick", "ban_rate": "ban",
                              "event_pick_count": "pick_n", "event_ban_count": "ban_n"})
    out["source_position"] = out["position_name"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False)

    lines = ["# Per-event hero stats (all position segments)", "",
             f"- rows (event×hero): {len(out):,}",
             f"- unique heroes: {out.hero_id.nunique():,}", ""]
    for e, g in out.groupby("event_id"):
        lines.append(f"- {e}: {len(g)} heroes, ban range [{g.ban.min():.3f},{g.ban.max():.3f}]")
    lines += ["", "## top ban heroes per event", ""]
    for e, g in out.groupby("event_id"):
        top = g.nlargest(5, "ban")
        lines.append(f"- {e}: " + ", ".join(f"{r.hero_name}({r.ban:.2f}/{r.win:.2f})" for r in top.itertuples()))
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[fullstats] wrote {OUT}: {len(out)} event-hero rows, {out.hero_id.nunique()} heroes", flush=True)
    print("\n".join(lines[6:12]), flush=True)


if __name__ == "__main__":
    main()
