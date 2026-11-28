"""Aggregate 2000-2500 Camp player BP into a hero meta prior.

The raw data is the local, privacy-preserving ``player_bp_peak.parquet``
built from the authorized Camp scraper.  Each battle contributes 5 bans and
5 picks per side.  We only export hero-level rates, never player IDs.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/processed/player_bp_peak.parquet"
OUT = ROOT / "data/processed/camp_ranked_meta.parquet"
REPORT = ROOT / "reports/camp_ranked_meta.json"


def main() -> None:
    df = pd.read_parquet(SRC)
    for col in ("winCamp", "acntCamp", "target_won"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ("gameSeq", "gameSvr", "relaySvr"):
        df[col] = df[col].astype(str)
    df["bkey"] = df[["gameSeq", "gameSvr", "relaySvr"]].agg("|".join, axis=1)
    df = df.drop_duplicates(["bkey", "team", "kind", "hero_id", "order"])

    pick, ban, win = Counter(), Counter(), Counter()
    for bkey, g in df.groupby("bkey", sort=False):
        wc = g["winCamp"].dropna()
        if not len(wc):
            continue
        wc = int(wc.iloc[0])
        for row in g.itertuples(index=False):
            hid = int(row.hero_id)
            if row.kind == "pick":
                pick[hid] += 1
                if (row.team == "blue" and wc == 1) or (row.team == "red" and wc == 2):
                    win[hid] += 1
            else:
                ban[hid] += 1

    n = int(df["bkey"].nunique())
    rows = []
    for hid in sorted(set(pick) | set(ban)):
        rows.append(
            {
                "hero_id": hid,
                "pick": int(pick[hid]),
                "ban": int(ban[hid]),
                "win": int(win[hid]),
                "pick_rate": pick[hid] / n,
                "ban_rate": ban[hid] / n,
                "win_rate": win[hid] / pick[hid] if pick[hid] else np.nan,
            }
        )
    out = pd.DataFrame(rows).sort_values(["ban", "pick"], ascending=False)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False)
    hero_ids = out["hero_id"].to_numpy(dtype=np.int64)
    ban_base = float(out["ban_rate"].mean())
    pick_base = float(out["pick_rate"].mean())
    ban_log = np.clip(np.log((out["ban_rate"].to_numpy() + 1e-4) / (ban_base + 1e-4)), -1.5, 1.5)
    pick_log = np.clip(np.log((out["pick_rate"].to_numpy() + 1e-4) / (pick_base + 1e-4)), -1.5, 1.5)
    np.savez(OUT.with_suffix(".npz"), hero_ids=hero_ids, ban_log_odds=ban_log, pick_log_odds=pick_log)
    report = {
        "battles": n,
        "heroes": int(len(out)),
        "players": int(df["source_user_id"].nunique()),
        "time_min": str(df["battle_time"].min()),
        "time_max": str(df["battle_time"].max()),
        "top_ban": out.head(12)[["hero_id", "ban", "ban_rate"]].to_dict("records"),
        "top_pick": out.head(12)[["hero_id", "pick", "pick_rate"]].to_dict("records"),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"[camp-meta] wrote {OUT}")


if __name__ == "__main__":
    main()
