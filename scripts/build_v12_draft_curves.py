"""Build the fixed V12 draft-curve validation set (Experiment A).

Freezes the 2026-06-17 ~ 2026-10-16 overlap between the V12 in-game model's
`site_live_history.json` (p8/p12/p16) and KPL BP archives.  All orientation
conversions follow docs/data_orientation_audit.md: one view only, no mixing.

Usage
-----
    python -I scripts/build_v12_draft_curves.py

Output
------
    data/processed/v12_draft_curves.parquet   (rebuildable, gitignored)
    reports/v12_draft_curves.json             (build audit)
"""

from __future__ import annotations
import os

import json
import sys
from pathlib import Path

import pandas as pd

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

ROOT = Path(__file__).resolve().parents[1]
EXT = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / ""

LIVE = EXT / "data/realtime/site_live_history.json"
RAW = EXT / "data/processed/prematch_games_raw.jsonl"
WALK = EXT / "reports/prematch_walkforward_v2_predictions.csv"
OUT = ROOT / "data/processed/v12_draft_curves.parquet"
AUDIT = ROOT / "reports/v12_draft_curves.json"

START = "2026-06-17"
END = "2026-10-16"
HEROES = ROOT / "data/processed/heroes.parquet"


def _first_at_or_after(pts: list, minute: float) -> float | None:
    """First snapshot at/after `minute`; no interpolation (pre-registered)."""
    best = None
    for snap in pts or []:
        try:
            t, p = float(snap[0]), float(snap[1])
        except (ValueError, TypeError, IndexError):
            continue
        if t >= minute and (best is None or t < best[0]):
            best = (t, p)
    return best[1] if best else None


def main() -> None:
    live = json.loads(LIVE.read_text(encoding="utf-8"))

    raw = {}
    with RAW.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            raw[str(row["battle_id"])] = row

    walk = pd.read_csv(WALK, dtype={"match_id": str})
    walk = (walk.sort_values("date")
                .drop_duplicates("match_id", keep="last")
                .set_index("match_id"))

    hero_ids = set(pd.read_parquet(HEROES)["hero_id"].astype(int))

    audit = {
        "live_total": len(live),
        "in_window": 0, "raw_missing": 0, "walk_missing": 0,
        "bad_picks": 0, "no_p8": 0, "win_conflict": 0, "kept": 0,
    }
    rows = []
    for bid, rec in live.items():
        date = str(rec.get("date") or "")
        if not (START <= date <= END):
            continue
        audit["in_window"] += 1

        g = raw.get(str(bid))
        if g is None:
            audit["raw_missing"] += 1
            continue
        mid = str(g.get("match_id") or rec.get("matchId") or "")
        if mid not in walk.index:
            audit["walk_missing"] += 1
            continue

        camp1_is_t1 = bool(g.get("camp1_is_team1"))
        p1 = [int(x["hero_id"]) for x in (g.get("picks1") or [])]
        p2 = [int(x["hero_id"]) for x in (g.get("picks2") or [])]
        blue, red = (p1, p2) if camp1_is_t1 else (p2, p1)
        if len(blue) != 5 or len(red) != 5 or not set(blue + red) <= hero_ids:
            audit["bad_picks"] += 1
            continue

        pts = rec.get("pts") or []
        p8 = _first_at_or_after(pts, 8.0)
        p12 = _first_at_or_after(pts, 12.0)
        p16 = _first_at_or_after(pts, 16.0)
        if p8 is None:
            audit["no_p8"] += 1
            continue

        y_team1 = int(g.get("y") or 0)
        y_camp1 = y_team1 if camp1_is_t1 else 1 - y_team1
        win = int(rec.get("win") or 0)
        if win not in (1, 2) or (1 if win == 1 else 0) != y_camp1:
            audit["win_conflict"] += 1
            continue

        w = walk.loc[mid]
        p_lr = float(w["p_v1_lr"])
        f_lr = p_lr if camp1_is_t1 else 1.0 - p_lr
        p_elo = float(w["p_elo"])
        f_elo = p_elo if camp1_is_t1 else 1.0 - p_elo

        rows.append({
            "battle_id": str(bid),
            "match_id": mid,
            "league_id": str(g.get("league_id") or rec.get("leagueId") or ""),
            "date": date,
            "game_no": int(g.get("game_no") or 0),
            "team1": str(g.get("team1") or ""),
            "team2": str(g.get("team2") or ""),
            "camp1_is_team1": camp1_is_t1,
            "blue_picks": blue,
            "red_picks": red,
            "y_camp1": y_camp1,
            "p8": p8, "p12": p12, "p16": p16,
            "f_lr": f_lr, "f_v2": (float(w["p_v2_core_lr"]) if camp1_is_t1
                                    else 1.0 - float(w["p_v2_core_lr"])),
            "f_elo": f_elo,
        })

    df = pd.DataFrame(rows)
    audit["kept"] = len(df)
    audit["n_series"] = int(df["match_id"].nunique()) if len(df) else 0
    audit["date_min"] = str(df["date"].min()) if len(df) else None
    audit["date_max"] = str(df["date"].max()) if len(df) else None
    audit["rules"] = {
        "p_definition": "first pts snapshot with t>=8/12/16, no interpolation",
        "orientation": "camp1 view; f flipped by camp1_is_team1",
        "f_source": "prematch_walkforward_v2_predictions.csv:p_v1_lr (out-of-sample)",
        "window": [START, END],
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[out] {OUT}  rows={len(df)} series={audit['n_series']}")
    print(f"[audit] {AUDIT}")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
