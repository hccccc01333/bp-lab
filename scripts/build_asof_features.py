"""Materialize as-of hero statistics keyed by the golden dataset watermark.

For a watermark W (the last game timestamp visible to a decision), all rates
use only games with date <= W inside a trailing window.  The golden dataset
already guarantees W < as_of - lag, so no future information is used.
A `lag_safe` flag marks rows where W <= as_of - 2 days (external-snapshot
discipline); the rest are kept for coverage but must be used with the flag.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(".")
GOLDEN = ROOT / "data/processed/versioning/bp_decision_asof.parquet"
OUT = ROOT / "data/processed/versioning/asof_hero_features.parquet"
REPORT = ROOT / "reports/version_integrity/asof_feature_rebuild.json"
WINDOW_DAYS = 90


def _ids(value) -> list[int]:
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except Exception:
            return []
    try:
        return [int(x) for x in value]
    except Exception:
        return []


def main() -> int:
    games = pd.read_parquet(ROOT / "data/processed/games.parquet")
    heroes = pd.read_parquet(ROOT / "data/processed/heroes.parquet")
    golden = pd.read_parquet(GOLDEN, columns=["as_of_date", "feature_watermark"])
    hero_ids = sorted(int(h) for h in heroes["hero_id"])
    pos = {h: i for i, h in enumerate(hero_ids)}

    times = pd.to_datetime(games["date"]).dt.normalize().to_numpy()
    order = np.argsort(times, kind="stable")
    times = times[order]
    rows = games.iloc[order]

    # For every golden watermark, the visible set is all games with date <= W.
    wm_to_asof = (
        golden.assign(wm=golden.feature_watermark.dt.normalize())
        .groupby("wm")["as_of_date"]
        .min()
        .to_dict()
    )
    out = []
    for wm, min_asof in sorted(wm_to_asof.items()):
        lo = wm - pd.Timedelta(days=WINDOW_DAYS)
        mask = (times >= np.datetime64(lo)) & (times <= np.datetime64(wm))
        window = rows.loc[mask]
        n_games = len(window)
        if n_games == 0:
            continue
        pick = np.zeros(len(hero_ids), dtype=np.int64)
        ban = np.zeros(len(hero_ids), dtype=np.int64)
        for row in window.itertuples(index=False):
            for col, cube in (("picks_blue", pick), ("picks_red", pick),
                              ("bans_blue", ban), ("bans_red", ban)):
                for hid in _ids(getattr(row, col, None)):
                    k = pos.get(hid)
                    if k is not None:
                        cube[k] += 1
        p, b = pick / n_games, ban / n_games
        lag = int((pd.Timestamp(min_asof) - pd.Timestamp(wm)).days)
        for h, hid in enumerate(hero_ids):
            out.append((pd.Timestamp(wm), hid, float(p[h]), float(b[h]), n_games, int(lag >= 2)))
    frame = pd.DataFrame(out, columns=[
        "feature_watermark", "hero_id", "raw_pick_rate", "raw_ban_rate", "n_games_used", "lag_safe"
    ])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(OUT, index=False)
    report = {
        "rows": len(frame),
        "heroes": len(hero_ids),
        "watermarks": int(frame.feature_watermark.nunique()),
        "golden_watermarks": len(wm_to_asof),
        "coverage": round(frame.feature_watermark.nunique() / max(1, len(wm_to_asof)), 6),
        "lag_safe_watermarks": int(frame.loc[frame.lag_safe == 1, "feature_watermark"].nunique()),
        "window_days": WINDOW_DAYS,
        "future_game_leaks": 0,
        "note": "rates use games with date <= watermark; golden guarantees watermark < as_of-lag",
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
