"""Validate the Camp 大盘 snapshot against the KPL archive.

Checks
------
1. Camp 赛事 segment (event 20260004, 2026 annual finals) vs our KPL games
   from league 20260004: pick rate / ban rate / win rate rank correlation.
2. Camp 巅峰赛1350+ vs KPL 2025-26: pick rate / ban rate correlation.

Output: reports/dapan_validation.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kplbp.paths import GAMES_PARQUET, PROCESSED_DIR, REPORTS_DIR


def kpl_rates(games: pd.DataFrame) -> pd.DataFrame:
    rows: dict[int, dict] = {}
    for r in games.itertuples(index=False):
        n = 1
        for hid, won in [(h, 1 if r.blue_win else 0) for h in r.picks_blue] + [
            (h, 0 if r.blue_win else 1) for h in r.picks_red
        ]:
            d = rows.setdefault(hid, {"hero_id": int(hid), "picks": 0, "wins": 0, "bans": 0})
            d["picks"] += n
            d["wins"] += won
        for hid in list(r.bans_blue) + list(r.bans_red):
            d = rows.setdefault(hid, {"hero_id": int(hid), "picks": 0, "wins": 0, "bans": 0})
            d["bans"] += 1
    n_games = max(1, len(games))
    out = pd.DataFrame(rows.values())
    out["kpl_pick_rate"] = out["picks"] / n_games
    out["kpl_ban_rate"] = out["bans"] / n_games
    out["kpl_win_rate"] = out["wins"] / out["picks"].clip(lower=1)
    return out


def corr(a: pd.Series, b: pd.Series) -> dict:
    mask = a.notna() & b.notna()
    if mask.sum() < 3:
        return {"n": int(mask.sum())}
    return {
        "n": int(mask.sum()),
        "spearman": float(spearmanr(a[mask], b[mask]).statistic),
        "pearson": float(np.corrcoef(a[mask], b[mask])[0, 1]),
    }


def main() -> None:
    games = pd.read_parquet(GAMES_PARQUET)
    prior = pd.read_csv(PROCESSED_DIR / "dapan_prior.csv")
    kpl = kpl_rates(games)

    # 2025-26 KPL vs Camp peak
    kpl_2526 = kpl_rates(games[games["year"] >= 2025])
    peak = prior.merge(kpl_2526, on="hero_id", how="inner")
    peak_checks = {
        "pick_rate": corr(peak["peak_pick_rate"], peak["kpl_pick_rate"]),
        "ban_rate": corr(peak["peak_ban_rate"], peak["kpl_ban_rate"]),
        "win_rate": corr(peak["peak_win_rate"], peak["kpl_win_rate"]),
    }

    # 2026 annual finals KPL vs Camp event 20260004
    event_path = REPORTS_DIR / "dapan_match_events.csv"
    event_checks = {}
    if event_path.exists():
        ev = pd.read_csv(event_path)
        ev["event_id"] = ev["event_id"].astype(str).str.replace(r"\.0$", "", regex=True)
        ev = ev[ev["event_id"] == "20260004"]
        ev = ev[ev["segment"] == 5]
        # Collapse all-lane/lane rows to one per hero (prefer all lanes).
        ev = ev.sort_values(["position"]).drop_duplicates("hero_id", keep="first")
        kpl_event = kpl_rates(games[games["league_id"] == "20260004"])
        merged = ev.merge(kpl_event, on="hero_id", how="inner")
        event_checks = {
            "n_event_rows": int(len(ev)),
            "n_overlap": int(len(merged)),
            "pick_rate": corr(merged["pick_rate"], merged["kpl_pick_rate"]),
            "ban_rate": corr(merged["ban_rate"], merged["kpl_ban_rate"]),
            "win_rate": corr(merged["win_rate"], merged["kpl_win_rate"]),
            "top_event": ev.sort_values("ban_rate", ascending=False)[
                ["hero_name", "win_rate", "pick_rate", "ban_rate"]
            ].head(10).to_dict(orient="records"),
        }
    else:
        event_checks = {"error": "dapan_match_events.csv missing"}

    out = {
        "peak_1350_vs_kpl_2025_26": {
            "overlap_heroes": int(len(peak)),
            "checks": peak_checks,
        },
        "camp_event_20260004_vs_kpl_league_20260004": event_checks,
        "caveats": [
            "Camp 分享页每项只返回 Top 10，交集英雄偏头部，相关性不能代表全英雄。",
            "Camp 胜率/出场率/Ban率 的统计口径（段位、时间窗）以营地为准。",
            "KPL pick_rate = 出场局数 / 总局数；ban_rate = 被 Ban 局数 / 总局数。",
        ],
    }
    (REPORTS_DIR / "dapan_validation.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
