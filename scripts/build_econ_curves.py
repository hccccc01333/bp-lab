"""Extract early-game gold curves from 王者营地 raw snapshots.

Produces data/processed/econ_curves.parquet: one row per (battle_id, perspective)
with mean gold-difference in windows 0-4 / 4-7 / 7-10 min, plus winner flag and
camp/team info from BP-project history. Perspective = the side whose BP decisions
we evaluate: gd = own_gold - opp_gold, so positive means that side is ahead.

Only 2026 annual-finals snapshots (2026-10-16 ~ 11-14) are used.
"""
import json, glob, os
import pandas as pd

ROOT = "D:/AI数据分析/项目作品集/02-KPL实时胜率预测系统"
RS = ROOT + "/data/realtime/raw_snapshots"
HIST = ROOT + "/data/history"
OUT = "data/processed/econ_curves.parquet"
WINDOWS = [(0, 4), (4, 7), (7, 10)]
MIN_SNAPS = 8  # need enough points to trust a curve


def extract(bid):
    pts = {}
    for f in glob.glob(RS + "/" + bid + "/*.json"):
        try:
            d = json.load(open(f, encoding="utf-8")).get("data", {})
            dur, g1, g2 = d.get("game_duration"), d.get("camp1", {}).get("gold"), d.get("camp2", {}).get("gold")
            if dur is None or g1 is None or g2 is None:
                continue
            pts[round(dur / 60000.0, 3)] = (g1, g2)
        except Exception:
            pass
    return sorted(pts.items())


def main():
    # history battle metadata: battle_id -> {seq, team1, team2, win_camp, match_id}
    meta = {}
    for f in glob.glob(HIST + "/2026*/matches/*.json"):
        try:
            h = json.load(open(f, encoding="utf-8"))
            mid = str(h["match"]["match_id"])
            for b in h.get("battles", []):
                meta[str(b["battle_id"])] = {
                    "match_id": mid, "seq": b.get("battle_seq"),
                    "team1": b.get("camp1", {}).get("team_name"),
                    "team2": b.get("camp2", {}).get("team_name"),
                    "win_camp": b.get("win_camp"),
                }
        except Exception:
            pass

    bids = [os.path.basename(d) for d in glob.glob(RS + "/*") if os.path.isdir(d)]
    rows = []
    for bid in bids:
        m = meta.get(bid)
        if not m or m.get("win_camp") not in (1, 2):
            continue
        curve = extract(bid)
        if len(curve) < MIN_SNAPS:
            continue
        mins = [t for t, _ in curve]
        if max(mins) < 10:  # need coverage to 10 min
            continue
        # camp1-perspective gold diff per minute
        gdc = {t: g1 - g2 for t, (g1, g2) in curve}
        for camp in (1, 2):
            sgn = 1 if camp == 1 else -1  # perspective gd
            rec = {
                "battle_id": bid, "match_id": m["match_id"], "seq": m["seq"],
                "perspective_camp": camp,
                "team": m["team1"] if camp == 1 else m["team2"],
                "win_camp": m["win_camp"],
                "is_winner": int(camp == m["win_camp"]),
                "n_snaps": len(curve), "max_min": max(mins),
            }
            ok = True
            for lo, hi in WINDOWS:
                vals = [sgn * v for t, v in gdc.items() if lo <= t < hi]
                if len(vals) < 3:
                    ok = False
                    break
                rec[f"gd_{lo}_{hi}"] = sum(vals) / len(vals)
            if ok:
                rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_parquet(OUT, index=False)
    print(f"saved {OUT}: {len(df)} rows / {df.battle_id.nunique()} battles")
    print("qualifying battles:", df.battle_id.nunique(), "date coverage from meta")
    print("perspective balance:", df.perspective_camp.value_counts().to_dict())
    print("winner balance:", df.is_winner.value_counts().to_dict())
    print(df[["gd_0_4", "gd_4_7", "gd_7_10", "is_winner"]].describe().round(0).to_string())


if __name__ == "__main__":
    main()
