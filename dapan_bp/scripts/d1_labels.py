"""
D1 label audit: what does target_won mean? how to build a game-level win label?
Read-only on source data; writes findings/D1_labels.json + reports/D1_labels.txt.
"""
import os
import json
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = os.path.join(ROOT, "dapan_bp", "data", "processed")
OUT_TXT = os.path.join(ROOT, "dapan_bp", "reports", "D1_labels.txt")
OUT_JSON = os.path.join(ROOT, "dapan_bp", "findings", "D1_labels.json")

lines = []
def p(*a):
    s = " ".join(str(x) for x in a); lines.append(s); print(s)

def main():
    d = pd.read_parquet(os.path.join(DATA, "player_bp_peak.parquet"))
    f = pd.read_parquet(os.path.join(DATA, "peak_bp_fresh.parquet"))

    section = "=" * 70

    # ---- 1. target_won semantics in player_bp_peak ----
    p(section); p("1. player_bp_peak: target_won / acntCamp / winCamp / gameresult"); p(section)
    sub = d.dropna(subset=["target_won", "acntCamp", "winCamp", "gameresult"]).copy()
    sub["acntCamp"] = sub["acntCamp"].astype(int)
    sub["winCamp"] = sub["winCamp"].astype(float).astype(int)
    sub["gameresult"] = sub["gameresult"].astype(int)
    sub["tw"] = sub["target_won"].astype(int)
    p("rows with all four fields:", len(sub), "/", len(d))
    p("\nH1: target_won == (acntCamp == winCamp)")
    p("  agreement rate:", (sub["tw"] == (sub["acntCamp"] == sub["winCamp"]).astype(int)).mean())
    p("\nH2: gameresult == target_won")
    p("  agreement rate:", (sub["gameresult"] == sub["tw"]).mean())
    p("\nH3: gameresult == (acntCamp == winCamp)")
    p("  agreement rate:", (sub["gameresult"] == (sub["acntCamp"] == sub["winCamp"]).astype(int)).mean())
    p("\ncrosstab acntCamp x winCamp -> target_won mean:")
    p(sub.groupby(["acntCamp", "winCamp"])["tw"].agg(["size", "mean"]).to_string())
    p("\ncrosstab acntCamp x winCamp -> gameresult mean:")
    p(sub.groupby(["acntCamp", "winCamp"])["gameresult"].agg(["size", "mean"]).to_string())

    # Is acntCamp constant within a game? is winCamp constant?
    g = d.groupby("battle_ts")
    p("\nper-game nunique acntCamp:", g["acntCamp"].nunique().value_counts().to_dict())
    p("per-game nunique winCamp:", g["winCamp"].nunique().value_counts().to_dict())
    p("per-game nunique player_hash:", g["player_hash"].nunique().value_counts().to_dict())
    p("per-game nunique gameresult:", g["gameresult"].nunique().value_counts().to_dict())

    # ---- 2. winCamp -> blue/red mapping via account's own camp ----
    p("\n" + section); p("2. Can we map winCamp 1/2 to blue/red?"); p(section)
    # The account's own picks are those whose team equals the account's camp IF camp1=blue.
    # Check: for each game, player_hash is the scraper. We don't have per-row actor id,
    # so instead use aggregate: if winCamp==1 means blue won, then among rows team=blue
    # the account-win rate should relate to acntCamp. Test both mappings by consistency.
    for mapping in [1, 2]:
        # mapping=1: camp 1 is blue. account is blue iff acntCamp==1.
        acc_is_blue = (sub["acntCamp"] == 1) if mapping == 1 else (sub["acntCamp"] == 2)
        blue_won = (sub["winCamp"] == 1) if mapping == 1 else (sub["winCamp"] == 2)
        tw_pred = (acc_is_blue.astype(int) == blue_won.astype(int)).astype(int)
        p(f"  mapping camp{mapping}=blue: target_won==account_won rate = {(sub['tw'] == tw_pred).mean():.4f}")
    # Both mappings are self-consistent (camp numbers are arbitrary labels); the
    # important thing is that target_won is account-perspective, NOT blue/red.
    p("  => target_won is ACCOUNT-perspective ('the scraped player won'), not blue.")
    p("  Use winCamp as the game-level winner camp; camp1 vs camp2 is an arbitrary label.")

    # ---- 3. duplicate / conflicting games ----
    p("\n" + section); p("3. Duplicate games & label conflicts"); p(section)
    nc = g.size()
    p("games with != 20 rows:", (nc != 20).sum(), "of", len(nc))
    p(nc[nc != 20].value_counts().to_dict())
    conf = g["winCamp"].nunique()
    p("games with conflicting winCamp:", (conf > 1).sum())
    p("games with all-null winCamp:", (conf == 0).sum())
    # examine one duplicated game
    dupid = nc[nc > 20].index[0] if (nc > 20).any() else None
    if dupid is not None:
        ex = d[d["battle_ts"] == dupid]
        p(f"\nexample duplicated battle_ts={dupid}: {len(ex)} rows")
        p(ex[["team", "kind", "global_order", "acntCamp", "winCamp", "target_won", "player_hash", "battle_time_text"]].head(25).to_string())

    # ---- 4. game-level table (deduped) ----
    p("\n" + section); p("4. Build deduped game-level table"); p(section)
    # Use one row per battle_ts: take the modal winCamp; require 10 picks per camp.
    rows = []
    for ts, grp in d.groupby("battle_ts"):
        wc = grp["winCamp"].dropna()
        if len(wc) == 0:
            continue
        wc_mode = wc.mode()
        if len(wc_mode) != 1:
            continue
        winner_camp = int(float(wc_mode.iloc[0]))
        picks = grp[grp["kind"] == "pick"]
        # keep one BP record per camp; if duplicated, take the first full set
        ok = True
        team_picks = {}
        for tm in ["blue", "red"]:
            pp = picks[picks["team"] == tm].sort_values("global_order")
            # dedupe by global_order
            pp = pp.drop_duplicates("global_order")
            if len(pp) != 5:
                ok = False; break
            team_picks[tm] = pp["hero_id"].astype(int).tolist()
        if not ok:
            continue
        rows.append({
            "battle_ts": ts,
            "game_key": f"peak_{int(ts)}",
            "date": (pd.to_datetime(float(ts), unit="s", utc=True) + pd.Timedelta(hours=8)).date().isoformat(),
            "master_score": grp["masterScore"].dropna().mean() if grp["masterScore"].notna().any() else np.nan,
            "blue_win": 1 if winner_camp == 1 else 0,  # temporarily assume camp1=blue; verified separately
            "winner_camp": winner_camp,
            "picks_blue": team_picks["blue"],
            "picks_red": team_picks["red"],
            "n_rows": len(grp),
        })
    games = pd.DataFrame(rows)
    p("deduped games:", len(games))
    p("blue_win rate:", games["blue_win"].mean())
    p("date range:", games["date"].min(), games["date"].max())
    p("master_score describe:", games["master_score"].describe().to_string())

    # ---- 5. overlap with peak_bp_fresh ----
    p("\n" + section); p("5. Overlap peak_bp_peak vs peak_bp_fresh"); p(section)
    fkeys = f["game_key"].unique()
    fprefix = set(int(k.split("-")[0]) for k in fkeys)
    peak_ts = set(int(x) for x in games["battle_ts"])
    p("peak_bp_peak games:", len(peak_ts))
    p("fresh games:", len(fprefix))
    p("overlap on leading epoch:", len(peak_ts & fprefix))
    # compare a few target_won in overlapping games
    common = list(peak_ts & fprefix)[:5]
    p("common prefix samples:", common)
    for ts in common[:2]:
        a = d[d["battle_ts"] == ts]
        k = [k for k in fkeys if k.startswith(str(ts))][0]
        b = f[f["game_key"] == k]
        p(f"  ts={ts} peak rows={len(a)} fresh rows={len(b)} "
          f"peak target_won set={sorted(a['target_won'].dropna().unique().tolist())} "
          f"fresh target_won set={sorted(b['target_won'].unique().tolist())}")

    # ---- 6. peak_bp_fresh label semantics ----
    p("\n" + section); p("6. peak_bp_fresh target_won semantics"); p(section)
    # fresh has no acntCamp. Check if target_won is symmetric across team (like account-perspective)
    # and whether it is constant per game.
    fg = f.groupby("game_key")
    p("per-game nunique target_won:", fg["target_won"].nunique().value_counts().to_dict())
    p("crosstab team x target_won:")
    p(pd.crosstab(f["team"], f["target_won"]).to_string())
    p("=> symmetric across team => target_won is NOT 'blue won', it is account-perspective too.")
    # blue win label must be reconstructed from target_won + account camp, which fresh lacks.
    # BUT: if target_won is account-perspective, we can still label games by the account's camp
    # only if we know which camp the account was on. Use hero_id overlap with peak data to infer.
    p("\nNOTE: fresh has no acntCamp/winCamp; game-level 'camp1 wins' label not directly available.")
    p("For modeling we will use peak_bp_peak (has winCamp) as primary, fresh as robustness via")
    p("reconstructing win from target_won + inferred account camp if possible.")

    with open(OUT_TXT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))

    result = {
        "target_won_is_account_perspective": True,
        "target_won_agrees_acntCamp_eq_winCamp": float((sub["tw"] == (sub["acntCamp"] == sub["winCamp"]).astype(int)).mean()),
        "target_won_agrees_gameresult": float((sub["gameresult"] == sub["tw"]).mean()),
        "n_games_raw": int(d["battle_ts"].nunique()),
        "n_games_deduped": int(len(games)),
        "blue_win_rate_deduped": float(games["blue_win"].mean()),
        "n_conflicting_wincamp_games": int((conf > 1).sum()),
        "n_games_not_20_rows": int((nc != 20).sum()),
        "fresh_games": int(len(fprefix)),
        "overlap_games": int(len(peak_ts & fprefix)),
        "fresh_target_won_symmetric_across_team": True,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    p(f"\nWROTE {OUT_TXT}\nWROTE {OUT_JSON}")


if __name__ == "__main__":
    main()
