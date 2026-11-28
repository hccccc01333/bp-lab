"""
D1 shared data layer: game-level peak table, hero-strength priors, feature builder.
All reads are from dapan_bp/data/processed (local copies). Writes nothing by itself.

Key口径 decisions (documented in reports/D1_labels.md and D1_value_model.md):
- target_won is ACCOUNT-perspective: target_won == (acntCamp == winCamp), verified 100%.
  Game-level winner is winCamp (1/2), consistent in 2967/2971 raw games.
- camp1 is mapped to team 'blue' by convention; all features are camp1-minus-camp2
  differences, so AUC is invariant to a global camp/team swap (only coefficient sign flips).
- Multiple account records of the same battle_ts are deduplicated: same BP, different
  scraper perspective; keep first occurrence per global_order.
"""
import os
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = os.path.join(ROOT, "dapan_bp", "data", "processed")

RANK_MAP = {"T0": 3.0, "T1": 2.0, "T2": 1.0, "T3": 0.0}
SHRINK_K = 0.05  # same k as KPL bp_decision_aid.md


# ----------------------------------------------------------------------------
# 1. game-level peak table
# ----------------------------------------------------------------------------
def load_peak_games(verbose=False):
    """Return one row per battle_ts with 5 picks per camp, winner label, order, skill."""
    d = pd.read_parquet(os.path.join(DATA, "player_bp_peak.parquet"))
    d = d.sort_values(["battle_ts", "global_order"], kind="stable")
    recs = []
    for ts, grp in d.groupby("battle_ts", sort=False):
        wc = grp["winCamp"].dropna()
        if len(wc) == 0:
            continue
        wm = wc.mode()
        if len(wm) != 1:
            continue  # conflicting winner labels across accounts
        winner_camp = int(float(wm.iloc[0]))

        g = grp.drop_duplicates("global_order")
        picks = g[g["kind"] == "pick"].sort_values("global_order")
        if len(picks) != 10:
            continue
        by_team = {}
        ok = True
        for tm in ["blue", "red"]:
            pp = picks[picks["team"] == tm]
            if len(pp) != 5:
                ok = False
                break
            by_team[tm] = pp
        if not ok:
            continue

        # order sequence: hand -> (global_order, team, kind, hero_id)
        seq = []
        for _, r in g.sort_values("global_order").iterrows():
            seq.append((int(r["global_order"]), str(r["team"]), str(r["kind"]), int(r["hero_id"])))

        # account-specific fields: first 20 original rows of this battle_ts
        first = grp.head(20)
        ms = first["masterScore"].dropna()
        ph = first["player_hash"].dropna()
        ac = first["acntCamp"].dropna()
        tw = first["target_won"].dropna()
        dt = (pd.to_datetime(float(ts), unit="s", utc=True) + pd.Timedelta(hours=8))

        recs.append({
            "battle_ts": float(ts),
            "game_key": f"peak_{int(ts)}",
            "date": dt.date().isoformat(),
            "datetime": dt,
            "master_score": float(ms.mean()) if len(ms) else np.nan,
            "player_hash": str(ph.iloc[0]) if len(ph) else None,
            "acnt_camp": int(float(ac.mode().iloc[0])) if len(ac) else None,
            "target_won": int(float(tw.mode().iloc[0])) if len(tw) else None,
            "winner_camp": winner_camp,
            # camp1 = blue by convention; y=1 iff camp1 wins
            "y": 1 if winner_camp == 1 else 0,
            "picks_blue": [int(x) for x in by_team["blue"]["hero_id"].tolist()],
            "picks_red": [int(x) for x in by_team["red"]["hero_id"].tolist()],
            "bans_blue": [int(x) for x in g[(g["kind"] == "ban") & (g["team"] == "blue")]["hero_id"].tolist()],
            "bans_red": [int(x) for x in g[(g["kind"] == "ban") & (g["team"] == "red")]["hero_id"].tolist()],
            "seq": seq,
        })
    out = pd.DataFrame(recs)
    if verbose:
        print(f"[d1_common] peak games: {len(out)}, date {out.date.min()}..{out.date.max()}, "
              f"camp1 win {out.y.mean():.4f}")
    return out


# ----------------------------------------------------------------------------
# 2. hero-strength priors
# ----------------------------------------------------------------------------
def _shrunk_win(wr, pr, k=SHRINK_K):
    """win-rate shrinkage toward 0.5 using pick_rate as precision proxy."""
    if pd.isna(wr) or pd.isna(pr):
        return np.nan
    return (wr * pr + 0.5 * k) / (pr + k)


def load_priors(snapshot="new"):
    """Return dict metric_name -> {hero_id: strength gain}. gain centered at 0 where sensible."""
    fn = "dapan_prior.parquet" if snapshot == "new" else "dapan_prior_20261105.parquet"
    x = pd.read_parquet(os.path.join(DATA, fn))
    out = {}
    for tier in ["peak", "all", "top", "match"]:
        wr = f"{tier}_win_rate"
        pr = f"{tier}_pick_rate"
        br = f"{tier}_ban_rate"
        rk = f"{tier}_t_rank"
        out[f"{tier}_win"] = {int(h): _shrunk_win(w, p) - 0.5
                              for h, w, p in zip(x.hero_id, x[wr], x[pr])}
        out[f"{tier}_pick"] = {int(h): (p - x[pr].median()) if pd.notna(p) else np.nan
                               for h, p in zip(x.hero_id, x[pr])}
        out[f"{tier}_ban"] = {int(h): (b - x[br].median()) if pd.notna(b) else np.nan
                              for h, b in zip(x.hero_id, x[br])}
        out[f"{tier}_trank"] = {int(h): (RANK_MAP.get(r, np.nan) - 2.0) if pd.notna(r) else np.nan
                                for h, r in zip(x.hero_id, x[rk])}
    return out


def load_empirical_prior(games_train, prior_games=20.0, min_games=0):
    """Hero win-rate gain computed ONLY from training games (as-of).
    prior_games = pseudo-count strength (in games) shrinking toward 0.5."""
    from collections import defaultdict
    w = defaultdict(lambda: [0, 0])  # hero -> [wins, appearances]
    for _, r in games_train.iterrows():
        y = int(r["y"])
        for h in r["picks_blue"]:
            w[h][0] += y; w[h][1] += 1
        for h in r["picks_red"]:
            w[h][0] += (1 - y); w[h][1] += 1
    prior = {}
    for h, (nw, n) in w.items():
        if n < min_games:
            continue
        prior[h] = (nw + 0.5 * prior_games) / (n + prior_games) - 0.5
    return prior


def load_kpl_prior(games, date_cut=None, min_picks=20):
    """Hero win-rate gain from KPL games.parquet (read-only reference)."""
    g = games.copy()
    if date_cut is not None:
        g = g[g["date"] < pd.Timestamp(date_cut)]
    from collections import defaultdict
    w = defaultdict(lambda: [0, 0])
    for _, r in g.iterrows():
        y = int(r["blue_win"])
        for h in (r["picks_blue"] if isinstance(r["picks_blue"], (list, np.ndarray)) else []):
            h = int(h); w[h][0] += y; w[h][1] += 1
        for h in (r["picks_red"] if isinstance(r["picks_red"], (list, np.ndarray)) else []):
            h = int(h); w[h][0] += (1 - y); w[h][1] += 1
    return {h: (nw + 0.5 * 3) / (n + 3) - 0.5
            for h, (nw, n) in w.items() if n >= min_picks}


# ----------------------------------------------------------------------------
# 3. feature builder
# ----------------------------------------------------------------------------
def lineup_V(games, prior, n_picks=5, side="both", hand_limit=None):
    """
    V = sum(gain of camp1 picks) - sum(gain of camp2 picks).
    side='both': both camps' picks; hand_limit: keep only first `hand_limit` BP hands
                 (global_order < hand_limit) to build a partial-lineup V.
    Unknown heroes contribute 0.
    Missing values map to 0 (documented).
    """
    out = np.zeros(len(games), dtype=float)
    for i, r in enumerate(games.itertuples(index=False)):
        v1 = v2 = 0.0
        if hand_limit is None:
            p1, p2 = list(r.picks_blue), list(r.picks_red)
        else:
            p1, p2 = [], []
            for order, tm, kind, h in r.seq:
                if order >= hand_limit or kind != "pick":
                    continue
                (p1 if tm == "blue" else p2).append(h)
        p1 = p1[:n_picks]; p2 = p2[:n_picks]
        v1 = sum(prior.get(h, 0.0) if pd.notna(prior.get(h, 0.0)) else 0.0 for h in p1)
        v2 = sum(prior.get(h, 0.0) if pd.notna(prior.get(h, 0.0)) else 0.0 for h in p2)
        out[i] = v1 - v2
    return out


def ban_V(games, prior, hand_limit=None):
    """V from bans (negative of opponent-ban strength): + = we banned strong heroes."""
    out = np.zeros(len(games), dtype=float)
    for i, r in enumerate(games.itertuples(index=False)):
        b1, b2 = [], []
        for order, tm, kind, h in r.seq:
            if hand_limit is not None and order >= hand_limit:
                continue
            if kind != "ban":
                continue
            (b1 if tm == "blue" else b2).append(h)
        s1 = sum(prior.get(h, 0.0) if pd.notna(prior.get(h, 0.0)) else 0.0 for h in b1)
        s2 = sum(prior.get(h, 0.0) if pd.notna(prior.get(h, 0.0)) else 0.0 for h in b2)
        out[i] = s1 - s2  # more strength banned by camp1 => positive
    return out
