# -*- coding: utf-8 -*-
"""D10 Task 2: is the r=0.9993 ban consensus 'same heroes' or 'same players'?

peak only (fresh has no source_user_id). Split games into two DISJOINT halves in
several ways, recompute ban-share vectors, and see whether r survives:
  RANDOM   : random half of games
  PLAYER   : split by hash(source_user_id) -> no reporter appears in both halves
  TIME     : first vs second half by battle_ts (D2 reported r=0.998)
  ONEPERG  : keep 1 game per reporter, then PLAYER split
  MULTI_VS_SINGLE : reporters with >=2 games vs exactly-1-game reporters
Also quantify reporter concentration (Gini, top-1%/5% share).
"""
from __future__ import annotations
import os, sys, hashlib
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import d10_common as C

OUT = C.OUT
SEED = 20261123


def game_table(q):
    """One row per game (gameSvr,gameSeq) with modal reporter, bans list, ts."""
    b = q[q.kind == "ban"].copy()
    rows = []
    for (sv, sq), g in b.groupby(["gameSvr", "gameSeq"]):
        rep = g.source_user_id.mode()
        rows.append(dict(gameSvr=sv, gameSeq=sq,
                         reporter=str(rep.iloc[0]) if len(rep) else "NA",
                         bans=[int(x) for x in g.hero_id.dropna()],
                         ts=float(g.battle_ts.iloc[0])))
    return pd.DataFrame(rows)


def ban_vector(games_df, universe):
    cnt = np.zeros(len(universe), dtype=float)
    uidx = {h: i for i, h in enumerate(universe)}
    total = 0
    for bans in games_df.bans:
        for h in bans:
            total += 1
            if h in uidx:
                cnt[uidx[h]] += 1
    return cnt / total if total else cnt, total


def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return np.nan
    return float((2*np.arange(1, n+1) - n - 1).dot(x) / (n*x.sum()))


def report(name, g1, g2, universe, seed):
    v1, n1 = ban_vector(g1, universe)
    v2, n2 = ban_vector(g2, universe)
    r, ci = C.boot_corr(v1, v2, kind="pearson", B=2000, seed=seed)
    rs, cis = C.boot_corr(v1, v2, kind="spearman", B=2000, seed=seed+1)
    print(f"  {name:24s} n_games=({len(g1):4d},{len(g2):4d}) bans=({n1:6d},{n2:6d})  "
          f"Pearson r={r:.5f} CI[{ci[0]:.5f},{ci[1]:.5f}]  "
          f"Spearman={rs:.5f} CI[{cis[0]:.5f},{cis[1]:.5f}]")
    return dict(split=name, n_games=[len(g1), len(g2)], n_bans=[n1, n2],
                pearson_r=r, pearson_ci=list(ci),
                spearman_r=rs, spearman_ci=list(cis))


def hash_half(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16) % 2


def run():
    q = C.load_peak_dedup()
    print(f"[peak] dedup rows={len(q)} games={q.groupby(['gameSvr','gameSeq']).ngroups} "
          f"reporters={q.source_user_id.nunique()}")
    gt = game_table(q)
    universe = sorted(set(h for bans in gt.bans for h in bans))
    print(f"universe heroes={len(universe)}  games table={len(gt)}")

    # concentration
    gp = gt.groupby("reporter").size().sort_values(ascending=False)
    top1 = int(np.ceil(len(gt)*0.01)); top5 = int(np.ceil(len(gt)*0.05))
    conc = dict(n_reporters=len(gp), games=len(gt), gini=gini(gp.values),
                top1pct_share=float(gp.head(top1).sum()/len(gt)),
                top5pct_share=float(gp.head(top5).sum()/len(gt)),
                median_games_per_reporter=float(gp.median()),
                max_games_per_reporter=int(gp.max()),
                share_single_game=float((gp==1).mean()),
                share_ge5_games=float((gp>=5).mean()))
    print(f"[concentration] Gini={conc['gini']:.3f} top1%={conc['top1pct_share']:.3f} "
          f"top5%={conc['top5pct_share']:.3f} median games/reporter={conc['median_games_per_reporter']:.0f} "
          f"max={conc['max_games_per_reporter']} single-game share={conc['share_single_game']:.3f}")

    rng = np.random.default_rng(SEED)
    out = []

    # A. random half
    idx = rng.permutation(len(gt))
    out.append(report("RANDOM half", gt.iloc[idx[:len(idx)//2]], gt.iloc[idx[len(idx)//2:]], universe, SEED+1))

    # B. player-hash half (disjoint reporters)
    ph = gt.reporter.map(hash_half)
    out.append(report("PLAYER hash half", gt[ph==0], gt[ph==1], universe, SEED+2))

    # C. time half
    ordt = gt.sort_values("ts")
    cut = len(ordt)//2
    out.append(report("TIME first/second", ordt.iloc[:cut], ordt.iloc[cut:], universe, SEED+3))

    # D. one game per reporter (random), then player-hash split
    gt2 = gt.copy()
    gt2["_rnd"] = rng.random(len(gt2))
    one = gt2.sort_values("_rnd").drop_duplicates("reporter").drop(columns="_rnd").reset_index(drop=True)
    ph1 = one.reporter.map(hash_half)
    out.append(report("ONEPERG + PLAYER", one[ph1==0], one[ph1==1], universe, SEED+4))

    # E. multi-game reporters vs single-game reporters
    rep_count = gt.reporter.value_counts()
    multi = gt[gt.reporter.map(rep_count) >= 2]
    single = gt[gt.reporter.map(rep_count) == 1]
    out.append(report("MULTI vs SINGLE reporter", multi, single, universe, SEED+5))

    # F. equal-weight-per-player ban vector (each reporter weighted 1/k_games) split by hash
    #    implemented by sampling 1 game per reporter already done in D; also do a
    #    reporter-bootstrap CI on the FULL ban vector's top-10 membership stability.
    top10_sets = []
    for b in range(500):
        reps = rng.choice(gp.index, size=len(gp), replace=True)
        cnt = np.zeros(len(universe)); total = 0
        # build pooled games of sampled reporters (with replacement)
        samp = gt[gt.reporter.isin(set(reps))]
        v, tot = ban_vector(samp, universe)
        top10_sets.append(frozenset(np.argsort(-v)[:10]))
    from collections import Counter
    c = Counter(top10_sets)
    modal, modal_cnt = c.most_common(1)[0]
    top10_stability = dict(bootstrap_reps=500, modal_top10_size=len(modal),
                           modal_freq=modal_cnt/500,
                           modal_heroes=[universe[i] for i in sorted(modal)])
    print(f"[top10 bootstrap] modal set freq={modal_cnt/500:.3f} heroes={top10_stability['modal_heroes']}")

    path = os.path.join(OUT, "findings", "D10_task2_consensus_source.json")
    C.write_json(dict(concentration=conc, splits=out, top10_stability=top10_stability), path)
    return out


if __name__ == "__main__":
    run()
