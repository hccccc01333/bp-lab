# -*- coding: utf-8 -*-
r"""D11 batch-bias / train-test gap attribution. READ-ONLY on all source parquet.

Writes only dapan_bp/findings/D11_results.json (and prints a compact summary).
Python: python

Design:
  - game-level table from player_bp_peak, one row per battle_ts (first source account),
    date = UTC+8 (matches d1_common.py).
  - skill = masterScore * (+1 if acntCamp==1 else -1); y = 1 if winCamp==1.
    Both are the exact D7/D1 口径, so numbers are directly comparable.
  - AUC computed by weighted Mann-Whitney with bootstrap CI.
"""
from __future__ import annotations
import os, sys, json, math
from collections import defaultdict
import numpy as np
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

BASE = ROOT / "dapan_bp" / "data" / "processed"
OUT = ROOT / "dapan_bp" / "findings" / "D11_results.json"
CUT = "2026-11-01"
rng = np.random.default_rng(20261123)


# --------------------------------------------------------------------------- #
# generic helpers
# --------------------------------------------------------------------------- #
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z*z/n
    c = (p + z*z/(2*n))/den
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return (c-h, c+h)


def wauc(y, s, w=None):
    """weighted Mann-Whitney AUC; ties -> 0.5. Validated against brute force below."""
    y = np.asarray(y, dtype=int); s = np.asarray(s, dtype=float)
    if w is None:
        w = np.ones(len(y), dtype=float)
    w = np.asarray(w, dtype=float)
    pos = (y == 1); neg = (y == 0)
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    sp, wp = s[pos], w[pos]
    sn, wn = s[neg], w[neg]
    o = np.argsort(sn); sn = sn[o]; wn = wn[o]
    cw = np.cumsum(wn)
    li = np.searchsorted(sn, sp, side="left")
    ri = np.searchsorted(sn, sp, side="right")
    less = np.where(li > 0, cw[np.maximum(li-1, 0)], 0.0)
    le = cw[np.maximum(ri-1, 0)]
    return float(np.sum(wp*(less + 0.5*(le-less))) / (wp.sum()*wn.sum()))


def auc_ci(y, s, w=None, nboot=2000):
    y = np.asarray(y); s = np.asarray(s)
    if w is None: w = np.ones(len(y))
    w = np.asarray(w, dtype=float)
    n = len(y)
    idx = np.arange(n); out = []
    for _ in range(nboot):
        b = rng.integers(0, n, n)
        if len(np.unique(y[b])) < 2:
            continue
        out.append(wauc(y[b], s[b], w[b]))
    if not out:
        return (float("nan"), float("nan"))
    return tuple(np.percentile(out, [2.5, 97.5]))


def auc_row(df, w=None, nboot=2000, label=""):
    mask = df[["y", "skill"]].notna().all(axis=1).values
    d = df[mask]
    y = d.y.values; s = d.skill.values
    ww = np.asarray(w, dtype=float)[mask] if w is not None else None
    a = wauc(y, s, ww)
    lo, hi = auc_ci(y, s, ww, nboot)
    return dict(label=label, n=int(len(d)), n_pos=int(y.sum()),
                auc=round(a, 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4))


# sanity check wauc against brute force
def _check_wauc():
    y = np.array([1,0,1,0,0,1]); s = np.array([3.,1.,2.,2.,5.,4.]); w = np.array([1.,2.,1.,1.,3.,2.])
    brute = 0.0; tot = 0.0
    for i in range(len(y)):
        for j in range(len(y)):
            if y[i]==1 and y[j]==0:
                tot += w[i]*w[j]
                brute += w[i]*w[j]*(1.0 if s[i]>s[j] else (0.5 if s[i]==s[j] else 0.0))
    assert abs(wauc(y,s,w) - brute/tot) < 1e-10, (wauc(y,s,w), brute/tot)
_check_wauc()


# --------------------------------------------------------------------------- #
# load game-level table
# --------------------------------------------------------------------------- #
def load_games():
    d = pd.read_parquet(os.path.join(BASE, "player_bp_peak.parquet"))
    d["date"] = (pd.to_datetime(d.battle_ts, unit="s", utc=True)
                 + pd.Timedelta(hours=8)).dt.date.astype(str)
    d["gkey2"] = d.gameSvr.astype(str) + "_" + d.gameSeq.astype(str)
    d["gkey3"] = d.gameSeq.astype(str) + "-" + d.gameSvr.astype(str) + "-" + d.relaySvr.astype(str)
    wc = pd.to_numeric(d.winCamp, errors="coerce")
    d["_wc"] = wc
    recs = []
    for ts, grp in d.groupby("battle_ts", sort=False):
        wcm = grp["_wc"].dropna()
        wc_val = int(wcm.mode().iloc[0]) if len(wcm) else np.nan
        ac = grp.acntCamp.dropna()
        tw = grp.target_won.dropna()
        ms = grp.masterScore.dropna()
        recs.append(dict(
            battle_ts=float(ts), date=grp.date.iloc[0],
            gkey2=grp.gkey2.iloc[0], gkey3=grp.gkey3.iloc[0],
            n_rows=len(grp), n_user=grp.source_user_id.nunique(),
            n_hash=grp.player_hash.nunique(), n_go=grp.global_order.nunique(),
            source_user_id=grp.source_user_id.dropna().iloc[0] if grp.source_user_id.notna().any() else None,
            source_role_id=grp.source_role_id.dropna().iloc[0] if grp.source_role_id.notna().any() else None,
            player_hash=grp.player_hash.dropna().iloc[0] if grp.player_hash.notna().any() else None,
            masterScore=float(ms.mean()) if len(ms) else np.nan,
            acntCamp=int(float(ac.mode().iloc[0])) if len(ac) else np.nan,
            winCamp=wc_val, target_won=int(float(tw.mode().iloc[0])) if len(tw) else np.nan,
            pvpType=int(grp.pvpType.iloc[0]), battleType=int(grp.battleType.iloc[0]),
            gameSvr=str(grp.gameSvr.iloc[0]), gameSeq=str(grp.gameSeq.iloc[0]),
            relaySvr=str(grp.relaySvr.iloc[0]), battle_index=grp.battle_index.iloc[0],
            bp_complete=bool(grp.bp_complete.iloc[0]),
            n_ban=int((grp.kind=="ban").sum()), n_pick=int((grp.kind=="pick").sum()),
        ))
    gm = pd.DataFrame(recs)
    gm["y"] = (gm.winCamp == 1).astype(float)
    gm["skill"] = gm.masterScore * np.where(gm.acntCamp == 1, 1.0, -1.0)
    gm["seg"] = np.where(gm.date < CUT, "train", "test")
    gm["dup"] = gm.n_user > 1
    return gm, d


def desc(gm, name):
    s = gm
    tw = s.target_won.dropna()
    lo, hi = wilson(int(tw.sum()), len(tw))
    return dict(name=name, n=int(len(s)), n_user=int(s.source_user_id.nunique()),
                n_hash=int(s.player_hash.nunique()), n_gkey2=int(s.gkey2.nunique()),
                games_per_user=round(len(s)/max(s.source_user_id.nunique(),1), 2),
                date_min=s.date.min(), date_max=s.date.max(),
                target_won_n=int(len(tw)), target_won_rate=round(tw.mean(),4) if len(tw) else None,
                target_won_ci=[round(lo,4), round(hi,4)],
                camp1_win_rate=round(s.y.mean(),4),
                acntCamp1_share=round((s.acntCamp==1).mean(),4),
                score_n=int(s.masterScore.notna().sum()),
                score_mean=round(s.masterScore.mean(),2), score_sd=round(s.masterScore.std(),2),
                score_p05=round(s.masterScore.quantile(.05),1), score_p50=round(s.masterScore.quantile(.5),1),
                score_p95=round(s.masterScore.quantile(.95),1),
                score_min=round(s.masterScore.min(),1), score_max=round(s.masterScore.max(),1),
                pvpType=sorted(s.pvpType.unique().tolist()), battleType=sorted(s.battleType.unique().tolist()),
                n_server=int(s.gameSvr.nunique()),
                hand_complete_rate=round(((s.n_ban==10)&(s.n_pick==10)).mean(),4),
                dup_game_rate=round(s.dup.mean(),4), dup_games=int(s.dup.sum()),
                bp_complete_rate=round(s.bp_complete.mean(),4))


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    gm, raw = load_games()
    res = {}
    res["meta"] = dict(
        source="player_bp_peak.parquet (dapan_bp/data/processed)",
        raw_rows=int(len(raw)), raw_battle_ts=int(raw.battle_ts.nunique()),
        game_level_n=int(len(gm)), unique_gkey2=int(gm.gkey2.nunique()),
        unique_gkey3=int(gm.gkey3.nunique()),
        date_range=[gm.date.min(), gm.date.max()], cut=CUT,
        date_rule="battle_ts UTC+8 (d1_common.py口径)",
        skill="masterScore * (+1 if acntCamp==1 else -1)",
        y="1 if winCamp==1 (camp1/blue win)",
        nboot=2000, seed=20261123)

    # ---------- Task 1: batch characterization ----------
    res["task1_segments"] = {
        "train": desc(gm[gm.seg=="train"], "train < 2026-11-01"),
        "test": desc(gm[gm.seg=="test"], "test >= 2026-11-01"),
        "all": desc(gm, "all")}
    daily = []
    for dt, s in gm.groupby("date", sort=True):
        tw = s.target_won.dropna()
        daily.append(dict(date=dt, n=len(s), n_user=int(s.source_user_id.nunique()),
                          target_won_rate=round(tw.mean(),4) if len(tw) else None,
                          target_won_n=int(len(tw)),
                          score_mean=round(s.masterScore.mean(),1),
                          score_sd=round(s.masterScore.std(),1),
                          score_n=int(s.masterScore.notna().sum())))
    res["task1_daily"] = daily

    # ---------- Task 2: target_won bias source ----------
    u = gm.dropna(subset=["target_won"]).groupby("source_user_id").agg(
        n=("target_won","size"), wins=("target_won","sum"),
        segtrain=("seg", lambda z:(z=="train").mean()),
        sc_mean=("masterScore","mean"), sc_sd=("masterScore","std"))
    u["rate"] = u.wins/u.n
    all_tw_rate = gm.target_won.mean()
    all_tw_n = gm.target_won.notna().sum()
    # top-K accounts by number of games
    us = u.sort_values("n", ascending=False)
    top10 = us.head(10)
    top50 = us.head(50)
    top100 = us.head(100)
    def contrib(part):
        return dict(n_accounts=int(len(part)), games=int(part.n.sum()),
                    game_share=round(part.n.sum()/all_tw_n,4),
                    wins=int(part.wins.sum()),
                    win_share_of_all_wins=round(part.wins.sum()/gm.target_won.sum(),4),
                    rate=round(part.wins.sum()/part.n.sum(),4))
    res["task2_targetwon"] = dict(
        overall=dict(n=int(all_tw_n), rate=round(all_tw_rate,4),
                     ci=[round(x,4) for x in wilson(int(gm.target_won.sum()), int(all_tw_n))]),
        by_seg={seg: dict(n=int(s.target_won.notna().sum()), rate=round(s.target_won.mean(),4),
                          ci=[round(x,4) for x in wilson(int(s.target_won.sum()), int(s.target_won.notna().sum()))])
                for seg, s in gm.groupby("seg")},
        n_user=int(len(u)),
        user_rate_distribution=dict(
            all_wins=int((u.rate==1).sum()), all_losses=int((u.rate==0).sum()),
            ge_0p8=int((u.rate>=0.8).sum()), le_0p2=int((u.rate<=0.2).sum()),
            n_ge5games=int((u.n>=5).sum()),
            median_rate_ge5=round(float(u.loc[u.n>=5,"rate"].median()),4) if (u.n>=5).any() else None),
        top10=contrib(top10), top50=contrib(top50), top100=contrib(top100),
        top_accounts=[dict(user=str(ix), n=int(r.n), wins=int(r.wins), rate=round(r.rate,4),
                           train_share=round(r.segtrain,3), score_mean=round(r.sc_mean,1) if pd.notna(r.sc_mean) else None)
                      for ix,r in us.head(15).iterrows()],
        by_role_top=[dict(role=str(ix), n=int(r.n), rate=round(r.wins/r.n,4))
                     for ix,r in gm.dropna(subset=["target_won"]).groupby("source_role_id")
                     .agg(n=("target_won","size"), wins=("target_won","sum"))
                     .sort_values("n",ascending=False).head(10).iterrows()],
        by_server=[dict(server=str(ix), n=int(r.n), rate=round(r.wins/r.n,4))
                   for ix,r in gm.dropna(subset=["target_won"]).groupby("gameSvr")
                   .agg(n=("target_won","size"), wins=("target_won","sum"))
                   .sort_values("n",ascending=False).head(15).iterrows()],
    )

    # ---------- Task 3: AUC and gap attribution ----------
    tr = gm[(gm.seg=="train")].dropna(subset=["skill","y"])
    te = gm[(gm.seg=="test")].dropna(subset=["skill","y"])
    auc = {}
    auc["train_all"] = auc_row(tr, label="train all")
    auc["test_all"] = auc_row(te, label="test all")
    # (a) target_won-conditioned
    for seg_name, dd in [("train",tr),("test",te)]:
        for tv in [1,0]:
            sub = dd[dd.target_won==tv]
            if len(sub) > 30:
                auc[f"{seg_name}_tw{tv}"] = auc_row(sub, label=f"{seg_name} target_won={tv}")
    # (b) restrict test to train score range and to train score IQR
    lo_s, hi_s = tr.masterScore.min(), tr.masterScore.max()
    q1, q3 = tr.masterScore.quantile(.25), tr.masterScore.quantile(.75)
    for nm, cond in [("test_score_in_train_range", (te.masterScore>=lo_s)&(te.masterScore<=hi_s)),
                     ("test_score_in_train_IQR", (te.masterScore>=q1)&(te.masterScore<=q3))]:
        auc[nm] = auc_row(te[cond], label=nm)
    # (c) restrict train to test score range (rarely binding)
    lo_t, hi_t = te.masterScore.min(), te.masterScore.max()
    auc["train_score_in_test_range"] = auc_row(tr[(tr.masterScore>=lo_t)&(tr.masterScore<=hi_t)],
                                               label="train score in test range")
    # (d) importance weighting: train -> test score distribution (deciles of test score)
    bins = np.unique(np.quantile(te.masterScore, np.linspace(0,1,11)))
    bins[0], bins[-1] = -np.inf, np.inf
    p_tr = np.histogram(tr.masterScore, bins=bins)[0]/len(tr)
    p_te = np.histogram(te.masterScore, bins=bins)[0]/len(te)
    rate = np.where(p_tr>0, p_te/np.maximum(p_tr,1e-12), 0.0)
    b_tr = np.digitize(tr.masterScore, bins[1:-1], right=False)
    w_score = rate[np.clip(b_tr,0,len(rate)-1)]
    auc["train_w_to_test_score"] = auc_row(tr, w=w_score, label="train reweighted to test score deciles")
    # (e) joint (score decile x acntCamp) weighting
    def cell(s, x, c):
        return pd.Series(pd.cut(s, bins=bins, labels=False, include_lowest=True).astype(str)+"_"+c.astype(str), index=x.index)
    cell_tr = pd.cut(tr.masterScore, bins=bins, labels=False, include_lowest=True).astype(str)+"_"+tr.acntCamp.astype(str)
    cell_te = pd.cut(te.masterScore, bins=bins, labels=False, include_lowest=True).astype(str)+"_"+te.acntCamp.astype(str)
    ctr = cell_tr.value_counts(normalize=True); cte = cell_te.value_counts(normalize=True)
    allc = ctr.index.union(cte.index)
    jrate = {k: (cte.get(k,0)/max(ctr.get(k,0),1e-12)) for k in allc}
    w_joint = np.array([jrate.get(k,0) for k in cell_tr])
    auc["train_w_to_test_score_camp"] = auc_row(tr, w=w_joint, label="train reweighted to test score x camp")
    # (f) effective sample size of weights
    res["task3_weights"] = dict(
        score_bins=[round(float(x),1) for x in bins[1:-1]],
        p_train=[round(float(x),4) for x in p_tr],
        p_test=[round(float(x),4) for x in p_te],
        weight_rate=[round(float(x),3) for x in rate],
        ess_score=round(float(w_score.sum()**2/(w_score**2).sum()),1),
        ess_joint=round(float(w_joint.sum()**2/(w_joint**2).sum()),1))
    # point-biserial corr skill~y by seg
    corr = {}
    for nm, dd in [("train",tr),("test",te)]:
        corr[nm] = dict(n=len(dd), r=round(float(np.corrcoef(dd.skill, dd.y)[0,1]),4))
    res["task3_skill_y_corr"] = corr
    res["task3_auc"] = auc

    # ---------- Task 4: duplicate capture ----------
    dup = gm[gm.dup]; nodup = gm[~gm.dup]
    res["task4_dups"] = dict(
        n_dup_games=int(gm.dup.sum()), dup_rate=round(gm.dup.mean(),4),
        n_user_2=int((gm.n_user==2).sum()), n_user_3=int((gm.n_user==3).sum()),
        by_seg={seg: dict(n=int(s.dup.sum()), rate=round(s.dup.mean(),4), games=len(s))
                for seg,s in gm.groupby("seg")},
        dup_target_won=round(dup.target_won.mean(),4) if len(dup) else None,
        nodup_target_won=round(nodup.target_won.mean(),4) if len(nodup) else None,
        dup_date_min=dup.date.min() if len(dup) else None,
        dup_date_max=dup.date.max() if len(dup) else None,
    )
    # instance-level raw: one row per (battle_ts, source_user_id) block
    inst = []
    for (ts, su), grp in raw.groupby(["battle_ts","source_user_id"], sort=False):
        inst.append(dict(battle_ts=ts, source_user_id=su, date=grp.date.iloc[0],
                         masterScore=grp.masterScore.dropna().mean() if grp.masterScore.notna().any() else np.nan,
                         acntCamp=int(float(grp.acntCamp.mode().iloc[0])) if grp.acntCamp.notna().any() else np.nan,
                         winCamp=int(float(pd.to_numeric(grp.winCamp,errors="coerce").mode().iloc[0]))
                         if pd.to_numeric(grp.winCamp,errors="coerce").notna().any() else np.nan,
                         target_won=grp.target_won.dropna().mode().iloc[0] if grp.target_won.notna().any() else np.nan))
    ins = pd.DataFrame(inst)
    ins["y"] = (ins.winCamp==1).astype(float)
    ins["skill"] = ins.masterScore*np.where(ins.acntCamp==1,1.0,-1.0)
    ins["seg"] = np.where(ins.date<CUT,"train","test")
    res["task4_dups"]["n_instances_raw"] = int(len(ins))
    for nm, dd in [("inst_all",ins),("inst_train",ins[ins.seg=="train"]),("inst_test",ins[ins.seg=="test"]),
                   ("deduped_all",gm)]:
        auc[nm] = auc_row(dd.dropna(subset=["skill","y"]), label=nm)
    res["task3_auc"] = auc

    # ---------- Task 5: stability of non-skill V-type AUCs across segs (for impact) ----------
    # score-only (no camp sign) AUC by seg -- shows pure post-game leakage strength
    extra = {}
    for nm, dd in [("train",tr),("test",te)]:
        extra[nm] = dict(score_only_auc=auc_row(dd.rename(columns={"skill":"skill2"}).assign(skill=dd.masterScore), label=nm)["auc"],
                         score_sd=round(dd.masterScore.std(),2),
                         n=int(len(dd)))
    res["task5_score_only"] = extra

    with open(OUT,"w",encoding="utf-8") as f:
        json.dump(res,f,ensure_ascii=False,indent=2,default=str)
    # verify non-empty
    assert os.path.getsize(OUT)>1000, os.path.getsize(OUT)

    # ---------- print compact summary ----------
    print("GAME LEVEL:", len(gm), "train/test", (gm.seg=="train").sum(), (gm.seg=="test").sum())
    for seg in ["train","test"]:
        x = res["task1_segments"][seg]
        print(f"{seg}: n={x['n']} user={x['n_user']} g/u={x['games_per_user']} tw={x['target_won_rate']} "
              f"score mean/sd={x['score_mean']}/{x['score_sd']} range={x['score_min']}..{x['score_max']} y={x['camp1_win_rate']}")
    print("daily target_won:", [(x["date"],x["n"],x["target_won_rate"]) for x in daily])
    print("\nAUCs:")
    for k,v in auc.items():
        print(f"  {k:32s} n={v['n']:5d} auc={v['auc']:.4f} [{v['ci_lo']:.4f},{v['ci_hi']:.4f}]")
    print("\nTW by user:", res["task2_targetwon"]["user_rate_distribution"])
    print("top10 users:", res["task2_targetwon"]["top10"])
    print("dups:", res["task4_dups"])
    print("corr:", corr)
    print("score-only:", extra)
    print("written", OUT, os.path.getsize(OUT), "bytes")

if __name__ == "__main__":
    main()
