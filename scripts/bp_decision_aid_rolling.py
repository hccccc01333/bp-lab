"""BP decision aid v2 — stable 30-day rolling 赛事 win rates.

Single-day 赛事 win_rate is too noisy (win_rate=1.0 from 1 game). Use a
pick-rate-weighted trailing 30-day window (strictly before game date):
    num[D,h] = sum_{d<D, last30} wr[d,h]*pr[d,h]
    den[D,h] = sum_{d<D, last30} pr[d,h]
    wr_roll  = (num + k*0.5)/(den + k)      [empirical-Bayes shrink to 0.5]

Then calibrate P(win)=sigmoid(a+b*V), V = sum(my gains)-sum(opp gains), and
rank candidates by P(win after pick)-P(win before pick) in pp.

Everything uses only data strictly before the game date -> no leakage.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


class RollingAid:
    def __init__(self, daily_path, window=30, k=1.0):
        d = pd.read_parquet(daily_path)
        d = d[d.bracket == "赛事"].copy()
        self.hero_ids = sorted(d.hero_id.astype(int).unique())
        self.hero_idx = {h: i for i, h in enumerate(self.hero_ids)}
        self.window, self.k = window, k
        # cumulative sums over dates for O(1) rolling window
        self.dates = sorted(pd.to_datetime(d.date).dt.strftime("%Y-%m-%d").unique())
        self.didx = {dt: i for i, dt in enumerate(self.dates)}
        nD, nH = len(self.dates), len(self.hero_ids)
        self.num = np.zeros((nD, nH)); self.den = np.zeros((nD, nH))
        for r in d.itertuples(index=False):
            di = self.didx[str(r.date)[:10]]; hi = self.hero_idx[int(r.hero_id)]
            pr = r.pick_rate if np.isfinite(r.pick_rate) else 0.0
            wr = r.win_rate if np.isfinite(r.win_rate) else 0.5
            self.num[di, hi] += wr * pr
            self.den[di, hi] += pr
        self.cnum = np.vstack([np.zeros((1,nH)), np.cumsum(self.num, axis=0)])
        self.cden = np.vstack([np.zeros((1,nH)), np.cumsum(self.den, axis=0)])

    def set_date(self, date_str):
        s = str(date_str)[:10]
        # strictly before: use dates < s
        i = np.searchsorted(np.array(self.dates), s, side="left")
        lo = max(0, i - self.window)
        self.wi = i  # sum over [lo, i)
        self.lo = lo

    def gain(self, hero):
        hi = self.hero_idx.get(int(hero))
        if hi is None: return None
        num = self.cnum[self.wi, hi] - self.cnum[self.lo, hi]
        den = self.cden[self.wi, hi] - self.cden[self.lo, hi]
        if den < self.k * 0.5: return None   # too few samples
        return float((num + self.k*0.5)/(den + self.k) - 0.5)

    def win_rate(self, my, opp, a, b):
        def v(p): return sum(g for h in p if (g:=self.gain(h)) is not None)
        return float(1/(1+np.exp(-(a + b*(v(my)-v(opp))))))

    def rank(self, my, opp, pool, excluded, a, b):
        base = self.win_rate(my, opp, a, b)
        ex = set(int(x) for x in excluded)
        out=[]
        for c in pool:
            c=int(c)
            if c in ex: continue
            if self.gain(c) is None: continue
            after=self.win_rate(my+[c],opp,a,b)
            out.append((c,(after-base)*100,self.gain(c)))
        out.sort(key=lambda x:-x[1])
        return base,out


def main():
    ap = None
    aid = RollingAid(ROOT/"data/processed/91m/hero_daily.parquet", window=30, k=1.0)
    g = pd.read_parquet(ROOT/"data/processed/games.parquet")
    g = g[(g["ban_count"]==5)&(g["date"]>="2024-10-01")].copy()
    h = pd.read_parquet(ROOT/"data/processed/heroes.parquet")
    names = dict(zip(h.hero_id.astype(int), h.hero_name.astype(str)))
    allh = sorted(names)

    # build features for all games
    feats=[];ys=[]
    for r in g.itertuples(index=False):
        aid.set_date(str(r.date)[:10])
        v=sum(gg for x in r.picks_blue if (gg:=aid.gain(int(x))) is not None)-sum(gg for x in r.picks_red if (gg:=aid.gain(int(x))) is not None)
        feats.append(v);ys.append(float(r.blue_win))
    feats=np.array(feats);ys=np.array(ys)
    dates=np.asarray([str(x)[:10] for x in g.date.values])
    tr=dates<"2026-10-01";te=(dates>="2026-10-01")&(dates<"2026-11-01")
    lr=LogisticRegression(max_iter=1000).fit(feats[tr].reshape(-1,1),ys[tr])
    a,b=float(lr.intercept_[0]),float(lr.coef_[0][0])
    pte=lr.predict_proba(feats[te].reshape(-1,1))[:,1]
    auc=roc_auc_score(ys[te],pte)
    print(f"[model] a={a:.3f} b={b:.3f} train={tr.sum()} test={te.sum()} AUC={auc:.4f}",flush=True)

    Path(ROOT/"data/models/lineup_win_model_rolling.json").write_text(json.dumps(
        {"intercept":a,"coef":b,"window":30,"k":1.0,"bracket":"赛事","test_auc":auc},ensure_ascii=False,indent=2),encoding="utf-8")

    # demo on a few games
    demo=[]
    for r in g[(g["date"]>="2026-10-15")&(g["date"]<"2026-10-16")].head(2).itertuples(index=False):
        aid.set_date(str(r.date)[:10])
        bp=[int(x) for x in r.picks_blue];br=[int(x) for x in r.picks_red]
        bans=[int(x) for x in r.bans_blue]+[int(x) for x in r.bans_red]
        entry={"date":str(r.date)[:10],"blue":names.get(bp[0]),"red":names.get(br[0]),"blue_win":float(r.blue_win),"stages":[]}
        for kk in range(1,6):
            base,rank=aid.rank(bp[:kk-1],br[:kk-1],allh,bans+bp[:kk-1]+br[:kk-1],a,b)
            act=bp[kk-1]
            ar=next((i+1 for i,(c,_,_) in enumerate(rank) if c==act),-1)
            ag=next((gg for c,gg,_ in rank if c==act),None)
            top=" ".join(f"{names.get(c,str(c))}+{gg:.1f}" for c,gg,_ in rank[:5])
            print(f"  {names.get(act)} pick{kk}: base {base:.3f} | {top} | 教练 rank {ar} ({ag:+.1f}pp)" if ag is not None else f"  pick{kk}: coach pick unavailable",flush=True)
            entry["stages"].append({"pick_no":kk,"base":round(base,4),
                "top5":[{"hero":names.get(c,str(c)),"gain_pp":round(gg,2)} for c,gg,_ in rank[:5]],
                "actual":names.get(act),"rank":ar,"actual_gain":round(ag,2) if ag is not None else None})
        demo.append(entry)
    Path(ROOT/"reports/bp_decision_aid_rolling.json").write_text(json.dumps({"model":{"a":a,"b":b,"auc":auc},"demo":demo},ensure_ascii=False,indent=2),encoding="utf-8")
    print("[out] reports/bp_decision_aid_rolling.json",flush=True)


if __name__=="__main__":main()
