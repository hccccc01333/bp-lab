"""验证赛事切割结论：多时间切点滚动 + bootstrap + 接回教练蒸馏。

V1: 多个 test 起点（2025-09 / 2026-01 / 2026-04 / 2026-06 / 2026-08），
    每个点比较 all vs recent_5000/patchmatch，看近期窗口优势是否稳定。
V2: 聚类 bootstrap CI for Δ(all -> recent)。
V3: 教练蒸馏 + 赛事切割：用近期窗口训练教练专家，看是否能翻盘。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from style_moe import STYLES, S2I

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/style_moe_decisions.parquet"
OUT = ROOT / "reports/league_cutoff_validate.json"
STYLE_COLS = [f"own_{s}" for s in STYLES] + [f"opp_{s}" for s in STYLES]


def feat(df):
    return df[["pick_pos", "game_index", "score_diff", "opp_bans", "own_bans"] + STYLE_COLS].to_numpy(float)


def fit_proba(Xtr, ytr, Xte, nc):
    if len(np.unique(ytr)) < 2:
        return None
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(max_iter=1000).fit(sc.transform(Xtr), ytr.astype(int))
    p = m.predict_proba(sc.transform(Xte))
    if p.shape[1] < nc:
        full = np.zeros((p.shape[0], nc)); full[:, m.classes_.astype(int)] = p; p = full
    return p


def hit(p, y, k):
    o = np.argsort(-p, axis=1)
    return (o[:, :k] == y[:, None]).any(1).astype(int)


def boot_ci(ha, hb, mids, n=400):
    um = np.unique(mids); idx = {m: np.where(mids == m)[0] for m in um}
    rng = np.random.default_rng(23); d = []
    for _ in range(n):
        ii = np.concatenate([idx[m] for m in rng.choice(um, len(um), replace=True)])
        d.append(ha[ii].mean() - hb[ii].mean())
    return [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]


def main():
    df = pd.read_parquet(DATA); df["dt"] = pd.to_datetime(df.date)
    X = feat(df)
    y_st = df.target_style.map(S2I).to_numpy()
    heroes = sorted(int(h) for h in df.target_hero.unique())
    hidx = {h: i for i, h in enumerate(heroes)}
    y_he = df.target_hero.map(hidx).to_numpy()
    res = {"rolling": {}, "coach_recent": {}}

    # ---------- V1+V2: rolling origins ----------
    for origin in ("2025-09-01", "2026-01-01", "2026-04-25", "2026-06-17", "2026-08-01"):
        t0 = pd.Timestamp(origin)
        tr_all = (df.dt < t0).to_numpy()
        te = (df.dt >= t0).to_numpy()
        test_patches = set(df.patch[te])
        if tr_all.sum() < 2000 or te.sum() < 500:
            continue
        windows = {
            "all": tr_all,
            "recent_5000": np.zeros(len(df), bool),
            "patchmatch": tr_all & df.patch.isin(test_patches).to_numpy(),
        }
        idx = np.where(tr_all)[0]
        windows["recent_5000"][idx[-5000:]] = True
        res["rolling"][origin] = {}
        for level, y, nc in (("style", y_st, len(STYLES)), ("hero", y_he, len(heroes))):
            valid = ~np.isnan(y.astype(float))
            t = te & valid
            res["rolling"][origin][level] = {}
            base = None
            for name, w in windows.items():
                tw = w & valid
                if tw.sum() < 100: continue
                p = fit_proba(X[tw], y[tw], X[t], nc)
                h1 = hit(p, y[t].astype(int), 1); h3 = hit(p, y[t].astype(int), 3)
                entry = {"top1": float(h1.mean()), "top3": float(h3.mean()), "n": int(tw.sum())}
                if name == "all":
                    base = (h1, h3)
                elif base is not None:
                    entry["ci_top1"] = boot_ci(h1, base[0], df.iloc[t].mid.to_numpy())
                    entry["ci_top3"] = boot_ci(h3, base[1], df.iloc[t].mid.to_numpy())
                res["rolling"][origin][level][name] = entry
            e = res["rolling"][origin][level]
            print(f"[rolling {origin} {level}] n_test={t.sum()} all1={e['all']['top1']:.4f} "
                  f"rec1={e.get('recent_5000',{}).get('top1',float('nan')):.4f} "
                  f"pm1={e.get('patchmatch',{}).get('top1',float('nan')):.4f} "
                  f"Δrec CI={e.get('recent_5000',{}).get('ci_top1')}")

    # ---------- V3: coach distill with recent-window experts ----------
    t0 = pd.Timestamp("2026-08-01")
    tr_all = (df.dt < t0).to_numpy(); te = ~tr_all
    idx = np.where(tr_all)[0]
    tr_recent = np.zeros(len(df), bool); tr_recent[idx[-5000:]] = True
    ct = df.coach.to_numpy()
    for level, y, nc in (("style", y_st, len(STYLES)), ("hero", y_he, len(heroes))):
        valid = ~np.isnan(y.astype(float))
        rows = []
        for c in {c for c in (set(ct[tr_recent]) & set(ct[te])) if isinstance(c, str)}:
            ex_all = np.where(tr_all & (ct == c) & valid)[0]
            ex_rec = np.where(tr_recent & (ct == c) & valid)[0]
            q = np.where(te & (ct == c) & valid)[0]
            if len(q) < 30 or len(ex_rec) < 40: continue
            pg = fit_proba(X[tr_all & valid], y[tr_all & valid], X[q], nc)
            pe_all = fit_proba(X[ex_all], y[ex_all], X[q], nc)
            pe_rec = fit_proba(X[ex_rec], y[ex_rec], X[q], nc)
            if pg is None or pe_all is None or pe_rec is None: continue
            yy = y[q].astype(int)
            g1 = hit(pg, yy, 1).mean()
            rows.append((c, len(ex_all), len(ex_rec), len(q), g1,
                         hit(pe_all, yy, 1).mean(), hit(pe_rec, yy, 1).mean()))
        R = pd.DataFrame(rows, columns=["coach","n_all","n_rec","n_test","global","expert_all","expert_rec"])
        if len(R):
            R["d_all"] = R.expert_all - R["global"]; R["d_rec"] = R.expert_rec - R["global"]
            res["coach_recent"][level] = R.to_dict("records")
            print(f"[coach_recent {level}] coaches={len(R)} mean Δ expert_all={R.d_all.mean():+.4f} "
                  f"expert_recent={R.d_rec.mean():+.4f}; "
                  f"recent>global={(R.d_rec>0).sum()}/{len(R)}")
            print(R.sort_values("d_rec", ascending=False).head(4).to_string(index=False))

    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
