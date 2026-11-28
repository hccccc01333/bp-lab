"""Lineup value from 91m peak-ladder matchup residuals, validated on KPL outcomes.

User's idea: the 91m explorer supports "select both teams' 10 heroes" and gives
a peak-ladder win rate. Exact 5v5 queries return 0 samples (verified: 0/15 random
lineups, 3v3+ all zero), so we compose the 10-hero lineup value from the 5
same-role 1v1 matchups, each with hundreds-thousands of samples:

    lineup_value(blue, red) = sum over roles r of residual[blue_r, red_r]

Use prior_residual_shrunk (124 heroes, dense) — hero strength removed and
small samples shrunk to 0. Validate against KPL game outcomes (ground truth):
AUC of predicting blue_win, strength-only baseline, quintile win rates, with
series-level bootstrap CI.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def auc_ci(y, s, clusters, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    us = sorted(set(clusters))
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(us), len(us))
        m = np.concatenate([[i for i, c in enumerate(clusters) if c == us[k]] for k in idx])
        if len(set(y[m])) < 2: continue
        boots.append(roc_auc_score(y[m], s[m]))
    return [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("reports/lineup_value_91m.json"))
    args = ap.parse_args()

    h = pd.read_parquet(ROOT / "data/processed/heroes.parquet")
    g = pd.read_parquet(ROOT / "data/processed/games.parquet")
    g = g[(g["ban_count"] == 5) & (g["date"] >= "2024-10-01")].copy()
    p = np.load(ROOT / "data/processed/91m/matchup_prior.npz", allow_pickle=True)
    ids = [int(x) for x in p["hero_ids"]]
    pos = {hid: i for i, hid in enumerate(ids)}
    rn = [str(x) for x in p["role_names"]]
    role_idx = {r: i for i, r in enumerate(rn)}
    resid = p["prior_residual_shrunk"]  # (5,124,124), dense
    prior = p["prior_shrunk"]           # (5,124,124) wins-0.5 incl strength
    nmat = p["n"]
    role_by_id = dict(zip(h.hero_id.astype(int), h.role.astype(str)))

    report = {"role_names": rn, "n_91m_heroes": len(ids)}
    for period, lo, hi in [("2026", "2026-01-01", "2026-11-01"),
                            ("test_oct", "2026-10-01", "2026-11-01"),
                            ("all", "2024-10-01", "2026-11-01")]:
        sub = g[(g["date"] >= lo) & (g["date"] < hi)]
        vals, priors, ys, clus, ns = [], [], [], [], []
        for r in sub.itertuples(index=False):
            bp, br = [int(x) for x in r.picks_blue], [int(x) for x in r.picks_red]
            if any(x not in pos for x in bp + br): continue
            roles_b = [role_by_id.get(x, "unknown") for x in bp]
            roles_r = [role_by_id.get(x, "unknown") for x in br]
            if any(x not in role_idx for x in roles_b + roles_r): continue
            v = pri = 0.0; nn = 0
            for rb, xb in zip(roles_b, bp):
                for rr, xr in zip(roles_r, br):
                    if rr != rb: continue
                    i, j = pos[xb], pos[xr]; ri = role_idx[rb]
                    v += float(resid[ri, i, j])
                    pri += float(prior[ri, i, j])
                    nn += int(nmat[ri, i, j])
            vals.append(v); priors.append(pri); ys.append(float(r.blue_win)); clus.append(str(r.match_id)); ns.append(nn)

        if len(set(ys)) < 2:
            report[period] = {"n": len(ys), "error": "insufficient"}; continue
        y = np.array(ys); s = np.array(vals); pri = np.array(priors)
        auc_v = roc_auc_score(y, s)
        auc_pri = roc_auc_score(y, pri)
        ci = auc_ci(y, s, clus)
        ci_pri = auc_ci(y, pri, clus)
        q = np.quantile(s, [0, .2, .4, .6, .8, 1.0])
        quint = []
        for k in range(5):
            m = (s >= q[k]) & (s < q[k+1] if k < 4 else s <= q[k+1])
            quint.append({"n": int(m.sum()), "win_rate": float(y[m].mean())})
        report[period] = {
            "n_games": len(y), "n_series": len(set(clus)),
            "auc_residual": float(auc_v), "auc_residual_ci": ci,
            "auc_with_strength": float(auc_pri), "auc_with_strength_ci": ci_pri,
            "win_rate_by_value_quintile": quint,
            "corr_resid_prior": float(np.corrcoef(s, pri)[0, 1]),
            "median_matchup_n": float(np.median(ns)),
            "frac_games_with_any_matchup": float((np.array(ns) > 0).mean()),
        }
        print(f"[{period}] n={len(y)} AUC(residual)={auc_v:.4f} CI[{ci[0]:.4f},{ci[1]:.4f}] "
              f"AUC(+strength)={auc_pri:.4f} medN={np.median(ns):.0f} "
              f"coverage={report[period]['frac_games_with_any_matchup']:.3f}", flush=True)
        print(f"   win rate by value quintile: " + ", ".join(f"{q_['win_rate']:.3f}(n={q_['n']})" for q_ in quint), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
