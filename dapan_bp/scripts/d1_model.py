"""
D1 main model: V definitions, time-split AUC/Brier + bootstrap CI,
stage-wise information gain, marginal gain / sigmoid saturation.

Writes: findings/D1_model.json, reports/D1_model.txt, reports/D1_value_model.md
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

import d1_common as C

ROOT = C.ROOT
OUT_JSON = os.path.join(ROOT, "dapan_bp", "findings", "D1_model.json")
OUT_TXT = os.path.join(ROOT, "dapan_bp", "reports", "D1_model.txt")
SPLIT = "2026-11-01"

lines = []
def p(*a):
    s = " ".join(str(x) for x in a); lines.append(s); print(s)


def fit_eval(ytr, vtr, yte, vte, C_reg=100.0):
    """Unregularized-ish logistic P(win)=sigmoid(a+b*V)."""
    Xtr = np.asarray(vtr).reshape(-1, 1)
    Xte = np.asarray(vte).reshape(-1, 1)
    m = LogisticRegression(C=C_reg, solver="lbfgs", max_iter=5000)
    m.fit(Xtr, ytr)
    prob = m.predict_proba(Xte)[:, 1]
    return {
        "a": float(m.intercept_[0]), "b": float(m.coef_[0, 0]),
        "auc": float(roc_auc_score(yte, prob)),
        "brier": float(brier_score_loss(yte, prob)),
        "logloss": float(log_loss(yte, prob)),
        "prob": prob,
        "model": m,
    }


def bootstrap_ci(yte, prob, n_boot=2000, seed=42):
    """Percentile CI for AUC and Brier on the fixed fitted model."""
    rng = np.random.default_rng(seed)
    y = np.asarray(yte); pr = np.asarray(prob)
    aucs, briers = [], []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], pr[idx]))
        briers.append(brier_score_loss(y[idx], pr[idx]))
    return {
        "auc_lo": float(np.percentile(aucs, 2.5)), "auc_hi": float(np.percentile(aucs, 97.5)),
        "brier_lo": float(np.percentile(briers, 2.5)), "brier_hi": float(np.percentile(briers, 97.5)),
        "n_boot": n_boot,
    }


def main():
    games = C.load_peak_games(verbose=True)
    tr = games[games.date < SPLIT].reset_index(drop=True)
    te = games[games.date >= SPLIT].reset_index(drop=True)
    p(f"split@{SPLIT}: train={len(tr)} (y={tr.y.mean():.4f}), test={len(te)} (y={te.y.mean():.4f})")

    # ---------------- priors ----------------
    new_pr = C.load_priors("new")
    old_pr = C.load_priors("old")
    emp_pr = C.load_empirical_prior(tr)
    kpl_raw = pd.read_parquet(os.path.join(C.DATA, "games.parquet"))
    kpl_pr = C.load_kpl_prior(kpl_raw, date_cut=SPLIT)

    candidates = {}
    for tier in ["peak", "all", "top", "match"]:
        for metric in ["win", "pick", "ban", "trank"]:
            candidates[f"prior_{tier}_{metric}"] = (new_pr[f"{tier}_{metric}"], f"大盘 {tier} {metric}")
    for m in ["win", "pick", "ban", "trank"]:
        candidates[f"old_peak_{m}"] = (old_pr[f"peak_{m}"], f"旧快照 {m}")
    candidates["emp_win_train"] = (emp_pr, "局内 as-of 经验胜率（仅 train 局）")
    candidates["kpl_hist_win"] = (kpl_pr, "KPL 历史胜率（cut<2026-11-01）")
    candidates["kpl_hist_pick"] = ({int(h): (v - 0.05) for h, v in
                                   C.load_kpl_prior(kpl_raw, date_cut=SPLIT, min_picks=20).items()},
                                   "KPL 历史 pick（占位）")

    results = {}
    p("\n" + "=" * 100)
    p("TASK 2: single-feature V model, time split, AUC / Brier")
    p("=" * 100)
    p(f"{'model':<20} {'a':>8} {'b':>9} {'AUC':>8} {'Brier':>8} {'Vstd_tr':>9} {'n_tr':>6} {'n_te':>6}")
    for name, (prior, desc) in candidates.items():
        vtr = C.lineup_V(tr, prior)
        vte = C.lineup_V(te, prior)
        if np.std(vtr) < 1e-12:
            p(f"{name:<20}  degenerate V (std=0)")
            continue
        r = fit_eval(tr.y.values, vtr, te.y.values, vte)
        results[name] = {"desc": desc, **{k: r[k] for k in ["a", "b", "auc", "brier", "logloss"]},
                         "v_std_train": float(np.std(vtr)), "n_train": len(tr), "n_test": len(te)}
        p(f"{name:<20} {r['a']:>8.3f} {r['b']:>9.3f} {r['auc']:>8.4f} {r['brier']:>8.4f} "
          f"{np.std(vtr):>9.5f} {len(tr):>6} {len(te):>6}")

    # bootstrap CI for key models
    p("\nBootstrap CIs (2000x, test set resample, fixed model):")
    ci = {}
    for name in ["prior_peak_win", "prior_peak_pick", "prior_peak_ban", "prior_peak_trank",
                 "emp_win_train", "kpl_hist_win"]:
        if name not in results:
            continue
        prior = candidates[name][0]
        r = fit_eval(tr.y.values, C.lineup_V(tr, prior), te.y.values, C.lineup_V(te, prior))
        c = bootstrap_ci(te.y.values, r["prob"])
        ci[name] = c
        p(f"  {name:<20} AUC {r['auc']:.4f} [{c['auc_lo']:.4f},{c['auc_hi']:.4f}]  "
          f"Brier {r['brier']:.4f} [{c['brier_lo']:.4f},{c['brier_hi']:.4f}]")

    # ---------------- Task 4: stage-wise ----------------
    p("\n" + "=" * 100)
    p("TASK 4: stage-wise information gain (partial V from first k hands / k picks)")
    p("=" * 100)
    prior = new_pr["peak_win"]
    stages = {}
    p(f"{'stage':<26} {'AUC':>8} {'dAUC':>8} {'b':>9} {'n_known':>8}")
    prev = None
    for h in [5, 6, 10, 12, 16, 20]:
        vtr = C.lineup_V(tr, prior, hand_limit=h)
        vte = C.lineup_V(te, prior, hand_limit=h)
        r = fit_eval(tr.y.values, vtr, te.y.values, vte)
        known = np.mean([sum(1 for o, t, k_, hh in s if o < h and k_ == "pick") / 10 for s in tr.seq])
        delta = (r["auc"] - prev) if prev is not None else np.nan
        p(f"first_{h:>2}_hands{'':<12} {r['auc']:>8.4f} {delta:>+8.4f} {r['b']:>9.3f} {known:>8.2f}")
        stages[f"hands_{h}"] = {"auc": r["auc"], "b": r["b"], "delta_auc": float(delta),
                                "frac_picks_known": float(known)}
        prev = r["auc"]
    # picks-only prefix (each side k picks, regardless of hand position)
    p("\nPicks-only prefix (k picks per side, in BP order):")
    for k in [1, 2, 3, 4, 5]:
        vtr = C.lineup_V(tr, prior, n_picks=k)
        vte = C.lineup_V(te, prior, n_picks=k)
        r = fit_eval(tr.y.values, vtr, te.y.values, vte)
        p(f"first_{k}_pick{'':<16} {r['auc']:>8.4f}")
        stages[f"picks_{k}"] = {"auc": r["auc"], "b": r["b"]}

    # ---------------- Task 5: marginal gain ----------------
    p("\n" + "=" * 100)
    p("TASK 5: marginal win-probability gain as lineup grows (sigmoid saturation)")
    p("=" * 100)
    full = fit_eval(tr.y.values, C.lineup_V(tr, prior), te.y.values, C.lineup_V(te, prior))
    a, b = full["a"], full["b"]
    p(f"full model: P(win)=sigmoid({a:.4f} + {b:.4f} * V)")
    p("Analytical: dP/dV = b*P*(1-P); max at P=0.5, declines symmetrically.")
    p(f"{'P0':>6} {'dP/dV at P0':>12} {'P after +0.05V':>14}")
    for p0 in [0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 0.9]:
        dp = b * p0 * (1 - p0)
        p1 = 1 / (1 + np.exp(-(np.log(p0/(1-p0)) + b * 0.05)))
        p(f"{p0:>6.2f} {dp:>12.4f} {p1:>14.4f}")
    # empirical: sort camp1's picks by strength, add one at a time to camp1 only
    # use a common opponent baseline (camp2 median lineup) so effect is isolated
    opp = np.median([sum(prior.get(h, 0.0) if pd.notna(prior.get(h, 0.0)) else 0.0 for h in r.picks_red)
                     for r in tr.itertuples(index=False)])
    p(f"\nEmpirical (add camp1's own picks in descending strength; opponent baseline V_opp={opp:.4f}):")
    p(f"{'k_added':>8} {'mean_V':>9} {'mean_P':>9} {'marginal_pp':>12}")
    marg = {}
    prevP = None
    for k in range(0, 6):
        vals, ps = [], []
        for r in te.itertuples(index=False):
            hs = sorted(r.picks_blue, key=lambda h: -(prior.get(h, 0.0) if pd.notna(prior.get(h, 0.0)) else 0.0))
            v = sum(prior.get(h, 0.0) if pd.notna(prior.get(h, 0.0)) else 0.0 for h in hs[:k]) - opp
            vals.append(v); ps.append(1 / (1 + np.exp(-(a + b * v))))
        mp = float(np.mean(ps)); mv = float(np.mean(vals))
        mpp = (mp - prevP) * 100 if prevP is not None else np.nan
        p(f"{k:>8} {mv:>9.4f} {mp:>9.4f} {mpp:>+12.3f}")
        marg[str(k)] = {"mean_V": mv, "mean_P": mp, "marginal_pp": float(mpp)}
        prevP = mp

    # ---------------- persist ----------------
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump({
            "split": SPLIT, "n_train": len(tr), "n_test": len(te),
            "train_camp1_win": float(tr.y.mean()), "test_camp1_win": float(te.y.mean()),
            "models": results, "bootstrap_ci": ci, "stages": stages,
            "marginal_gain": marg,
        }, fh, ensure_ascii=False, indent=2, default=float)
    with open(OUT_TXT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    p(f"\nWROTE {OUT_JSON}\nWROTE {OUT_TXT}")


if __name__ == "__main__":
    main()
