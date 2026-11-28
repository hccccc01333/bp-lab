# -*- coding: utf-8 -*-
"""D13 Tasks 1 & 4: third out-of-window validation + D8 feature-gain robustness.

Frozen D8 architecture: train stats & models from peak games with date < 2026-11-01
(624 games); test on a completely disjoint later window from peak_bp_fresh with
date >= 2026-11-11 (1,371 games). The fresh window never entered D8's architecture
selection, so this is a pure out-of-sample / out-of-window check.

Outputs: findings/D13_extvalid.json (non-empty check inside save_json).
"""
import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from d8_common import (FEATURES, load_games, split_games, load_roles, load_external,
                       build_train_stats, build_matrix, evaluate_rankings, save_json, FIND)
from d13_common import (load_fresh_games, ranks_from_scores, fit_predict,
                        bootstrap_metric, paired_boot_from_per)

t0 = time.time()
CUT = pd.Timestamp("2026-11-11").date()

# --------------------------------------------------------------------------- #
# Data: D8 frozen train, two evaluation windows
# --------------------------------------------------------------------------- #
peak_games, allh = load_games()              # 2978 games, 133 heroes
tr, te, _ = split_games(peak_games, "strict")
trg = [g for g in peak_games if g["game_key"] in tr]
peg = [g for g in peak_games if g["game_key"] in te]
fresh_games = load_fresh_games(min_date=CUT) # 1371 games, fully disjoint in time
allh_fresh = sorted(set(allh) | {646})       # one new hero appears only in fresh

roles = load_roles()
ext = load_external()
ts = build_train_stats(trg, allh, ext)
# fresh introduces one post-cutoff hero (646) absent from the frozen train stats;
# give it the same smoothed prior used in build_train_stats so it can be ranked.
_new = [h for h in allh_fresh if h not in ts["pop_pick"]]
_den = ts["n_train"] + 0.5 * len(allh)
for h in _new:
    ts["pop_pick"][h] = 0.5 / _den
    ts["pop_ban"][h] = 0.5 / _den
    ts["squeeze"][h] = ts["pop_pick"][h] / (1.0 - min(ts["pop_ban"][h], .95) + 1e-6)
    ts["repeat"][h] = 0.0
print(f"[data] added smoothed stats for new heroes: {_new}", flush=True)
IDX = {f: i for i, f in enumerate(FEATURES)}
print(f"[data] train={len(trg)} peak_inwin_test={len(peg)} fresh_out_test={len(fresh_games)} "
      f"heroes peak={len(allh)} fresh={len(allh_fresh)}", flush=True)

SETS = {
    "pop": ["pop_pick"],
    "pop_role": ["pop_pick", "role_fit", "role_fit_alt", "n_missing"],
    "pop_partner": ["pop_pick", "partner_tr", "partner_kpl"],
    "pop_squeeze": ["pop_pick", "pop_ban", "squeeze"],
    "full": FEATURES,
}
PHASES = ["pick1", "pick2"]


def build_test(games, keys, pool, tag):
    X, y, _, meta = build_matrix(games, pool, ts, ext, roles, use_external=False,
                                 phases=PHASES, keep_keys=keys)
    print(f"[matrix/{tag}] rows={X.shape[0]} pos={int(y.sum())}", flush=True)
    return X, y, meta


Xtr, ytr, _, mtr = build_matrix(trg, allh, ts, ext, roles, use_external=False, phases=PHASES)
gtr = np.array([m[1] for m in mtr])
print(f"[matrix/train] rows={Xtr.shape[0]} pos={int(ytr.sum())}", flush=True)

Xpe, ype, mpe = build_test(peak_games, te, allh, "peak_inwin")
Xfr, yfr, mfr = build_test(fresh_games, {g["game_key"] for g in fresh_games}, allh_fresh, "fresh_out")


def evaluate_phase_special(Xe, ye, me, tag):
    """Phase-specialized model: pick1 LGBM, pick2 logit; baseline = train pop."""
    ge = np.array([m[1] for m in me])
    sc = np.empty(len(me), dtype=float)
    for mask_tr, mask_te, model in [(gtr < 12, ge < 12, "lgbm"), (gtr >= 12, ge >= 12, "logit")]:
        sc[mask_te] = fit_predict(Xtr[mask_tr], ytr[mask_tr], Xe[mask_te], FEATURES, model, IDX)
    rk, tg = ranks_from_scores(me, ye, sc)
    r = evaluate_rankings(rk, tg)
    base = np.array([ts["pop_pick"][m[4]] for m in me])
    rk0, tg0 = ranks_from_scores(me, ye, base)
    r0 = evaluate_rankings(rk0, tg0)
    boot = paired_boot_from_per(r["per"], r0["per"])
    bmodel = bootstrap_metric(r["per"]); bbase = bootstrap_metric(r0["per"])
    print(f"[{tag}] model Top1={r['top1']:.4f} CI={[round(x,4) for x in bmodel['ci_top1']]} "
          f"Top3={r['top3']:.4f} | base Top1={r0['top1']:.4f} Top3={r0['top3']:.4f} "
          f"| dTop1={boot['point'][0]:.4f} CI={[round(x,4) for x in boot['ci_top1']]} n={r['n']}", flush=True)
    return dict(model={k: v for k, v in r.items() if k != "per"},
                model_bootstrap=bmodel,
                baseline={k: v for k, v in r0.items() if k != "per"},
                baseline_bootstrap=bbase,
                paired_boot_vs_baseline=boot, _per_model=r["per"], _per_base=r0["per"])


res_peak = evaluate_phase_special(Xpe, ype, mpe, "peak_inwin(>=11-01)")
res_fresh = evaluate_phase_special(Xfr, yfr, mfr, "fresh_out(>=11-11)")


def evaluate_ablation(Xe, ye, me, tag):
    """D8-style ablation: per-phase logit for each feature set, pooled pick hands."""
    ge = np.array([m[1] for m in me])
    out = {}
    for sname, cols in SETS.items():
        sc = np.empty(len(me), dtype=float)
        for mask_tr, mask_te in [(gtr < 12, ge < 12), (gtr >= 12, ge >= 12)]:
            sc[mask_te] = fit_predict(Xtr[mask_tr], ytr[mask_tr], Xe[mask_te], cols, "logit", IDX)
        rk, tg = ranks_from_scores(me, ye, sc)
        r = evaluate_rankings(rk, tg)
        out[sname] = dict(top1=r["top1"], top3=r["top3"], ndcg10=r["ndcg10"], n=r["n"], _per=r["per"])
    base = out["pop"]
    for k, v in out.items():
        boot = paired_boot_from_per(v["_per"], base["_per"])
        v["d_top1_vs_pop"] = boot["point"][0]
        v["d_top1_ci"] = boot["ci_top1"]
        v["d_top3_vs_pop"] = boot["point"][1]
        v["d_top3_ci"] = boot["ci_top3"]
    print(f"[ablation/{tag}] " + " | ".join(
        f"{k}:{v['top1']:.4f}/{v['top3']:.4f}(dTop1 {v['d_top1_vs_pop']:+.4f})"
        for k, v in out.items()), flush=True)
    return out


abl_peak = evaluate_ablation(Xpe, ype, mpe, "peak_inwin")
abl_fresh = evaluate_ablation(Xfr, yfr, mfr, "fresh_out")

# --------------------------------------------------------------------------- #
# Assemble (strip per-row arrays before JSON)
# --------------------------------------------------------------------------- #
def strip(o):
    return {k: v for k, v in o.items() if not k.startswith("_")}


out = {
    "meta": dict(
        task="D13 Task1 out-of-window validation + Task4 feature robustness",
        frozen_model="D8: pick1 LightGBM + pick2 logistic, trained on peak<11-01 (624 games); "
                     "prior snapshot disabled; candidate = hero pool minus visible prefix",
        train=dict(n_games=len(trg), window=[str(min(g["date"] for g in trg)), str(max(g["date"] for g in trg))],
                   pick_hands=int(ytr.sum())),
        peak_inwin_test=dict(n_games=len(peg), window=[str(min(g["date"] for g in peg)), str(max(g["date"] for g in peg))]),
        fresh_out_test=dict(n_games=len(fresh_games),
                            window=[str(min(g["date"] for g in fresh_games)), str(max(g["date"] for g in fresh_games))],
                            hero_pool=len(allh_fresh), new_hero=646,
                            note="fresh >=11-11 is disjoint from D8 train AND D8 test windows; "
                                 "never used for architecture selection"),
        baseline="train-only pick popularity (cnt+0.5)/(n_train+0.5*H); ties by hero_id asc",
        ci="game-clustered paired bootstrap, 2000 resamples, seed 13",
        elapsed_s=round(time.time() - t0, 1),
    ),
    "phase_specialized": {
        "peak_inwin": strip(res_peak),
        "fresh_out": strip(res_fresh),
    },
    "ablation": {
        "peak_inwin": {k: strip(v) for k, v in abl_peak.items()},
        "fresh_out": {k: strip(v) for k, v in abl_fresh.items()},
    },
}
save_json(out, os.path.join(FIND, "D13_extvalid.json"))
print("WROTE D13_extvalid.json", round(time.time() - t0, 1), "s", flush=True)
