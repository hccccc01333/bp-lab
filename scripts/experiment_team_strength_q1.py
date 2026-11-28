"""Q1: are strong and weak teams' BP distributions separable? (pre-registered)

Design (docs/agent_team_strength_bp.md, locked 2026-11-20):
  label  : per decision, acting team's elo_pre (as-of) high vs low within the game
           -> strong(1) / weak(0); relative strength, leak-free
  features: BP-visible info only -- candidate availability (mask), prefix heroes,
           phase, step, first-pick side. NO outcome / team id / elo as features.
  splits : temporal holdout (train<2026-08 / test>=2026-08) + LOTO 8 tournaments
  verdict: test AUC 98.75% cluster-bootstrap lower bound > 0.5 (and sign across folds)

This is a DESCRIPTIVE test: separable BP != better BP != more wins.

Usage:
    python -I scripts/experiment_team_strength_q1.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from argparse import Namespace
from evaluate_oct_holdout import build_table, load_data  # noqa: E402
from experiment_draft_foundation import build_foundation_data, split_indices  # noqa: E402
from experiment_loto_selector import TOURNAMENTS  # noqa: E402
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET  # noqa: E402
import train_bc_seq as seq  # noqa: E402

OUT = ROOT / "reports/team_strength_q1.json"


def build_decisions() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return features [n,F], labels [n], league_of [n], match_id [n]."""
    args = Namespace(meta=ROOT / "runs/agent_kpl_v12_patch/hero_meta.npz",
                     patch_descriptors=ROOT / "runs/agent_kpl_v12_patch/patch_descriptors.npz")
    data, league_of, meta = build_foundation_data(args)
    # need samples' own_team_id aligned to data rows -> re-extract identically
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2024-10-01")].copy()
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(
        (ROOT / "data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    table = build_table(games, "2026-10-01", 42, heroes, hero_ids, args.meta)
    pdsc = seq.load_patch_descriptors(args.patch_descriptors)
    pool = games[(games["date"] >= "2025-01-01") & (games["date"] < "2026-11-01")].copy()
    samples, _ = seq.extract(pool, table, 20, False, None, None, None)
    assert len(samples) == len(data["actions"])

    # elo lookup by (match, game) -> (elo_blue, elo_red)
    pool = pool.copy()
    pool["key"] = pool["match_id"].astype(str) + "_" + pool["game_no"].astype(str)
    pidx = pool.set_index("key")
    elo = pidx[["elo_blue", "elo_red"]].to_dict("index")
    team_of = pidx[["blue_team_id", "red_team_id"]].to_dict("index")

    feats, labels, lids, mids = [], [], [], []
    n_heroes = len(hero_ids)
    for i, s in enumerate(samples):
        k = str(s.series_id) + "_" + str(s.game_no)
        if k not in elo:
            continue
        eb, er = elo[k]["elo_blue"], elo[k]["elo_red"]
        own = str(s.own_team_id)
        gkey = team_of[k]
        if own == str(gkey["blue_team_id"]):
            own_elo, opp_elo = eb, er
        elif own == str(gkey["red_team_id"]):
            own_elo, opp_elo = er, eb
        else:
            continue
        label = 1 if own_elo > opp_elo else 0
        # features: mask (availability, n_heroes) + prefix hero one-hot-sum (n_heroes)
        # + phase one-hot(4) + step norm(1) + side(1)
        mask = np.asarray(data["mask"][i], dtype=np.float32)
        pref = np.zeros(n_heroes, dtype=np.float32)
        for h in np.asarray(s.prefix_heroes)[: s.seq_len]:
            if 0 <= int(h) < n_heroes:
                pref[int(h)] += 1.0
        ph = np.zeros(4, dtype=np.float32)
        ph[int(s.phase)] = 1.0
        step = np.array([min(s.seq_len, 19) / 19.0], dtype=np.float32)
        side = np.array([1.0 if s.side else 0.0], dtype=np.float32)
        # meta features: candidate count, number already banned/picked
        meta_f = np.array([mask.sum(), (s.seq_len)], dtype=np.float32) / 20.0
        f = np.concatenate([mask, pref, ph, step, side, meta_f])
        feats.append(f); labels.append(label)
        lids.append(str(league_of[i])); mids.append(str(s.series_id))
    return np.asarray(feats), np.asarray(labels), np.asarray(lids), np.asarray(mids)


def boot_auc_ci(y, scores, clusters, n_boot=5000):
    """Cluster bootstrap 98.75% CI for pooled AUC (cluster = tournament)."""
    rng = np.random.default_rng(0)
    ucle = np.unique(clusters)
    aucs = []
    for _ in range(n_boot):
        pick = rng.choice(ucle, len(ucle), replace=True)
        idx = np.concatenate([np.flatnonzero(clusters == c) for c in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], scores[idx]))
    aucs = np.asarray(aucs)
    return {"auc": float(roc_auc_score(y, scores)),
            "ci": [float(np.quantile(aucs, 0.00625)), float(np.quantile(aucs, 0.99375))],
            "ci_level": 0.9875, "n_boot": len(aucs), "n_clusters": len(ucle)}


def fit_eval(Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=1000, C=0.1)
    clf.fit(sc.transform(Xtr), ytr)
    return clf.predict_proba(sc.transform(Xte))[:, 1]


def main():
    t0 = time.time()
    X, y, lids, mids = build_decisions()
    print(f"[data] n={len(y)} strong={int(y.sum())} weak={int((1-y).sum())} "
          f"leagues={len(np.unique(lids))}", flush=True)
    report = {"protocol": "Q1 strong/weak BP separability (docs/agent_team_strength_bp.md)",
              "label": "acting-team as-of elo_pre higher vs lower in game",
              "features": "BP-visible only (mask/prefix/phase/step/side/meta); no elo/outcome/teamid",
              "n": int(len(y)), "n_strong": int(y.sum()), "elapsed_sec": 0,
              "temporal": {}, "loto": {}, "verdict": None}

    # temporal holdout
    yr = np.array([int(str(x)[:4]) for x in lids])
    # use league year from TOURNAMENTS mapping instead of match id year
    lid_year = {lid: str(lid)[:4] for lid, _ in TOURNAMENTS}
    tr = np.array([int(lid_year.get(l, "0")) < 2026 for l in lids])
    te = ~tr
    s = fit_eval(X[tr], y[tr], X[te], y[te])
    auc = roc_auc_score(y[te], s)
    print(f"[temporal] train={tr.sum()} test={te.sum()} AUC={auc:.4f}", flush=True)
    report["temporal"] = {"auc": float(auc), "n_train": int(tr.sum()), "n_test": int(te.sum()),
                          "note": "cluster bootstrap on LOTO below is the inference; temporal is point estimate"}

    # LOTO: each tournament as test, rest train
    folds = [lid for lid, _ in TOURNAMENTS]
    per_fold = {}
    all_y, all_s, all_lid = [], [], []
    for test_lid in folds:
        trm = lids != test_lid
        if test_lid not in lids or trm.sum() < 100 or (lids == test_lid).sum() < 20:
            continue
        s = fit_eval(X[trm], y[trm], X[~trm], y[~trm])
        a = roc_auc_score(y[~trm], s)
        per_fold[test_lid] = {"auc": float(a), "n": int((~trm).sum())}
        all_y.append(y[~trm]); all_s.append(s); all_lid.append(np.full((~trm).sum(), test_lid))
        print(f"  [loto {test_lid}] n={(~trm).sum()} AUC={a:.4f}", flush=True)
    yy = np.concatenate(all_y); ss = np.concatenate(all_s); ll = np.concatenate(all_lid)
    ci = boot_auc_ci(yy, ss, ll, n_boot=5000)
    report["loto"] = {"per_fold": per_fold, "pooled": ci,
                      "sign_above_half": sum(1 for v in per_fold.values() if v["auc"] > 0.5),
                      "n_folds": len(per_fold)}
    # verdict: pooled 98.75% CI lower > 0.5
    report["verdict"] = "PASS" if ci["ci"][0] > 0.5 else "FAIL"
    report["elapsed_sec"] = int(time.time() - t0)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[loto pooled] AUC={ci['auc']:.4f} 98.75%CI=[{ci['ci'][0]:.4f},{ci['ci'][1]:.4f}] "
          f"sign {report['loto']['sign_above_half']}/{len(per_fold)} "
          f"=> {report['verdict']}", flush=True)
    print(f"[out] {OUT}", flush=True)


if __name__ == "__main__":
    main()
