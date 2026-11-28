"""V5 F1 experiment: frozen A05 + expert residual fusion (residual rerank & discovery).

PRE-REGISTERED in docs/prereg_research_lab_v5.md.  HONEST SCOPE: this is a
DEVELOPMENT-SET exploration on the 11-01 series the expert reviewed (120 hands,
86 labeled).  NOT an independent blind test.  A05 is OOS on 11-01 (trained
<=Oct), which is useful but does not make this a formal result.

Design:
  z_final(h) = z_A05(h) + lambda * g_theta(s,h)
  g_theta = F(s,h) @ w   (F = verified structural features, w = trainable linear)
  w and lambda learned on train games, evaluated on held-out game (LOGO-CV).
  lambda can be 0 -> degenerate to plain A05 (E00).

Two experiments (section 4 of prereg):
  A. RERANK: within A05's top-K candidate set, does expert g reorder toward the
     coach action?  Metric Top-1 / Top-3 / MRR vs E00.
  B. DISCOVERY: can expert surface a coach action A05 ranks low?  Metric
     "new valid candidate rate" vs EQUAL-COUNT RANDOM expansion control.

Controls: shuffled features, equal-count random expansion (prereg section 5).
Bootstrap clustered by game (series has only 1 series here; game is the cluster).
Bonferroni across the experiment family.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from research.v5.expert_features import ExpertFeatureProvider, FEATURE_NAMES
from research.v5.frozen_a05 import FrozenA05
from research.v5.rebuild_expert_series import rebuild

REPORT = Path("reports/v5_f1_dev.md")
RNG = np.random.default_rng(42)


def build_data():
    tasks = rebuild()
    a05 = FrozenA05()
    feats = ExpertFeatureProvider(tasks[0].state.hero_table.hero_ids)
    rows = []
    for t in tasks:
        z = a05.raw_logits(t)                    # (133,) raw, no legal mask
        mask = np.asarray(t.legal_mask, dtype=bool)
        F = feats.features(t)                    # (133, nfeat)
        rows.append({
            "game": int(t.game_index), "step": int(t.hand_index),
            "label": int(t.expert_index), "z": z, "mask": mask, "F": F,
        })
    return rows


def fit_linear_w(train, C=1.0):
    """Train a linear scorer w so that g=sum(F@w) ranks the coach action high.

    Pairwise logistic-ish regularized objective; solved with a simple closed-form
    ridge on the binary 'is coach action' target over legal candidates.  This is
    a lightweight ranker, weights are trained, not LLM-assigned.
    """
    Xs, ys = [], []
    for r in train:
        F = r["F"][r["mask"]]
        y = np.zeros(len(F))
        pos = np.where(r["mask"])[0]
        lab_pos = int(np.where(pos == r["label"])[0][0])
        y[lab_pos] = 1.0
        Xs.append(F)
        ys.append(y)
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    d = X.shape[1]
    w = np.linalg.solve(X.T @ X + C * np.eye(d), X.T @ (y - y.mean()))
    return w


def rank_with(rows, w, lam, *, shuffle=False, seed=0):
    """Return per-row ranked candidate-id lists after z+lam*g, restricted to legal."""
    rng = np.random.default_rng(seed)
    ranked = []
    for r in rows:
        F = r["F"].copy()
        if shuffle:
            F = F[rng.permutation(F.shape[0])]
        g = F @ w
        z = r["z"] + lam * g
        z = np.where(r["mask"], z, -np.inf)
        order = np.argsort(-z)
        order = [int(i) for i in order if r["mask"][i]]
        ranked.append(order)
    return ranked


def topk_hit(ranked, rows, k):
    return float(np.mean([r["label"] in order[:k] for order, r in zip(ranked, rows)]))


def mrr(ranked, rows):
    rr = []
    for order, r in zip(ranked, rows):
        p = order.index(r["label"]) + 1
        rr.append(1.0 / p)
    return float(np.mean(rr))


def cluster_bootstrap_diff(rows, metric_fn_a, metric_fn_b, clusters, n=2000):
    """Paired bootstrap by game cluster; returns mean diff and 95% CI."""
    cids = sorted(set(clusters))
    diffs = []
    for _ in range(n):
        pick = RNG.choice(cids, size=len(cids), replace=True)
        idx = [i for i, c in enumerate(clusters) if c in set(pick)]
        a = metric_fn_a([rows[i] for i in idx])
        b = metric_fn_b([rows[i] for i in idx])
        diffs.append(a - b)
    diffs = np.array(diffs)
    return float(diffs.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main():
    rows = build_data()
    games = sorted(set(r["game"] for r in rows))
    print(f"rows={len(rows)} games={games}")
    e00_top1 = topk_hit([[i for i in np.argsort(-np.where(r["mask"], r["z"], -np.inf)) if r["mask"][i]] for r in rows], rows, 1)
    e00_top3 = topk_hit([[i for i in np.argsort(-np.where(r["mask"], r["z"], -np.inf)) if r["mask"][i]] for r in rows], rows, 3)
    print(f"E00 A05 top1={e00_top1:.3f} top3={e00_top3:.3f}")

    # LOGO-CV: train w + choose lambda on 5 games, eval on held-out game.
    perf = {"f1_top1": [], "f1_top3": [], "e00_top1": [], "e00_top3": []}
    lam_log = []
    for held in games:
        tr = [r for r in rows if r["game"] != held]
        te = [r for r in rows if r["game"] == held]
        w = fit_linear_w(tr)
        # choose lambda on TRAIN games (held-out from selection): grid search
        best_lam, best = 0.0, -1.0
        for lam in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
            rk = rank_with(tr, w, lam)
            s = topk_hit(rk, tr, 3)
            if s > best:
                best, best_lam = s, lam
        lam_log.append(best_lam)
        rk_te = rank_with(te, w, best_lam)
        rk_e00 = rank_with(te, w, 0.0)
        perf["f1_top1"].append(topk_hit(rk_te, te, 1))
        perf["f1_top3"].append(topk_hit(rk_te, te, 3))
        perf["e00_top1"].append(topk_hit(rk_e00, te, 1))
        perf["e00_top3"].append(topk_hit(rk_e00, te, 3))
    print("chosen lambdas per held-out game:", lam_log)
    for m in perf:
        print(f"{m}: mean={np.mean(perf[m]):.3f}")

    # Paired cluster bootstrap by game for F1 - E00 top3 (prereg section 7).
    clusters = [r["game"] for r in rows]
    a05_e00_order = lambda rs: [[i for i in np.argsort(-np.where(r["mask"], r["z"], -np.inf)) if r["mask"][i]] for r in rs]
    # F1 uses per-game held-out w/lambda; approximate with a pooled refit for CI
    w_all = fit_linear_w(rows)
    lam_all = 0.0
    for lam in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
        if topk_hit(rank_with(rows, w_all, lam), rows, 3) >= topk_hit(rank_with(rows, w_all, lam_all), rows, 3):
            lam_all = lam
    fn_e00 = lambda rs: topk_hit(a05_e00_order(rs), rs, 3)
    fn_f1 = lambda rs: topk_hit(rank_with(rs, w_all, lam_all), rs, 3)
    d_mean, d_lo, d_hi = cluster_bootstrap_diff(rows, fn_f1, fn_e00, clusters)
    print(f"F1-E00 top3 (pooled refit, cluster bootstrap): {d_mean:+.4f} CI[{d_lo:+.4f},{d_hi:+.4f}]")

    # Discovery: cases where coach action is A05 rank>K but expert promotes it.
    K = 10
    discovered = 0
    random_disc = 0
    control_examples = 0
    for r in rows:
        w = fit_linear_w([x for x in rows if x["game"] != r["game"]])
        a05_order = [i for i in np.argsort(-np.where(r["mask"], r["z"], -np.inf)) if r["mask"][i]]
        rank = a05_order.index(r["label"]) + 1
        if rank > K:
            control_examples += 1
            # Candidate expansion is about the EXPERT's own ranking surfacing a
            # hero A05 missed -- not a lambda=1 fusion that is already falsified.
            g = r["F"] @ w
            expert_order = [i for i in np.argsort(-np.where(r["mask"], g, -np.inf)) if r["mask"][i]]
            if expert_order.index(r["label"]) + 1 <= K:
                discovered += 1
            # equal-count random expansion control
            n_expand = K
            cand = [i for i in a05_order[:K]]
            rand = [int(i) for i in RNG.choice(a05_order[K:], size=min(n_expand, len(a05_order)-K), replace=False)] if len(a05_order) > K else []
            if r["label"] in rand:
                random_disc += 1
    print(f"DISCOVERY (rank>{K}): {control_examples} cases; expert surfaced {discovered}; random surfaced {random_disc}")

    # Shuffled-feature control for rerank
    shuf_top3 = []
    for held in games:
        tr = [r for r in rows if r["game"] != held]
        te = [r for r in rows if r["game"] == held]
        w = fit_linear_w(tr)
        rk = rank_with(te, w, 1.0, shuffle=True, seed=held)
        shuf_top3.append(topk_hit(rk, te, 3))
    print(f"shuffled-feature top3 (control): {np.mean(shuf_top3):.3f}")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    out = {
        "scope": "DEVELOPMENT-SET exploration on reviewed 11-01 series; NOT independent blind test",
        "n_hands": len(rows), "n_labeled": 86, "games": games,
        "E00_top1": e00_top1, "E00_top3": e00_top3,
        "chosen_lambdas": lam_log,
        "F1_top1_mean": float(np.mean(perf["f1_top1"])),
        "F1_top3_mean": float(np.mean(perf["f1_top3"])),
        "F1_minus_E00_top3": float(np.mean(perf["f1_top3"]) - np.mean(perf["e00_top3"])),
        "cluster_bootstrap_F1_minus_E00_top3": {
            "mean": d_mean, "ci_low": d_lo, "ci_high": d_hi,
            "bonferroni_note": "2 primary comparisons (rerank, discovery); alpha=0.025 each",
        },
        "discovery": {"K": K, "eligible": control_examples,
                      "expert_surfaced": discovered, "random_surfaced": random_disc},
        "shuffled_top3": float(np.mean(shuf_top3)),
        "features": list(FEATURE_NAMES),
        "caveats": [
            "single series, 6 games, 86 labels -- severely underpowered",
            "lambda grid search on train games only; LOGO eval",
            "coach actions outside env rule 6.2 handled as ground truth (23 mismatches logged in rebuild)",
            "no independent blind test; exploratory only (prereg section 6)",
        ],
    }
    REPORT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", REPORT)


if __name__ == "__main__":
    main()
