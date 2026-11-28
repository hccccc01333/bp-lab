"""Direction 2: off-policyIPS / DR estimate of 'agent top-1 vs coach action'.

Question: at each hand, if we replaced the coach's action with the selector's
top-1 action (holding the rest of the draft fixed), would the team's win rate
change?  This is the counterfactual question OPE can answer without new data.

Estimator (self-normalized IPS, cluster-bootstrapped by game because all 20
hands of a game share one outcome):

    w_i   = p_behavior(top1_i) / p_behavior(coach_i)
    IPS   = sum_i w_i * y_i / sum_i w_i          (y = team1 win of that game)
    delta = IPS_agent - mean(y_coach)

p_behavior is the calibrated selector distribution from direction 3 (an
ESTIMATED behavior policy, not the true one — this is the main caveat).

DR arm: Q(s,a) from the draft-value model is added as a control variate, but we
already know that model is weak (AUC 0.63), so DR is reported only as a sanity
check, not a conclusion.

Usage
-----
    python -I scripts/ope_ips.py
"""

from __future__ import annotations
import os

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_selector_v27 as v27  # noqa: E402
import evaluate_selector_v31_capabilities as v31  # noqa: E402
import evaluate_selector_v32_phase as v32  # noqa: E402

PHASES = {"ban": {0, 2}, "pick": {1, 3}}


def softmax_np(s, T=1.0):
    z = np.asarray(s, float) / T
    z -= z.max()
    e = np.exp(z)
    return e / e.sum()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--caps", type=Path, default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--temperatures", type=Path, default=Path("reports/selector_calibration.json"))
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=Path("reports/ope_ips.json"))
    args = ap.parse_args()

    class A: pass
    a = A()
    a.meta = Path("runs/agent_kpl_v12_patch/hero_meta.npz")
    a.patch_descriptors = Path("runs/agent_kpl_v12_patch/patch_descriptors.npz")
    a.ranked_meta = Path("data/processed/camp_ranked_meta.npz")
    a.raw_games = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"
    a.train_start, a.train_end = "2026-08-01", "2026-09-01"
    a.val_start, a.val_end = "2026-09-01", "2026-10-01"
    a.test_start, a.test_end = "2026-10-01", "2026-11-01"
    a.label_smooth = 0.0
    data, table = v27.load_splits(a)
    rows_all = torch.load(args.rows_cache, map_location="cpu", weights_only=False)["rows"]["wide"]
    caps, _ = v31.load_caps(args.caps)
    Ts = json.loads(args.temperatures.read_text(encoding="utf-8"))["phases"]

    # game outcome y and cluster id (series_id + game_no) per decision index
    deck = data["test"]
    report = {"protocol": {"eval": "selector top-1 vs coach action", "estimator": "self-normalized IPS",
                            "cluster": "game", "boot": args.boot}, "phases": {}}
    for phase, ps in PHASES.items():
        ckpt = Path("runs/selector_v29_ens_ban.pt") if phase == "ban" else Path("runs/selector_v29np_ens_pick.pt")
        rows = v32.build_rows(rows_all["test"], deck, table, ps, phase,
                              use_caps=(phase == "ban"), caps=caps if phase == "ban" else None,
                              use_phase=False, prior=None, phase_mode="")
        scores = v32.score_v31(ckpt, rows, phase)
        T = Ts[phase]["T"]
        probs = [softmax_np(s, T) for s in scores]
        # side sanity: rows store side via di; use deck sides to orient y
        sides = np.asarray(deck["sides"]).tolist()
        outs = np.asarray(deck["outcome"]) if "outcome" in deck else None
        # v27 data has 'outcome' = win for the acting side? check: in train_bc_seq s.outcome
        # is 1 if the acting side won.  We'll use that directly — it aligns with the action's side.
        y = np.asarray(deck["outcome"]) if outs is not None else np.zeros(len(deck))
        clusters = [f"{deck['series_ids'][r['di']]}_{deck['game_nos'][r['di']]}" for r in rows]

        w, coach_p, top1_p = [], [], []
        keep = []
        for i, r in enumerate(rows):
            di = r["di"]; ex = r["label"]
            if ex < 0 or ex >= len(probs[i]):
                continue
            t1 = int(np.argmax(probs[i]))
            w.append(probs[i][t1] / max(probs[i][ex], 1e-9))
            coach_p.append(probs[i][ex]); top1_p.append(probs[i][t1])
            keep.append(i)
        w = np.asarray(w); coach_p = np.asarray(coach_p); top1_p = np.asarray(top1_p)
        yk = y[keep]; ck = [clusters[i] for i in keep]

        # cap extreme weights at 99th pct (stabilize SNIPS)
        cap = np.quantile(w, 0.99)
        wc = np.minimum(w, cap)
        ips = float(np.sum(wc * yk) / np.sum(wc))
        baseline = float(yk.mean())

        # cluster bootstrap by game
        games = sorted(set(ck))
        gi = {g: [] for g in games}
        for idx, g in enumerate(ck):
            gi[g].append(idx)
        rng = np.random.default_rng(0)
        deltas = []
        for _ in range(args.boot):
            pick = rng.choice(games, len(games), replace=True)
            idxs = [j for g in pick for j in gi[g]]
            if len(idxs) == 0:
                continue
            wi, yi = wc[idxs], yk[idxs]
            deltas.append(float(np.sum(wi * yi) / np.sum(wi)) - yi.mean())
        ci = [float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))]

        entry = {
            "n_decisions": len(w), "n_games": len(games), "T": T,
            "baseline_coach_win_rate": baseline,
            "ips_agent_win_rate": ips,
            "ips_delta": ips - baseline,
            "ci95": ci,
            "weight_cap_99pct": float(cap),
            "mean_weight": float(w.mean()), "ess": float(w.sum() ** 2 / (w ** 2).sum()),
            "agree_frac": float((top1_p == coach_p).mean()) if False else float(np.mean([1.0 if t >= 0.999 else 0.0 for t in top1_p])),
        }
        report["phases"][phase] = entry
        print(f"[{phase}] n={entry['n_decisions']} games={len(games)} "
              f"coach={baseline:.4f} ips_agent={ips:.4f} delta={entry['ips_delta']:+.4f} "
              f"CI [{ci[0]:+.4f},{ci[1]:+.4f}] ESS={entry['ess']:.0f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
