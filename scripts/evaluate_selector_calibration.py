"""Direction 3: selector evaluation upgrade — Top-k -> calibrated distribution.

Current evaluation only reports Top-1/Top-3 (does the coach's action rank high?).
This adds proper distributional metrics on the deployed ensemble's softmax over
candidates: NLL, Brier, ECE, plus temperature scaling and per-intent breakdown.

Why this matters:
  * Top-k cannot distinguish "confident and right" from "flat/random but lucky".
  * A calibrated P(candidate is coach's action | state) is the natural object for
    (a) intent ambiguity analysis (flat distribution = genuinely multi-solution),
    (b) a behavior-policy propensity estimate for direction 2 (off-policy OPE).

Temperature T is fit on validation ONLY (2026-09), reported once on test
(2026-10).  Paired bootstrap on NLL vs T=1.

Usage
-----
    python -I scripts/evaluate_selector_calibration.py
"""

from __future__ import annotations
import os

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_selector_v27 as v27  # noqa: E402
import evaluate_selector_v31_capabilities as v31  # noqa: E402
import evaluate_selector_v32_phase as v32  # noqa: E402

PHASES = {"ban": {0, 2}, "pick": {1, 3}}


def softmax_np(s: np.ndarray, T: float) -> np.ndarray:
    z = np.asarray(s, dtype=float) / T
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def metrics(probs: list[np.ndarray], experts: list[int]):
    nll, brier = [], []
    for p, ex in zip(probs, experts):
        if p[ex] <= 0:
            nll.append(50.0)
        else:
            nll.append(-np.log(p[ex]))
        brier.append(float(((p - np.eye(len(p))[ex]) ** 2).sum()))
    return np.array(nll), np.array(brier)


def ece(probs: list[np.ndarray], experts: list[int], bins: int = 10):
    """Top-class confidence calibration: predicted max-p vs accuracy of argmax."""
    conf = np.array([p.max() for p in probs])
    correct = np.array([int(np.argmax(p) == ex) for p, ex in zip(probs, experts)])
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    out = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            out += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(out)


def fit_temperature(probs_t1: list[np.ndarray], experts: list[int], grid=None):
    """Find T minimizing val NLL (temperature scaling)."""
    if grid is None:
        grid = np.linspace(0.5, 4.0, 71)
    best = (float("inf"), 1.0)
    for T in grid:
        nll, _ = metrics([softmax_np(np.log(np.clip(p, 1e-9, 1)) * 1.0, T) for p in probs_t1], experts)
        # probs_t1 are already softmax@T=1; renormalize in log space by 1/T
        # equivalently: softmax(log(p) / T)
        if nll.mean() < best[0]:
            best = (float(nll.mean()), float(T))
    return (best[1], best[0])


def paired_delta(a: np.ndarray, b: np.ndarray, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(a), len(a))
        d.append(a[idx].mean() - b[idx].mean())
    return {"delta": float(a.mean() - b.mean()),
            "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--labels-cache", type=Path, default=Path("runs/intent_labels.pt"))
    ap.add_argument("--caps", type=Path, default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--out", type=Path, default=Path("reports/selector_calibration.json"))
    ap.add_argument("--lambdas", type=Path, default=Path("runs/agent_kpl_v12_patch/hero_meta.npz"))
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
    label_cache = torch.load(args.labels_cache, map_location="cpu", weights_only=False)

    report = {"protocol": {"val": "2026-09", "test": "2026-10"}, "phases": {}}
    for phase, ps in PHASES.items():
        ckpt = Path("runs/selector_v29_ens_ban.pt") if phase == "ban" else Path("runs/selector_v29np_ens_pick.pt")
        rows = {k: v32.build_rows(rows_all[k], data[k], table, ps, phase,
                                  use_caps=(phase == "ban"), caps=caps if phase == "ban" else None,
                                  use_phase=False, prior=None, phase_mode="")
                for k in ("val", "test")}
        scores = {k: v32.score_v31(ckpt, rows[k], phase) for k in ("val", "test")}
        experts = {k: [r["label"] for r in rows[k]] for k in ("val", "test")}
        valid = {k: [i for i, e in enumerate(experts[k]) if e in range(len(scores[k][i]))]
                 for k in ("val", "test")}

        p_val = [softmax_np(scores["val"][i], 1.0) for i in valid["val"]]
        e_val = [experts["val"][i] for i in valid["val"]]
        T, val_nll = fit_temperature(p_val, e_val)
        print(f"[{phase}] fitted T={T:.2f} (val NLL@T=1 {val_nll:.4f})", flush=True)

        p_t1 = [softmax_np(scores["test"][i], 1.0) for i in valid["test"]]
        p_tT = [softmax_np(scores["test"][i], T) for i in valid["test"]]
        e_te = [experts["test"][i] for i in valid["test"]]
        nll1, brier1 = metrics(p_t1, e_te)
        nllT, brierT = metrics(p_tT, e_te)
        # flatness: entropy of the distribution (high = ambiguous hand)
        ent = np.array([-sum(x * np.log(x + 1e-9) for x in p) for p in p_t1])
        h3 = v27.rank_metrics([rows["test"][i] for i in valid["test"]],
                              [scores["test"][i] for i in valid["test"]])[1]

        # per-confidence buckets (are high-confidence decisions more accurate?)
        conf = np.array([p.max() for p in p_t1])
        correct = np.array([int(np.argmax(p) == ex) for p, ex in zip(p_t1, e_te)])
        buckets = {}
        for name, m in (("low50", conf <= np.quantile(conf, 0.5)),
                        ("high50", conf > np.quantile(conf, 0.5)),
                        ("high90", conf > np.quantile(conf, 0.9))):
            buckets[name] = {"n": int(m.sum()), "acc": float(correct[m].mean()),
                             "mean_entropy": float(ent[m].mean())}

        # per-intent breakdown (which intents are ambiguous?)
        by_intent = {}
        labs = torch.load(args.labels_cache, map_location="cpu", weights_only=False)["test"]
        for ii, di in enumerate(valid["test"]):
            rec = labs[di] if di < len(labs) else None
            lab = rec["label"] if rec else None
            if lab is None:
                continue
            k = lab  # label cache stores the intent name string directly
            if k not in by_intent:
                by_intent[k] = {"n": 0, "entropy": [], "correct": []}
            by_intent[k]["n"] += 1
            by_intent[k]["entropy"].append(ent[ii])
            by_intent[k]["correct"].append(correct[ii])
        by_intent = {k: {"n": v["n"], "mean_entropy": float(np.mean(v["entropy"])),
                         "top1_acc": float(np.mean(v["correct"]))}
                     for k, v in by_intent.items()}

        entry = {
            "ckpt": str(ckpt), "n_test": len(e_te), "T": T,
            "top1": float(correct.mean()), "top3": float(h3.mean()),
            "T1": {"nll": float(nll1.mean()), "brier": float(brier1.mean()), "ece": ece(p_t1, e_te)},
            "Tfit": {"nll": float(nllT.mean()), "brier": float(brierT.mean()), "ece": ece(p_tT, e_te)},
            "nll_delta_Tfit_vs_T1": paired_delta(nll1, nllT),
            "mean_entropy": float(ent.mean()),
            "confidence_buckets": buckets,
            "by_intent": by_intent,
        }
        # delta must be Tfit - T1 (negative = better)
        d = entry["nll_delta_Tfit_vs_T1"]
        d["delta"] = -d["delta"]; d["ci95"] = [-d["ci95"][1], -d["ci95"][0]]
        report["phases"][phase] = entry
        print(f"[{phase}] NLL T=1 {nll1.mean():.4f} | T={T:.2f} {nllT.mean():.4f} "
              f"(d {d['delta']:+.4f} CI [{d['ci95'][0]:+.4f},{d['ci95'][1]:+.4f}]) "
              f"ECE {entry['T1']['ece']:.4f}->{entry['Tfit']['ece']:.4f} entropy {ent.mean():.3f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
