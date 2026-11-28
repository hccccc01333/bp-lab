"""Diagnostics for the credible-judge search experiment.

Answers three questions from the cached per-candidate rollout scores:
  1. Is there a small blend weight that keeps expert alignment while raising
     the judge's score of the chosen candidate?
  2. Does the rerank damage come from one phase (ban vs pick)?
  3. Is the judge essentially a "hot hero" score (candidate D-1 win-rate gain)?

Usage:
    python -I scripts/analyze_search_credible_judge.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from bp_decision_aid import LineupAid  # noqa: E402


def z(x):
    x = np.asarray(x, dtype=float)
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)


def main() -> None:
    src = ROOT / "reports/search_credible_judge.json"
    data = json.loads(src.read_text(encoding="utf-8"))
    rows = data["rows"]
    cov = [r for r in rows if r["in_cand"]]
    print(f"[data] states={len(rows)} covered={len(cov)} games={len(set(r['match_id'] for r in rows))}")

    # 1) blend curve
    blend = []
    for lam in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0):
        t1 = t3 = 0
        chosen_wr = []
        for r in cov:
            bp = np.asarray(r["base_probs"], dtype=float)
            wr = np.asarray(r["wr_scores"], dtype=float)
            sc = (1.0 - lam) * z(bp) + lam * z(wr)
            order = np.argsort(-sc)
            rank = int(np.where(order == r["cand_ids"].index(r["actual"]))[0][0]) + 1
            t1 += rank == 1
            t3 += rank <= 3
            chosen_wr.append(float(wr[order[0]]))
        blend.append({
            "lambda": lam,
            "top1": t1 / len(cov),
            "top3": t3 / len(cov),
            "mean_chosen_judge_score": float(np.mean(chosen_wr)),
        })
    print("\n[blend] lambda  top1    top3    judge_score")
    for b in blend:
        print(f"        {b['lambda']:.2f}   {b['top1']:.3f}  {b['top3']:.3f}  {b['mean_chosen_judge_score']:.3f}")

    # 2) phase breakdown
    phases = {}
    for kind in ("ban", "pick"):
        sub = [r for r in cov if r["kind"] == kind]
        if not sub:
            continue
        phases[kind] = {
            "n": len(sub),
            "base": {"top1": float(np.mean([r["base_rank"] == 1 for r in sub])),
                     "top3": float(np.mean([r["base_rank"] <= 3 for r in sub]))},
            "win_rerank": {"top1": float(np.mean([r["wr_rank"] == 1 for r in sub])),
                           "top3": float(np.mean([r["wr_rank"] <= 3 for r in sub]))},
            "value_rerank": {"top1": float(np.mean([r["vm_rank"] == 1 for r in sub])),
                             "top3": float(np.mean([r["vm_rank"] <= 3 for r in sub]))},
        }
    print("\n[phase]", json.dumps(phases, ensure_ascii=False, indent=2))

    # 3) is the judge just a hot-hero score?
    aid = LineupAid(ROOT / "data/models/lineup_win_model.json",
                    ROOT / "data/processed/91m/hero_daily.parquet",
                    strict=True, min_pick_rate=0.0)
    xs, ys, top_is_hottest = [], [], 0
    for r in rows:
        aid.set_date(r["date"])
        gains = [aid.gain(h) or 0.0 for h in r["cand_ids"]]
        wr = np.asarray(r["wr_scores"], dtype=float)
        xs.extend(gains)
        ys.extend(wr.tolist())
        if int(np.argmax(wr)) == int(np.argmax(gains)):
            top_is_hottest += 1
    xs, ys = np.asarray(xs), np.asarray(ys)
    corr = float(np.corrcoef(xs, ys)[0, 1]) if xs.std() > 0 else float("nan")
    judge_is_hot = {
        "pearson_gain_vs_judge_score": corr,
        "judge_top_is_highest_gain": top_is_hottest / max(len(rows), 1),
        "n_pairs": int(len(xs)),
    }
    print("\n[hot-hero]", json.dumps(judge_is_hot, ensure_ascii=False, indent=2))

    out = ROOT / "reports/search_credible_judge_diag.json"
    out.write_text(json.dumps({"blend": blend, "phase": phases,
                               "hot_hero": judge_is_hot},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[out] {out}")


if __name__ == "__main__":
    main()
