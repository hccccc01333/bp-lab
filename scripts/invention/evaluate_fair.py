"""Fair invention evaluation with a FIXED full-hero candidate pool.

Key methodology fix (2026-11-19): earlier backtests derived the pilot pool from
the event heroes themselves (24-26 heroes), which shrank the candidate set to
~60-110 and made chance baseline deceptively low ("#2/66" looked great).
With a fixed 133-hero pool, unseen pairs number ~2700 and the same score ranks
events around ~1000 — better than chance but useless for actual top-k proposal.

This script is the honest evaluation; backtest.py / backtest_lift.py are kept as
the (documented) flawed versions for reproducibility.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from affordance import load_extracted, pair_synergy  # noqa: E402
from backtest import (build_history, evaluate, kb_provides, load_games,  # noqa: E402
                      summarize)
from backtest_lift import OUT as LIFT_OUT, compute_lift_events  # noqa: E402

REPORT = Path(__file__).resolve().parents[2] / "reports/invention_eval_fair.json"


def score_variant_scores(llm, kb, pool, use: str):
    """Return scoring dicts for evaluate()'s 'llm'/'kb' slots."""
    if use == "kb":
        return kb, kb
    if use == "llm":
        return llm, kb
    if use == "hybrid":
        # average of the two normalized pair scores
        def hybrid_pair(a, b):
            return 0.5 * pair_synergy(llm[a], llm[b]) + 0.5 * pair_synergy(kb[a], kb[b])
        h = {a: {b: hybrid_pair(a, b) for b in pool} for a in pool}
        return h, kb
    raise ValueError(use)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--use", choices=["kb", "llm", "hybrid"], default="llm")
    ap.add_argument("--min-lift", type=float, default=3.0)
    ap.add_argument("--min-games", type=int, default=5)
    ap.add_argument("--out", type=Path, default=REPORT)
    args = ap.parse_args()

    g, names = load_games()
    pf, hf, pt, hd = build_history(g)
    events = compute_lift_events(g, pf, hf, pt,
                                 min_lift=args.min_lift, min_games=args.min_games)
    kb = kb_provides()
    llm = load_extracted()
    pool = sorted(set(kb) & set(llm))
    print(f"[fair] pool={len(pool)} events={len(events)} use={args.use}", flush=True)

    s1, s2 = score_variant_scores(llm, kb, pool, args.use)
    results = evaluate(events, pf, hf, hd, pool, s1, s2, names)
    summary = {k: summarize(results, k) for k in ("llm", "kb", "pop")}
    chance = sum(r["n_cand"] + 1 for r in results) / max(1, len(results)) / 2
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"chance mean_rank={chance:.1f}", flush=True)
    for r in results:
        print(f"  {r['name']:<14} {r['date']} score#{r['llm_rank']:<4}/{r['n_cand']} pop#{r['pop_rank']}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "method": "FIXED 133-hero pool; lift invention events; score ranks unseen pairs at t0",
        "pool_size": len(pool), "events": len(events), "use": args.use,
        "min_lift": args.min_lift, "min_games": args.min_games,
        "summary": summary, "chance_mean_rank": round(chance, 1),
        "results": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
