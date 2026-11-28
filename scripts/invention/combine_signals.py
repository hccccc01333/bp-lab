"""Combine pop / KB / LLM signals for invention ranking.

Tests:
  - weighted percentile-rank fusion (grid over weights)
  - two-stage: pop top-K recall -> mechanism rerank within that subset
Raw scores are converted to percentile ranks within each event's candidate set
so signals on different scales are comparable. All weights tuned on 21 events;
report them as exploratory, not a clean holdout.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from affordance import load_extracted, pair_synergy  # noqa: E402
from backtest import build_history, kb_provides, load_games  # noqa: E402
from backtest_lift import compute_lift_events  # noqa: E402

REPORT = Path(__file__).resolve().parents[2] / "reports/invention_combined.json"


def build_event_candidates(events, pf, hf, hd, pool, kb, llm, names):
    """For each event compute raw scores for every unseen pair in fixed pool."""
    ts = {h: pd.Timestamp(hf[h]) for h in pool if h in hf}
    out = []
    for ev in events:
        p, T = ev["pair"], ev["t0"]
        established = [h for h in pool if h in ts and ts[h] <= T - pd.Timedelta(days=1)]
        unseen = [q for q in itertools.combinations(sorted(established), 2)
                  if q not in pf or pf[q] >= T]
        if p not in unseen:
            continue
        freq = {h: sum(1 for d in hd[h] if T - pd.Timedelta(days=90) <= d < T)
                for h in established}
        raw = {
            "pop": {q: min(freq[q[0]], freq[q[1]]) for q in unseen},
            "kb": {q: pair_synergy(kb[q[0]], kb[q[1]], use_llm_requires=False) for q in unseen},
            "llm": {q: pair_synergy(llm[q[0]], llm[q[1]]) for q in unseen},
        }
        # convert each signal to percentile rank within this event (0..1, higher=better)
        pct = {}
        for key, scores in raw.items():
            order = sorted(unseen, key=lambda q: (scores[q], q))
            pct[key] = {q: i / max(1, len(order) - 1) for i, q in enumerate(order)}
        out.append({"pair": p, "name": f"{names.get(p[0])}+{names.get(p[1])}",
                    "date": str(T.date()), "unseen": unseen, "raw": raw, "pct": pct})
    return out


def rank_of(event, fused, target):
    order = sorted(event["unseen"], key=lambda q: (-fused[q], q))
    return order.index(target) + 1, len(order)


def stats(ranks):
    n = len(ranks)
    return {"n": n, "mean_rank": round(sum(ranks) / n, 1),
            "recall@5": round(sum(r <= 5 for r in ranks) / n, 3),
            "recall@20": round(sum(r <= 20 for r in ranks) / n, 3),
            "recall@100": round(sum(r <= 100 for r in ranks) / n, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPORT)
    args = ap.parse_args()

    g, names = load_games()
    pf, hf, pt, hd = build_history(g)
    events = compute_lift_events(g, pf, hf, pt, min_lift=3.0, min_games=5)
    kb, llm = kb_provides(), load_extracted()
    pool = sorted(set(kb) & set(llm))
    evs = build_event_candidates(events, pf, hf, hd, pool, kb, llm, names)
    print(f"[combine] {len(evs)} events, pool={len(pool)}", flush=True)

    report: dict = {"n_events": len(evs), "pool": len(pool)}

    # baseline: each signal alone
    for key in ("pop", "kb", "llm"):
        ranks = [rank_of(e, e["pct"][key], e["pair"])[0] for e in evs]
        report[f"alone_{key}"] = stats(ranks)

    # weighted percentile-rank fusion grid
    grid = []
    for wp in (0.0, 0.34, 0.5, 0.66, 0.8, 1.0):
        for wk in (0.0, 0.25, 0.5):
            for wl in (0.0, 0.25, 0.5):
                s = wp + wk + wl
                if abs(s - 1.0) > 1e-6:
                    continue
                ranks = []
                for e in evs:
                    fused = {q: wp * e["pct"]["pop"][q] + wk * e["pct"]["kb"][q]
                             + wl * e["pct"]["llm"][q] for q in e["unseen"]}
                    ranks.append(rank_of(e, fused, e["pair"])[0])
                grid.append({"w_pop": wp, "w_kb": wk, "w_llm": wl, **stats(ranks)})
    grid.sort(key=lambda x: (x["mean_rank"], -x["recall@100"]))
    report["fusion_grid_top"] = grid[:12]

    # two-stage: pop top-K recall, then mechanism rerank inside
    twostage = []
    for K in (100, 300, 600, 1000):
        for rerank in ("kb", "llm", "pop"):
            ranks, recalls = [], []
            for e in evs:
                pop_order = sorted(e["unseen"], key=lambda q: (-e["pct"]["pop"][q], q))
                recalled = set(pop_order[:K])
                if e["pair"] not in recalled:
                    ranks.append(len(e["unseen"]))
                    continue
                sub = [q for q in e["unseen"] if q in recalled]
                fused = {q: e["pct"][rerank][q] for q in sub}
                order = sorted(sub, key=lambda q: (-fused[q], q))
                ranks.append(order.index(e["pair"]) + 1)
            twostage.append({"K": K, "rerank": rerank, **stats(ranks)})
    report["two_stage"] = twostage

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== alone ===")
    for k in ("pop", "kb", "llm"):
        print(f"  {k}: {report[f'alone_{k}']}")
    print("\n=== fusion grid top ===")
    for r in grid[:8]:
        print(f"  pop={r['w_pop']:.2f} kb={r['w_kb']:.2f} llm={r['w_llm']:.2f} -> "
              f"mean={r['mean_rank']} r@20={r['recall@20']} r@100={r['recall@100']}")
    print("\n=== two-stage (pop top-K -> rerank) ===")
    for r in twostage:
        print(f"  K={r['K']:<5} rerank={r['rerank']:<4} -> mean={r['mean_rank']:<6} "
              f"r@20={r['recall@20']} r@100={r['recall@100']}")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
