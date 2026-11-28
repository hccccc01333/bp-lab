"""Time-split validation of signal fusion weights.

Tune fusion weights on the EARLY 12 invention events, test on the LATE 9 events.
This is the honest test of whether the combined-signal gain generalizes or was
overfit to the same 21 events.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from affordance import load_extracted  # noqa: E402
from backtest import build_history, kb_provides, load_games  # noqa: E402
from backtest_lift import compute_lift_events  # noqa: E402
from combine_signals import build_event_candidates, rank_of, stats  # noqa: E402

REPORT = Path(__file__).resolve().parents[2] / "reports/invention_combined_holdout.json"
SPLIT = 12  # first 12 events = train, rest = test


def fused_ranks(evs, wp, wk, wl):
    out = []
    for e in evs:
        fused = {q: wp * e["pct"]["pop"][q] + wk * e["pct"]["kb"][q]
                 + wl * e["pct"]["llm"][q] for q in e["unseen"]}
        out.append(rank_of(e, fused, e["pair"])[0])
    return out


def main():
    g, names = load_games()
    pf, hf, pt, hd = build_history(g)
    events = compute_lift_events(g, pf, hf, pt, min_lift=3.0, min_games=5)
    kb, llm = kb_provides(), load_extracted()
    pool = sorted(set(kb) & set(llm))
    evs = build_event_candidates(events, pf, hf, hd, pool, kb, llm, names)

    train, test = evs[:SPLIT], evs[SPLIT:]
    print(f"[holdout] {len(evs)} events -> train {len(train)} "
          f"({train[0]['date']}..{train[-1]['date']}) / "
          f"test {len(test)} ({test[0]['date']}..{test[-1]['date']})", flush=True)

    report: dict = {"n_train": len(train), "n_test": len(test),
                    "train_range": [train[0]["date"], train[-1]["date"]],
                    "test_range": [test[0]["date"], test[-1]["date"]]}

    # baseline on both splits
    for key in ("pop", "kb", "llm"):
        report[f"train_alone_{key}"] = stats([rank_of(e, e["pct"][key], e["pair"])[0] for e in train])
        report[f"test_alone_{key}"] = stats([rank_of(e, e["pct"][key], e["pair"])[0] for e in test])

    # grid search on TRAIN only
    grid = []
    for wp in (0.0, 0.34, 0.5, 0.66, 0.8, 1.0):
        for wk in (0.0, 0.25, 0.5):
            for wl in (0.0, 0.25, 0.5):
                if abs(wp + wk + wl - 1.0) > 1e-6:
                    continue
                tr = stats(fused_ranks(train, wp, wk, wl))
                te = stats(fused_ranks(test, wp, wk, wl))
                grid.append({"w_pop": wp, "w_kb": wk, "w_llm": wl,
                             "train": tr, "test": te})
    # pick best by TRAIN mean_rank, tie-break by train recall@100
    grid.sort(key=lambda x: (x["train"]["mean_rank"], -x["train"]["recall@100"]))
    best = grid[0]
    report["best_by_train"] = best
    report["grid"] = grid

    print("\n=== baselines ===")
    for k in ("pop", "kb", "llm"):
        print(f"  {k}: TRAIN {report[f'train_alone_{k}']['mean_rank']} -> "
              f"TEST {report[f'test_alone_{k}']['mean_rank']}")
    print("\n=== top-8 by TRAIN ===")
    for r in grid[:8]:
        print(f"  pop={r['w_pop']:.2f} kb={r['w_kb']:.2f} llm={r['w_llm']:.2f} | "
              f"TRAIN mean={r['train']['mean_rank']:<6} r@100={r['train']['recall@100']} | "
              f"TEST mean={r['test']['mean_rank']:<6} r@20={r['test']['recall@20']} r@100={r['test']['recall@100']}")

    # is the chosen weight better than pop-only on TEST?
    pop_test = report["test_alone_pop"]
    delta = pop_test["mean_rank"] - best["test"]["mean_rank"]
    print(f"\nbest-by-train vs pop-only on TEST: mean_rank delta={delta:+.1f} "
          f"(positive = fusion better)", flush=True)
    report["test_delta_vs_pop"] = round(delta, 1)

    with REPORT.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"wrote {REPORT}", flush=True)


if __name__ == "__main__":
    main()
