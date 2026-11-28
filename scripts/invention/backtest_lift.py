"""Refined invention backtest with lift-based event labels.

Problem with backtest.py: "first co-appearance" events are dominated by pairs of
popular heroes that finally co-occurred by base rate (e.g. 赵云+敖隐). Those are
not strategic inventions.

Here an invention must show CO-SELECTION LIFT: within 180d after first appearance,
the pair is picked together far more often than marginal appearance rates predict.
That is the signature of a deliberate system, not incidental co-occurrence.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from affordance import load_extracted, pair_synergy  # noqa: E402
from backtest import (REPORT, build_history, kb_provides, load_games,
                      pilot_heroes, summarize)  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "reports/invention_backtest_lift.json"


def game_hero_sets(g: pd.DataFrame):
    return [(row.d, (tuple(row.picks_blue), tuple(row.picks_red)),
             (row.blue_team, row.red_team)) for row in g.itertuples(index=False)]


def compute_lift_events(g: pd.DataFrame, pair_first, hero_first, pair_teams,
                        *, min_lag=120, window=180, min_games=5, min_teams=3,
                        min_lift=3.0):
    games = game_hero_sets(g)
    events = []
    for p, t0 in pair_first.items():
        if t0 < pd.Timestamp("2023-01-01"):
            continue
        lag = (t0 - max(hero_first[p[0]], hero_first[p[1]])).days
        if lag < min_lag:
            continue
        end = t0 + pd.Timedelta(days=window)
        w = [z for z in pair_teams[p] if z[0] <= end]
        if len(w) < min_games or len(set(z[1] for z in w)) < min_teams:
            continue
        # expected co-appearances under independence, in the same window
        window_games = [d for d, _, _ in games if t0 <= d <= end]
        if not window_games:
            continue
        n = len(window_games)
        c_a = sum(1 for d, sets, _ in games if t0 <= d <= end and p[0] in sets[0] + sets[1])
        c_b = sum(1 for d, sets, _ in games if t0 <= d <= end and p[1] in sets[0] + sets[1])
        pa, pb = c_a / n, c_b / n
        # given both heroes appear (10 slots/game), P(same team) = 4/9
        expected = pa * pb * n * (4.0 / 9.0)
        lift = len(w) / max(0.5, expected)
        if lift < min_lift:
            continue
        events.append({"pair": (int(p[0]), int(p[1])), "t0": t0, "lag": int(lag),
                       "games": len(w), "teams": len(set(z[1] for z in w)),
                       "expected": round(expected, 2), "lift": round(lift, 2)})
    return sorted(events, key=lambda e: e["t0"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=int, default=26)
    ap.add_argument("--min-lift", type=float, default=3.0)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    g, names = load_games()
    pair_first, hero_first, pair_teams, hero_dates = build_history(g)
    events = compute_lift_events(g, pair_first, hero_first, pair_teams, min_lift=args.min_lift)
    print(f"[lift] {len(events)} lift-based invention events (min_lift={args.min_lift})", flush=True)

    pilot = pilot_heroes(events, n=args.pilot)
    print("  pilot:", ", ".join(f"{names.get(h)}({h})" for h in pilot), flush=True)
    llm, kb = load_extracted(), kb_provides()
    missing = [h for h in pilot if h not in llm]
    if missing:
        print(f"  WARNING {len(missing)} missing LLM affordance: {missing}", flush=True)

    from backtest import evaluate
    results = evaluate(events, pair_first, hero_first, hero_dates, pilot, llm, kb, names)
    summary = {k: summarize(results, k) for k in ("llm", "kb", "pop")}
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("chance:", {
        "mean_rank": round(sum(r["n_cand"] + 1 for r in results) / max(1, len(results)) / 2, 1),
        "recall@5": round(5 / (sum(r["n_cand"] for r in results) / max(1, len(results))), 3)}, flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "method": "lift-based invention events; mechanism score ranks unseen pairs at t0",
        "min_lift": args.min_lift, "events_total": len(events),
        "pilot": [names.get(h) for h in pilot], "n_evaluated": len(results),
        "summary": summary,
        "top_events": [{**e, "t0": str(e["t0"].date())}
                       for e in sorted(events, key=lambda e: -e["lift"])[:40]],
        "results": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in results:
        if "钟馗" in r["name"] or "云缨" in r["name"]:
            print("CASE", r["name"], r["date"], "llm", r["llm_rank"], "kb", r["kb_rank"], "pop", r["pop_rank"], "of", r["n_cand"], flush=True)


if __name__ == "__main__":
    main()
