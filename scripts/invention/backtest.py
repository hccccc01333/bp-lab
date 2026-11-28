"""Invention backtest: could mechanism synergy flag a combo BEFORE it appeared?

For every "invention event" (first-ever KPL co-appearance of a hero pair,
after both heroes were established, followed by multi-team adoption), we rank
all *unseen* pairs among the pilot heroes using only information available
before that date. A useful mechanism score should rank the eventual invention
near the top; popularity/frequency is the baseline to beat.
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
from affordance import CAP_CSV, OUT, load_extracted, pair_synergy, rule_requires  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
GAMES = ROOT / "data/processed/games.parquet"
HEROES = ROOT / "data/processed/heroes.parquet"
REPORT = ROOT / "reports/invention_backtest.json"


def load_games() -> tuple[pd.DataFrame, dict[int, str]]:
    g = pd.read_parquet(GAMES)
    g["d"] = pd.to_datetime(g["date"])
    g = g.sort_values("d").reset_index(drop=True)
    h = pd.read_parquet(HEROES).drop_duplicates("hero_id")
    return g, dict(zip(h.hero_id, h.hero_name))


def build_history(g: pd.DataFrame):
    pair_first: dict[tuple[int, int], pd.Timestamp] = {}
    hero_first: dict[int, pd.Timestamp] = {}
    pair_teams: dict[tuple[int, int], list[tuple[pd.Timestamp, object]]] = defaultdict(list)
    hero_dates: dict[int, list[pd.Timestamp]] = defaultdict(list)
    for row in g.itertuples(index=False):
        for side in ("picks_blue", "picks_red"):
            hs = list(getattr(row, side))
            team = row.blue_team if side == "picks_blue" else row.red_team
            for x in hs:
                if x not in hero_first:
                    hero_first[x] = row.d
                hero_dates[x].append(row.d)
            for a, b in itertools.combinations(sorted(hs), 2):
                p = (a, b)
                if p not in pair_first:
                    pair_first[p] = row.d
                pair_teams[p].append((row.d, team))
    return pair_first, hero_first, pair_teams, hero_dates


def find_events(g, pair_first, hero_first, pair_teams, *, min_lag=120, min_teams=4,
                min_games=8, window=180) -> list[dict]:
    events = []
    for p, t0 in pair_first.items():
        if t0 < pd.Timestamp("2023-01-01"):
            continue
        lag = (t0 - max(hero_first[p[0]], hero_first[p[1]])).days
        if lag < min_lag:
            continue
        w = [z for z in pair_teams[p] if z[0] <= t0 + pd.Timedelta(days=window)]
        teams = len(set(z[1] for z in w))
        if len(w) < min_games or teams < min_teams:
            continue
        events.append({"pair": (int(p[0]), int(p[1])), "t0": t0,
                       "lag": int(lag), "games": len(w), "teams": int(teams)})
    return sorted(events, key=lambda e: e["t0"])


def kb_provides() -> dict[int, dict]:
    df = pd.read_csv(CAP_CSV, encoding="utf-8-sig")
    caps = [c for c in df.columns if c not in ("hero_id", "hero_name", "default_role", "default_style")]
    out = {}
    for row in df.itertuples(index=False):
        provides = {c: float(getattr(row, c)) for c in caps if getattr(row, c) >= 0.5}
        out[int(row.hero_id)] = {"hero_id": int(row.hero_id), "hero_name": row.hero_name,
                                 "provides": provides, "requires": [], "vulnerable_to": []}
    return out


def pilot_heroes(events, n=24, forced=(175, 106, 519, 525)) -> list[int]:
    cnt: dict[int, int] = defaultdict(int)
    for e in events:
        for h in e["pair"]:
            cnt[h] += 1
    ranked = sorted(cnt, key=lambda h: -cnt[h])
    chosen = list(forced) + [h for h in ranked if h not in forced]
    return chosen[:n]


def evaluate(events, pair_first, hero_first, hero_dates, pilot,
             llm: dict[int, dict], kb: dict[int, dict], names: dict[int, str]):
    ts = {h: pd.Timestamp(hero_first[h]) for h in pilot if h in hero_first}
    results = []
    for ev in events:
        p = ev["pair"]
        if p[0] not in llm or p[1] not in llm:
            continue
        T = ev["t0"]
        established = [h for h in pilot if h in ts and ts[h] <= T - pd.Timedelta(days=1)]
        unseen = [(a, b) for a, b in itertools.combinations(sorted(established), 2)
                  if (a, b) not in pair_first or pair_first[(a, b)] >= T]
        if p not in unseen:
            continue
        # scores
        llm_scores = {q: pair_synergy(llm[q[0]], llm[q[1]]) for q in unseen}
        kb_scores = {q: pair_synergy(kb[q[0]], kb[q[1]], use_llm_requires=False) for q in unseen}
        # popularity baseline: min appearances in the 90d before T (avoids one-star domination)
        freq = {}
        for h in established:
            freq[h] = sum(1 for d in hero_dates[h] if T - pd.Timedelta(days=90) <= d < T)
        pop_scores = {q: min(freq[q[0]], freq[q[1]]) for q in unseen}

        row = {"pair": [int(p[0]), int(p[1])],
               "name": f"{names.get(p[0])}+{names.get(p[1])}",
               "date": str(T.date()), "teams": ev["teams"], "n_cand": len(unseen)}
        for label, scores in (("llm", llm_scores), ("kb", kb_scores), ("pop", pop_scores)):
            ordered = sorted(unseen, key=lambda q: (-scores[q], q))
            rank = ordered.index(p) + 1
            row[f"{label}_rank"] = rank
            row[f"{label}_pct"] = 1.0 - (rank - 1) / max(1, len(unseen) - 1)
            row[f"{label}_score"] = round(scores[p], 3)
        results.append(row)
    return results


def summarize(results, key: str) -> dict:
    n = len(results)
    if not n:
        return {}
    ranks = sorted(r[f"{key}_rank"] for r in results)
    return {
        "n": n,
        "mean_rank": round(sum(ranks) / n, 1),
        "median_rank": ranks[n // 2],
        "recall@1": round(sum(r[f"{key}_rank"] <= 1 for r in results) / n, 3),
        "recall@5": round(sum(r[f"{key}_rank"] <= 5 for r in results) / n, 3),
        "recall@10": round(sum(r[f"{key}_rank"] <= 10 for r in results) / n, 3),
        "recall@20": round(sum(r[f"{key}_rank"] <= 20 for r in results) / n, 3),
        "mean_pct": round(sum(r[f"{key}_pct"] for r in results) / n, 3),
        "mean_n_cand": round(sum(r["n_cand"] for r in results) / n, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=int, default=24)
    ap.add_argument("--out", type=Path, default=REPORT)
    args = ap.parse_args()

    g, names = load_games()
    pair_first, hero_first, pair_teams, hero_dates = build_history(g)
    events = find_events(g, pair_first, hero_first, pair_teams)
    pilot = pilot_heroes(events, n=args.pilot)
    print(f"[backtest] {len(events)} invention events; pilot={len(pilot)} heroes", flush=True)
    print("  pilot:", ", ".join(f"{names.get(h)}({h})" for h in pilot), flush=True)

    llm = load_extracted()
    kb = kb_provides()
    missing = [h for h in pilot if h not in llm]
    if missing:
        print(f"[backtest] WARNING: {len(missing)} pilot heroes lack LLM affordance: {missing}", flush=True)
    results = evaluate(events, pair_first, hero_first, hero_dates, pilot, llm, kb, names)

    report = {
        "method": "mechanism affordance complementarity vs popularity, ranking unseen pairs at t0-1",
        "events_total": len(events), "pilot": [names.get(h) for h in pilot],
        "n_evaluated": len(results),
        "summary": {k: summarize(results, k) for k in ("llm", "kb", "pop")},
        "chance_baseline": {
            "mean_rank": round(sum(r["n_cand"] + 1 for r in results) / max(1, len(results)) / 2, 1),
            "recall@5": round(5 / (sum(r["n_cand"] for r in results) / max(1, len(results))), 3),
        },
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2), flush=True)
    print("chance:", report["chance_baseline"], flush=True)
    for r in results:
        if r["name"] == "小乔+钟馗":
            print("CASE 小乔+钟馗:", json.dumps(r, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
