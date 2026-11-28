"""V5 pick1 game-theory rule search (user's 2026-11-25 explanation).

Test each NEW pick1 component one-at-a-time on TOP OF the D3 baseline (which
handles ban2), via leave-one-series-out.  Report overall + per-stage top3.
EXPLORATORY; multiple comparisons; no claim.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from research.v5.frozen_a05 import FrozenA05
from research.v5.pick1_game_theory import NEW_PICK1, Pick1GameTheory
from research.v5.rebuild_all_series import rebuild_all
from research.v5.rule_variants import RulePriorV

REPORT = Path("reports/v5_pick1_search.md")
RNG = np.random.default_rng(42)
MUS = (0.0, 0.5, 1.0, 2.0)


def stg(step): return "ban1" if step<=3 else ("pick1" if step<=9 else ("ban2" if step<=15 else "pick2"))


def main():
    tasks = rebuild_all()
    a05 = FrozenA05()
    hero_ids = tasks[0].state.hero_table.hero_ids
    d3 = RulePriorV(hero_ids, {"combo_mode": "partner+role"})
    gt = Pick1GameTheory(hero_ids)
    base = [d3.priors(t) for t in tasks]
    comp = {c: [gt.component(t, c) for t in tasks] for c in NEW_PICK1}
    rows = [{"series": t.series_id, "step": int(t.hand_index),
             "label": int(t.expert_index), "mask": np.asarray(t.legal_mask, dtype=bool),
             "z": a05.raw_logits(t)} for t in tasks]
    series = sorted(set(r["series"] for r in rows))

    def topk(rs, rule, mu, sub=None):
        hit = n = 0
        for r, ru in zip(rs, rule):
            if sub and stg(r["step"]) not in sub: continue
            z = np.where(r["mask"], r["z"] + mu * ru, -np.inf)
            o = [int(i) for i in np.argsort(-z) if r["mask"][i]]
            hit += int(r["label"] in o[:3]); n += 1
        return hit / n if n else 0.0

    def eval_rule(rule):
        out = {k: [] for k in ["overall","pick1","ban2","ban1","pick2"]}
        for held in series:
            tr = [i for i, r in enumerate(rows) if r["series"] != held]
            te = [i for i, r in enumerate(rows) if r["series"] == held]
            bmu, best = 0.0, -1.0
            for m in MUS:
                s = topk([rows[i] for i in tr], [rule[i] for i in tr], m)
                if s > best: best, bmu = s, m
            for key, sub in [("overall",None),("pick1",{"pick1"}),("ban2",{"ban2"}),
                             ("ban1",{"ban1"}),("pick2",{"pick2"})]:
                out[key].append(topk([rows[i] for i in te], [rule[i] for i in te], bmu, sub))
        return {k: float(np.mean(v)) for k, v in out.items()}

    results = {"D3_baseline": eval_rule(base)}
    print(f"{'component':22s} {'overall':>8s} {'pick1':>8s} {'ban2':>8s}")
    b = results["D3_baseline"]
    print(f"{'D3_baseline':22s} {b['overall']:8.3f} {b['pick1']:8.3f} {b['ban2']:8.3f}")
    for c in NEW_PICK1:
        best = None
        for w in (-1.0, 0.5, 1.0, 2.0):
            combo = [base[i] + w * comp[c][i] for i in range(len(rows))]
            perf = eval_rule(combo)
            if best is None or perf["overall"] > best[1]["overall"]:
                best = (w, perf)
        w, perf = best
        results[c] = {**perf, "best_w": w}
        print(f"{c:22s} {perf['overall']:8.3f} {perf['pick1']:8.3f} {perf['ban2']:8.3f}  (w={w})")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({
        "scope": "EXPLORATORY pick1 game-theory rule search; leave-one-series; NOT blind test",
        "baseline": "D3 (ban2 rule)",
        "results": results,
        "verdict": "components improving pick1 AND overall are candidates; exploratory",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", REPORT)


if __name__ == "__main__":
    main()
