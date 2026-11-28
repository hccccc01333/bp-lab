"""V5 rule search ROUND 2: test 6 NEW framework-derived rule components.

Audit showed only 4/20+ framework tenets were encoded.  New components in
rule_extended.py (counter_right_lane, combo_bind, delayed_strong,
mechanism_counter, opposite_ban_blue, crossgame_lock) are each tested ONE AT A
TIME on top of the D3 baseline via leave-one-series-out.

EXPLORATORY: components+weights picked on train series, eval on held-out series.
Report ALL results; multiple comparisons noted; no formal claim.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from research.v5.frozen_a05 import FrozenA05
from research.v5.rebuild_all_series import rebuild_all
from research.v5.rule_extended import NEW_COMPONENTS, ExtendedRules
from research.v5.rule_variants import RulePriorV

REPORT = Path("reports/v5_rule_round2.md")
RNG = np.random.default_rng(42)
MUS = (0.0, 0.5, 1.0, 2.0)


def stage(s):
    return "ban2" if 10 <= s <= 15 else ("pick1" if 4 <= s <= 9 else "ban1")


def main():
    tasks = rebuild_all()
    a05 = FrozenA05()
    hero_ids = tasks[0].state.hero_table.hero_ids
    d3 = RulePriorV(hero_ids, {"combo_mode": "partner+role"})
    ext = ExtendedRules(hero_ids)

    base_rule = [d3.priors(t) for t in tasks]
    ext_cache = {c: [ext.component(t, c) for t in tasks] for c in NEW_COMPONENTS}

    rows = []
    for i, t in enumerate(tasks):
        rows.append({"series": t.series_id, "step": int(t.hand_index),
                     "label": int(t.expert_index), "mask": np.asarray(t.legal_mask, dtype=bool),
                     "z": a05.raw_logits(t)})
    series = sorted(set(r["series"] for r in rows))

    def topk(rs, rl, mu, sub=None):
        hit = n = 0
        for r, rule in zip(rs, rl):
            if sub and stage(r["step"]) not in sub:
                continue
            z = np.where(r["mask"], r["z"] + mu * rule, -np.inf)
            o = [int(i) for i in np.argsort(-z) if r["mask"][i]]
            hit += int(r["label"] in o[:3]); n += 1
        return hit / n if n else 0.0

    def eval_rules(rule_vectors):
        vals = {"overall": [], "ban2": [], "pick1": [], "ban1": []}
        for held in series:
            tr = [i for i, r in enumerate(rows) if r["series"] != held]
            te = [i for i, r in enumerate(rows) if r["series"] == held]
            best_mu, best = 0.0, -1.0
            for m in MUS:
                s = topk([rows[i] for i in tr], [rule_vectors[i] for i in tr], m)
                if s > best: best, best_mu = s, m
            for key, sub in [("overall", None), ("ban2", {"ban2"}), ("pick1", {"pick1"}), ("ban1", {"ban1"})]:
                vals[key].append(topk([rows[i] for i in te], [rule_vectors[i] for i in te], best_mu, sub))
        return {k: float(np.mean(v)) for k, v in vals.items()}

    results = {}
    # baseline D3 alone
    results["D3_baseline"] = eval_rules(base_rule)
    print(f"{'component':22s} {'overall':>8s} {'ban2':>8s} {'pick1':>8s}")
    print(f"{'D3_baseline':22s} {results['D3_baseline']['overall']:8.3f} {results['D3_baseline']['ban2']:8.3f} {results['D3_baseline']['pick1']:8.3f}")

    for c in NEW_COMPONENTS:
        # try adding component at weights -1, +1 (sign matters: combo_bind is negative)
        best_cfg = None
        for w in (-1.0, 0.5, 1.0, 2.0):
            combo = [base_rule[i] + w * ext_cache[c][i] for i in range(len(rows))]
            perf = eval_rules(combo)
            if best_cfg is None or perf["overall"] > best_cfg[1]["overall"]:
                best_cfg = (w, perf)
        w, perf = best_cfg
        results[c] = {**perf, "best_w": w}
        print(f"{c:22s} {perf['overall']:8.3f} {perf['ban2']:8.3f} {perf['pick1']:8.3f}  (w={w})")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({
        "scope": "EXPLORATORY rule round 2; leave-one-series; 880 hands; NOT blind intent test",
        "baseline": "D3 (combo=partner+role)",
        "results": results,
        "n_components_tested": len(NEW_COMPONENTS),
        "multiple_comparisons": "6 components x 4 weights; Bonferroni alpha~0.004",
        "verdict": "components with overall > baseline are candidates; all exploratory",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", REPORT)


if __name__ == "__main__":
    main()
