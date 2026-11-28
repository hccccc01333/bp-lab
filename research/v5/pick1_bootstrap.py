"""Bootstrap CI for pick1 game-theory rules (hide_core_early / lane_swap)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from research.v5.frozen_a05 import FrozenA05
from research.v5.pick1_game_theory import Pick1GameTheory
from research.v5.rebuild_all_series import rebuild_all
from research.v5.rule_variants import RulePriorV

REPORT = Path("reports/v5_pick1_bootstrap.md")
RNG = np.random.default_rng(42)


def main():
    tasks = rebuild_all()
    a05 = FrozenA05()
    hid = tasks[0].state.hero_table.hero_ids
    d3 = RulePriorV(hid, {"combo_mode": "partner+role"})
    gt = Pick1GameTheory(hid)
    base = [d3.priors(t) for t in tasks]
    rules = {
        "hide_core_early": [base[i] + 2.0*gt.component(t,"hide_core_early") for i,t in enumerate(tasks)],
        "lane_swap": [base[i] + 1.0*gt.component(t,"lane_swap") for i,t in enumerate(tasks)],
    }
    rows = [{"series": t.series_id, "step": int(t.hand_index),
             "label": int(t.expert_index), "mask": np.asarray(t.legal_mask, dtype=bool),
             "z": a05.raw_logits(t)} for t in tasks]
    series = sorted(set(r["series"] for r in rows))

    def hit3(r, rule):
        z = np.where(r["mask"], r["z"] + rule, -np.inf)
        o = [int(i) for i in np.argsort(-z) if r["mask"][i]]
        return int(r["label"] in o[:3])

    out = {}
    for name, rule in rules.items():
        # per-series bootstrap on pick1 (step4-9)
        dif = []
        for _ in range(3000):
            pick = set(RNG.choice(series, size=len(series), replace=True))
            idx = [i for i, r in enumerate(rows) if r["series"] in pick and 4 <= r["step"] <= 9]
            if not idx: continue
            d = np.mean([hit3(rows[i], rule[i]) - hit3(rows[i], base[i]) for i in idx])
            dif.append(d)
        dif = np.array(dif); lo, hi = np.percentile(dif, [2.5, 97.5])
        out[name] = {"mean": float(dif.mean()), "ci_low": float(lo), "ci_high": float(hi)}
        print(f"{name}: pick1 delta mean={dif.mean():+.4f} CI[{lo:+.4f},{hi:+.4f}]")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({
        "scope": "EXPLORATORY bootstrap by series; pick1 step4-9; NOT blind test",
        "vs": "D3 baseline",
        "results": out,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", REPORT)


if __name__ == "__main__":
    main()
