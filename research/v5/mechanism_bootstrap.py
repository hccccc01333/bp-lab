"""Cluster bootstrap CI for mechanism_counter (round 2's best new rule)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from research.v5.frozen_a05 import FrozenA05
from research.v5.rebuild_all_series import rebuild_all
from research.v5.rule_extended import ExtendedRules
from research.v5.rule_variants import RulePriorV

REPORT = Path("reports/v5_mechanism_bootstrap.md")
RNG = np.random.default_rng(42)


def stage(s):
    return "ban2" if 10 <= s <= 15 else ("pick1" if 4 <= s <= 9 else "ban1")


def main():
    tasks = rebuild_all()
    a05 = FrozenA05()
    hero_ids = tasks[0].state.hero_table.hero_ids
    d3 = RulePriorV(hero_ids, {"combo_mode": "partner+role"})
    ext = ExtendedRules(hero_ids)
    base = [d3.priors(t) for t in tasks]
    mech = [ext.component(t, "mechanism_counter") for t in tasks]
    rows = [{"series": t.series_id, "step": int(t.hand_index),
             "label": int(t.expert_index), "mask": np.asarray(t.legal_mask, dtype=bool),
             "z": a05.raw_logits(t)} for t in tasks]
    series = sorted(set(r["series"] for r in rows))

    def topk(rs, rl, mu, w, sub=None):
        hit = n = 0
        for r, b, m in zip(rs, rl[0], rl[1]):
            if sub and stage(r["step"]) not in sub:
                continue
            z = np.where(r["mask"], r["z"] + mu * (b + w * m), -np.inf)
            o = [int(i) for i in np.argsort(-z) if r["mask"][i]]
            hit += int(r["label"] in o[:3]); n += 1
        return hit / n if n else 0.0

    # mu=0.5, w=0.5 chosen on train in round2; bootstrap overall + ban2
    for sub, name in [(None, "overall"), ({"ban2"}, "ban2")]:
        dif = []
        for _ in range(3000):
            pick = set(RNG.choice(series, size=len(series), replace=True))
            rs = [i for i, r in enumerate(rows) if r["series"] in pick]
            d = topk([rows[i] for i in rs], (base, mech), 0.5, 0.5, sub) - \
                topk([rows[i] for i in rs], (base, mech), 0.5, 0.0, sub)
            dif.append(d)
        dif = np.array(dif); lo, hi = np.percentile(dif, [2.5, 97.5])
        print(f"{name}: mean={dif.mean():+.4f} CI[{lo:+.4f},{hi:+.4f}]")
        if name == "overall": ov = (float(dif.mean()), float(lo), float(hi))
        else: b2 = (float(dif.mean()), float(lo), float(hi))

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({
        "scope": "EXPLORATORY cluster bootstrap by series; not blind test",
        "component": "mechanism_counter (海月->张飞/夏洛特/太乙)",
        "mu": 0.5, "w": 0.5,
        "overall_delta": {"mean": ov[0], "ci_low": ov[1], "ci_high": ov[2]},
        "ban2_delta": {"mean": b2[0], "ci_low": b2[1], "ci_high": b2[2]},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", REPORT)


if __name__ == "__main__":
    main()
