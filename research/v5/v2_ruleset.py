"""V5 v2 unified rule set: combine the ROBUST rules found so far.

Two rules survived leave-one-series + bootstrap:
  - D3 (ban2): combo partner widening (partner+same-role strong)
  - hide_core_early (pick1): red hides jungle/core in first 3 floors, reveals at counter
Plus soft lane_swap (direction right, not sig) as an optional add-on.

v2 = D3 + hide_core_early.  v2+swap = v2 + soft lane_swap.
Evaluate on 880 hands (8 series), compare raw A05 / v0 / v2 / v2+swap, per-stage
and overall.  Cluster bootstrap by series.  EXPLORATORY, no claim.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from research.v5.frozen_a05 import FrozenA05
from research.v5.pick1_game_theory import Pick1GameTheory
from research.v5.rebuild_all_series import rebuild_all
from research.v5.rule_variants import RulePriorV

REPORT = Path("reports/v5_v2_ruleset.md")
RNG = np.random.default_rng(42)


def stg(s): return "ban1" if s<=3 else ("pick1" if s<=9 else ("ban2" if s<=15 else "pick2"))


def main():
    tasks = rebuild_all()
    a05 = FrozenA05()
    hid = tasks[0].state.hero_table.hero_ids
    d3 = RulePriorV(hid, {"combo_mode": "partner+role"})
    gt = Pick1GameTheory(hid)
    d3r = [d3.priors(t) for t in tasks]
    hide = [gt.component(t, "hide_core_early") for t in tasks]
    swap = [gt.component(t, "lane_swap") for t in tasks]

    rulesets = {
        "raw": [np.zeros_like(x) for x in d3r],
        "v0": [RulePriorV(hid, {}).priors(t) for t in tasks],
        "v2": [d3r[i] + 2.0*hide[i] for i in range(len(tasks))],
        "v2+swap": [d3r[i] + 2.0*hide[i] + 1.0*swap[i] for i in range(len(tasks))],
    }
    rows = [{"series": t.series_id, "step": int(t.hand_index),
             "label": int(t.expert_index), "mask": np.asarray(t.legal_mask, dtype=bool),
             "z": a05.raw_logits(t)} for t in tasks]
    series = sorted(set(r["series"] for r in rows))

    def topk(r, rule, sub=None):
        s = stg(r["step"])
        if sub and s not in sub: return None
        z = np.where(r["mask"], r["z"] + rule, -np.inf)
        o = [int(i) for i in np.argsort(-z) if r["mask"][i]]
        return int(r["label"] in o[:3])

    perf = {}
    for name, rule in rulesets.items():
        # choose mu on train series (leave-one-out), eval on held-out
        stage_hits = {k: [0,0] for k in ["ban1","pick1","ban2","pick2","overall"]}
        for held in series:
            tr = [i for i,r in enumerate(rows) if r["series"]==held]
            trn = [i for i,r in enumerate(rows) if r["series"]!=held]
            best_mu, best = 0.0, -1.0
            for m in (0.0,0.5,1.0,2.0):
                s = sum(topk(rows[i], rule[i]) for i in trn)/len(trn)
                if s>best: best,best_mu=s,m
            for i in tr:
                h = topk(rows[i], rule[i])
                s = stg(rows[i]["step"])
                stage_hits[s][0]+=1; stage_hits[s][1]+=h
                stage_hits["overall"][0]+=1; stage_hits["overall"][1]+=h
        perf[name] = {k: round(v[1]/v[0],4) for k,v in stage_hits.items()}
        print(name, perf[name])

    # bootstrap v2 vs raw overall
    dif = []
    for _ in range(3000):
        pick = set(RNG.choice(series, size=len(series), replace=True))
        idx = [i for i,r in enumerate(rows) if r["series"] in pick]
        d = np.mean([topk(rows[i], rulesets["v2+swap"][i]) - topk(rows[i], rulesets["raw"][i]) for i in idx])
        dif.append(d)
    dif = np.array(dif); lo, hi = np.percentile(dif,[2.5,97.5])
    print(f"v2+swap - raw overall bootstrap: mean={dif.mean():+.4f} CI[{lo:+.4f},{hi:+.4f}]")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({
        "scope": "EXPLORATORY v2 unified ruleset; eval 11-01..11-08; NOT blind test",
        "perf": perf,
        "v2plusswap_minus_raw_bootstrap": {"mean": float(dif.mean()),"ci_low":float(lo),"ci_high":float(hi)},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", REPORT)


if __name__ == "__main__":
    main()
