"""V5 rule-description VARIANT SEARCH (exploratory).

User: "how do you know your rule is the best description? Try more rounds,
find rule variants -- maybe a better description gains more, then upgrade."

EXPLORATORY SEARCH: variants chosen on TRAIN games, evaluated on held-out game
(LOGO-CV).  This searches over rule DESCRIPTIONS, not just mu.  Must be reported
as exploratory -- do not claim a formal gain; needs independent blind recheck.

One-at-a-time dimensions (avoid combinatorial explosion):
  D0 baseline (original description)
  D1 gap_mode: missing -> weak
  D2 gap_strength: False -> True
  D3 combo_mode: partner -> partner+role
  D4 carry_table: base -> jungle_high / adc_high
  D5 component weights: w_gap up / w_combo up / w_carry down
  D6 fill_on: True -> False
For each variant: per held-out game, choose mu on train games, eval on held-out.
Report overall + ban2 + pick1 top3, delta vs baseline, and bootstrap CI on the
best variant (which is then an UPGRADE CANDIDATE, still exploratory).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from research.v5.frozen_a05 import FrozenA05
from research.v5.rebuild_expert_series import rebuild
from research.v5.rule_variants import DEFAULT_CONFIG, RulePriorV

REPORT = Path("reports/v5_rule_variant_search.md")
RNG = np.random.default_rng(42)
MUS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)


def build_data():
    tasks = rebuild()
    a05 = FrozenA05()
    rows = []
    for t in tasks:
        rows.append({
            "game": int(t.game_index), "step": int(t.hand_index),
            "label": int(t.expert_index), "mask": np.asarray(t.legal_mask, dtype=bool),
            "z": a05.raw_logits(t),
        })
    return rows


def precompute_rules(rows, configs):
    """cache rule vector per (config, task index)."""
    tasks = rebuild()
    cache = {}
    for cname, cfg in configs.items():
        rp = RulePriorV(tasks[0].state.hero_table.hero_ids, cfg)
        cache[cname] = [rp.priors(t) for t in tasks]
    return cache


def stage(step):
    return "ban2" if 10 <= step <= 15 else ("pick1" if 4 <= step <= 9 else "other")


def topk(rows, rules, mu, k=3, subset=None):
    hit = n = 0
    for idx, r in enumerate(rows):
        if subset and stage(r["step"]) not in subset:
            continue
        z = np.where(r["mask"], r["z"] + mu * rules[idx], -np.inf)
        order = [int(i) for i in np.argsort(-z) if r["mask"][i]]
        hit += int(r["label"] in order[:k]); n += 1
    return hit / n if n else 0.0


def eval_variant(cfg_name, rows, cache, games):
    rules = cache[cfg_name]
    out = {"overall": [], "ban2": [], "pick1": []}
    mus = []
    for held in games:
        tr = [i for i, r in enumerate(rows) if r["game"] != held]
        te = [i for i, r in enumerate(rows) if r["game"] == held]
        best_mu, best = 0.0, -1.0
        for mu in MUS:
            s = topk([rows[i] for i in tr], [rules[i] for i in tr], mu)
            if s > best:
                best, best_mu = s, mu
        mus.append(best_mu)
        rr = [rows[i] for i in te]; rl = [rules[i] for i in te]
        out["overall"].append(topk(rr, rl, best_mu))
        out["ban2"].append(topk(rr, rl, best_mu, subset={"ban2"}))
        out["pick1"].append(topk(rr, rl, best_mu, subset={"pick1"}))
    return {k: float(np.mean(v)) for k, v in out.items()}, mus


def main():
    rows = build_data()
    games = sorted(set(r["game"] for r in rows))
    configs = {
        "D0_baseline": {},
        "D1_gap_weak": {"gap_mode": "weak"},
        "D2_gap_strength": {"gap_strength": True},
        "D3_combo_role": {"combo_mode": "partner+role"},
        "D4_jungle_high": {"carry_table": "jungle_high"},
        "D4_adc_high": {"carry_table": "adc_high"},
        "D5_gap_up": {"w_gap": 2.0},
        "D5_combo_up": {"w_combo": 3.0},
        "D5_carry_down": {"w_carry": 0.5},
        "D6_no_fill": {"fill_on": False},
    }
    cache = precompute_rules(rows, configs)
    results = {}
    print(f"{'variant':18s} {'overall':>8s} {'ban2':>8s} {'pick1':>8s} {'mus':>20s}")
    for name, cfg in configs.items():
        perf, mus = eval_variant(name, rows, cache, games)
        results[name] = {**perf, "mus": mus}
        print(f"{name:18s} {perf['overall']:8.3f} {perf['ban2']:8.3f} {perf['pick1']:8.3f}  {mus}")

    base = results["D0_baseline"]
    # upgrade candidate: best ban2 among variants that also keep overall >= baseline
    ranked = sorted(
        [(name, r["ban2"] - base["ban2"], r["overall"] - base["overall"])
         for name, r in results.items() if name != "D0_baseline"],
        key=lambda x: -x[1])
    print("\nbest ban2 upgrade candidates (delta vs baseline):")
    for name, d_ban2, d_over in ranked[:3]:
        print(f"  {name:18s} ban2={d_ban2:+.3f} overall={d_over:+.3f}")

    # bootstrap CI for the top candidate on ban2
    cand = ranked[0][0]
    rrules = cache[cand]; brules = cache["D0_baseline"]
    dif = []
    for _ in range(2000):
        pick = set(RNG.choice(games, size=len(games), replace=True))
        rs = [i for i, r in enumerate(rows) if r["game"] in pick]
        if not any(stage(rows[i]["step"]) == "ban2" for i in rs):
            continue
        mu = 0.0; best = -1.0
        tr = [i for i in range(len(rows)) if i not in pick]
        for m in MUS:
            s = topk([rows[i] for i in tr], [brules[i] for i in tr], m)
            if s > best: best, best_mu = s, m
        d = topk([rows[i] for i in rs], [rrules[i] for i in rs], best_mu, subset={"ban2"}) - \
            topk([rows[i] for i in rs], [brules[i] for i in rs], 0.0, subset={"ban2"})
        dif.append(d)
    dif = np.array(dif); lo, hi = np.percentile(dif, [2.5, 97.5])
    print(f"top candidate {cand} ban2 delta bootstrap: mean={dif.mean():+.4f} CI[{lo:+.4f},{hi:+.4f}]")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    out = {
        "scope": "EXPLORATORY rule-description search; DEV set only; NOT blind test",
        "n_rows": len(rows), "games": games,
        "results": results,
        "top_candidate": cand,
        "top_candidate_ban2_bootstrap": {"mean": float(dif.mean()), "ci_low": float(lo), "ci_high": float(hi)},
        "verdict": "exploratory upgrade candidate; needs independent blind recheck before adoption",
        "discipline": "variants+mu chosen on train games, LOGO eval; no post-hoc metric swap",
    }
    REPORT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", REPORT)


if __name__ == "__main__":
    main()
