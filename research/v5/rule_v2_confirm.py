"""Confirm the best rule-description upgrade candidate (D3+D5 combined).

Search found D3 (combo_mode=partner+role) and D5 (w_gap=2.0) each lift ban2
0.333->0.389.  This script combines them as 'v2' and re-runs LOGO-CV to confirm
the combined description is not worse, then bootstrap CI.  STILL EXPLORATORY:
variant search used the same dev set; needs independent blind recheck.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from research.v5.frozen_a05 import FrozenA05
from research.v5.rebuild_expert_series import rebuild
from research.v5.rule_variants import RulePriorV

REPORT = Path("reports/v5_rule_v2_confirm.md")
RNG = np.random.default_rng(42)
MUS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)


def stage(s):
    return "ban2" if 10 <= s <= 15 else ("pick1" if 4 <= s <= 9 else "other")


def main():
    tasks = rebuild()
    a05 = FrozenA05()
    rows = []
    for t in tasks:
        rows.append({"game": int(t.game_index), "step": int(t.hand_index),
                     "label": int(t.expert_index), "mask": np.asarray(t.legal_mask, dtype=bool),
                     "z": a05.raw_logits(t)})
    games = sorted(set(r["game"] for r in rows))
    configs = {
        "v0_baseline": {},
        "v2_combo_role_gap2x": {"combo_mode": "partner+role", "w_gap": 2.0},
    }
    cache = {}
    for name, cfg in configs.items():
        rp = RulePriorV(tasks[0].state.hero_table.hero_ids, cfg)
        cache[name] = [rp.priors(t) for t in tasks]

    def topk(rs, rl, mu, subset=None):
        hit = n = 0
        for r, rule in zip(rs, rl):
            if subset and stage(r["step"]) not in subset:
                continue
            z = np.where(r["mask"], r["z"] + mu * rule, -np.inf)
            order = [int(i) for i in np.argsort(-z) if r["mask"][i]]
            hit += int(r["label"] in order[:k]); n += 1
        return hit / n if n else 0.0

    k = 3
    perf = {}
    for name in configs:
        rr, rl = cache[name], cache[name]
        vals = {"overall": [], "ban2": [], "pick1": []}
        for held in games:
            tr = [i for i, r in enumerate(rows) if r["game"] != held]
            te = [i for i, r in enumerate(rows) if r["game"] == held]
            best_mu, best = 0.0, -1.0
            for m in MUS:
                s = topk([rows[i] for i in tr], [rr[i] for i in tr], m)
                if s > best: best, best_mu = s, m
            for key, sub in [("overall", None), ("ban2", {"ban2"}), ("pick1", {"pick1"})]:
                vals[key].append(topk([rows[i] for i in te], [rl[i] for i in te], best_mu, sub))
        perf[name] = {key: float(np.mean(v)) for key, v in vals.items()}
        print(name, perf[name])

    # bootstrap v2 - v0 on ban2
    v0r, v2r = cache["v0_baseline"], cache["v2_combo_role_gap2x"]
    dif = []
    for _ in range(2000):
        pick = set(RNG.choice(games, size=len(games), replace=True))
        rs = [i for i, r in enumerate(rows) if r["game"] in pick]
        if not any(stage(rows[i]["step"]) == "ban2" for i in rs):
            continue
        tr = [i for i in range(len(rows)) if i not in pick]
        # use mu=1 (stable in search)
        d = topk([rows[i] for i in rs], [v2r[i] for i in rs], 1.0, {"ban2"}) - \
            topk([rows[i] for i in rs], [v0r[i] for i in rs], 1.0, {"ban2"})
        dif.append(d)
    dif = np.array(dif); lo, hi = np.percentile(dif, [2.5, 97.5])
    print(f"v2-v0 ban2 bootstrap: mean={dif.mean():+.4f} CI[{lo:+.4f},{hi:+.4f}]")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({
        "scope": "EXPLORATORY confirmation; dev set only; NOT independent blind test",
        "perf": perf,
        "v2_vs_v0_ban2_bootstrap": {"mean": float(dif.mean()), "ci_low": float(lo), "ci_high": float(hi)},
        "verdict": "v2 is upgrade CANDIDATE; confirm on independent blind set before adoption",
        "v2_config": {"combo_mode": "partner+role", "w_gap": 2.0},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", REPORT)


if __name__ == "__main__":
    main()
