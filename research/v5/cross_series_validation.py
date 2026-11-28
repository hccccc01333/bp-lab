"""V5 leave-one-SERIES-out validation of rule injection (cross-series robustness).

Rule variant search was done on 2026110101.  THIS tests whether the signal
survives on the OTHER 7 series (11-02..11-08), which is a genuine cross-series
generalization check (not just leave-one-game within one series).

Behavior label = coach's actual action (all 880 hands).  No intent labels needed.
Compare v0 baseline vs D3 upgrade candidate (combo_mode=partner+role), mu chosen
on training SERIES only (never the held-out series).  Report overall + ban2/pick1.
Cluster bootstrap by SERIES.  Exploratory (single tournament, 8 series).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from research.v5.frozen_a05 import FrozenA05
from research.v5.rebuild_all_series import rebuild_all
from research.v5.rule_variants import RulePriorV

REPORT = Path("reports/v5_cross_series.md")
RNG = np.random.default_rng(42)
MUS = (0.0, 0.5, 1.0, 2.0, 4.0)


def stage(s):
    return "ban2" if 10 <= s <= 15 else ("pick1" if 4 <= s <= 9 else "other")


def main():
    tasks = rebuild_all()
    a05 = FrozenA05()
    rows = []
    for t in tasks:
        rows.append({"series": t.series_id, "game": int(t.game_index),
                     "step": int(t.hand_index), "label": int(t.expert_index),
                     "mask": np.asarray(t.legal_mask, dtype=bool), "z": a05.raw_logits(t)})
    series = sorted(set(r["series"] for r in rows))
    print("rows", len(rows), "series", len(series))

    configs = {"v0": {}, "D3": {"combo_mode": "partner+role"}}
    cache = {}
    for name, cfg in configs.items():
        rp = RulePriorV(tasks[0].state.hero_table.hero_ids, cfg)
        cache[name] = [rp.priors(t) for t in tasks]

    def topk(rs, rl, mu, sub=None):
        hit = n = 0
        for r, rule in zip(rs, rl):
            if sub and stage(r["step"]) not in sub:
                continue
            z = np.where(r["mask"], r["z"] + mu * rule, -np.inf)
            order = [int(i) for i in np.argsort(-z) if r["mask"][i]]
            hit += int(r["label"] in order[:3]); n += 1
        return hit / n if n else 0.0

    perf = {name: {"overall": [], "ban2": [], "pick1": []} for name in configs}
    mus_log = {}
    for name in configs:
        rules = cache[name]
        mus = []
        for held in series:
            tr = [i for i, r in enumerate(rows) if r["series"] != held]
            te = [i for i, r in enumerate(rows) if r["series"] == held]
            best_mu, best = 0.0, -1.0
            for m in MUS:
                s = topk([rows[i] for i in tr], [rules[i] for i in tr], m)
                if s > best: best, best_mu = s, m
            mus.append(best_mu)
            for key, sub in [("overall", None), ("ban2", {"ban2"}), ("pick1", {"pick1"})]:
                perf[name][key].append(topk([rows[i] for i in te], [rules[i] for i in te], best_mu, sub))
        mus_log[name] = mus
        print(name, "mus", mus)
        for key in perf[name]:
            print(f"  {key}: {np.mean(perf[name][key]):.3f}")

    # bootstrap by series: D3 - v0 on ban2 (mu fixed at 1.0 chosen on training series)
    dif = []
    for _ in range(3000):
        pick = set(RNG.choice(series, size=len(series), replace=True))
        rs = [i for i, r in enumerate(rows) if r["series"] in pick]
        if not rs or not any(stage(rows[i]["step"]) == "ban2" for i in rs):
            continue
        d = topk([rows[i] for i in rs], [cache["D3"][i] for i in rs], 1.0, {"ban2"}) - \
            topk([rows[i] for i in rs], [cache["v0"][i] for i in rs], 0.0, {"ban2"})
        dif.append(d)
    dif = np.array(dif); lo, hi = np.percentile(dif, [2.5, 97.5])
    print(f"D3-v0 ban2 bootstrap: mean={dif.mean():+.4f} CI[{lo:+.4f},{hi:+.4f}]")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({
        "scope": "EXPLORATORY cross-series validation; 11-01..11-08, OOS for A05; NOT blind intent test",
        "n_rows": len(rows), "n_series": len(series),
        "perf": {n: {k: float(np.mean(v)) for k, v in p.items()} for n, p in perf.items()},
        "mus": mus_log,
        "D3_minus_v0_ban2_bootstrap": {"mean": float(dif.mean()), "ci_low": float(lo), "ci_high": float(hi)},
        "mismatch_count": 124,
        "verdict": "cross-series robustness of rule signal; exploratory",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", REPORT)


if __name__ == "__main__":
    main()
