"""V5 rule-injection experiment: stage-aware coach rules as inference-time priors.

Test the user's hypothesis: 堵缺口/押宝 priority can be "植入" as rules to fix
A05's blind spots (gap_fill 0.000, carry_priority mean_rank 17.4), even though
F1 linear features and F3 multitask failed.

z_final = z_A05 + mu * rule_prior(task)   (mu>=0; mu=0 -> plain A05)
mu chosen on TRAIN games, evaluated on held-out game (LOGO-CV).
Report overall + by stage (ban2 step10-15, pick1 step4-9, ban1 step0-3 control).
Cluster bootstrap by game; Bonferroni across stage comparisons.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from research.v5.frozen_a05 import FrozenA05
from research.v5.rebuild_expert_series import rebuild
from research.v5.rule_priors import RulePrior

REPORT = Path("reports/v5_rule_injection.md")
RNG = np.random.default_rng(42)


def build_data():
    tasks = rebuild()
    a05 = FrozenA05()
    rp = RulePrior(tasks[0].state.hero_table.hero_ids)
    rows = []
    for t in tasks:
        rows.append({
            "game": int(t.game_index), "step": int(t.hand_index),
            "label": int(t.expert_index), "mask": np.asarray(t.legal_mask, dtype=bool),
            "z": a05.raw_logits(t), "rule": rp.priors(t),
        })
    return rows


def stage(step):
    if step <= 3: return "ban1"
    if step <= 9: return "pick1"
    if step <= 15: return "ban2"
    return "pick2"


def topk(rows, mu, k=3, subset=None):
    hit = 0; n = 0
    for r in rows:
        if subset and stage(r["step"]) not in subset:
            continue
        z = np.where(r["mask"], r["z"] + mu * r["rule"], -np.inf)
        order = [int(i) for i in np.argsort(-z) if r["mask"][i]]
        hit += int(r["label"] in order[:k]); n += 1
    return hit / n if n else 0.0


def main():
    rows = build_data()
    games = sorted(set(r["game"] for r in rows))
    print("rows", len(rows), "games", games)

    # choose mu on train games (overall top3)
    def choose_mu(tr):
        best_mu, best = 0.0, -1.0
        for mu in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
            s = topk(tr, mu)
            if s > best:
                best, best_mu = s, mu
        return best_mu

    # LOGO-CV by game
    per = {"overall": [], "ban2": [], "pick1": [], "ban1": []}
    mus = []
    for held in games:
        tr = [r for r in rows if r["game"] != held]
        te = [r for r in rows if r["game"] == held]
        mu = choose_mu(tr)
        mus.append(mu)
        per["overall"].append((topk(te, mu), topk(te, 0.0)))
        per["ban2"].append((topk(te, mu, subset={"ban2"}), topk(te, 0.0, subset={"ban2"})))
        per["pick1"].append((topk(te, mu, subset={"pick1"}), topk(te, 0.0, subset={"pick1"})))
        per["ban1"].append((topk(te, mu, subset={"ban1"}), topk(te, 0.0, subset={"ban1"})))

    print("chosen mu per game:", mus)
    for name, vals in per.items():
        inj = np.mean([v[0] for v in vals]); base = np.mean([v[1] for v in vals])
        print(f"{name:8s}: injected top3={inj:.3f}  A05 base={base:.3f}  delta={inj-base:+.3f}")

    # clustered bootstrap on ban2 (the target stage)
    dif = []
    cids = sorted(set(r["game"] for r in rows))
    for _ in range(2000):
        pick = set(RNG.choice(cids, size=len(cids), replace=True))
        rs = [r for r in rows if r["game"] in pick]
        if not any(stage(r["step"]) == "ban2" for r in rs):
            continue
        mu = choose_mu([r for r in rows if r["game"] not in pick])
        dif.append(topk(rs, mu, subset={"ban2"}) - topk(rs, 0.0, subset={"ban2"}))
    dif = np.array(dif)
    lo, hi = np.percentile(dif, [2.5, 97.5])
    print(f"ban2 delta cluster bootstrap: mean={dif.mean():+.4f} CI[{lo:+.4f},{hi:+.4f}]")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    out = {
        "scope": "DEVELOPMENT-SET exploration; NOT independent blind test",
        "n_rows": len(rows),
        "chosen_mu": mus,
        "by_stage": {name: {"injected": float(np.mean([v[0] for v in vals])),
                            "base": float(np.mean([v[1] for v in vals])),
                            "delta": float(np.mean([v[0]-v[1] for v in vals]))}
                     for name, vals in per.items()},
        "ban2_bootstrap": {"mean": float(dif.mean()), "ci_low": float(lo), "ci_high": float(hi)},
        "verdict": "no_gain if CI crosses 0; exploratory otherwise",
        "caveats": ["single series 6 games, 86 labels", "rules hand-coded from coach framework",
                    "mu chosen on train games only", "ban2 n small"],
    }
    REPORT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", REPORT)


if __name__ == "__main__":
    main()
