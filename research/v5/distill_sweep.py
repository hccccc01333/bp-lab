"""V5 distillation hyperparameter sweep (exploratory).

distill_rules.py showed distillation internalizes only part of the D3 rule
(ban2 0.261->0.269 vs external ceiling 0.333).  Sweep ANCHOR {0.1,0.5} x
EPOCHS {3,8} to see if weaker anchoring / more epochs learn more.  All evaluated
on the same 11-01..11-08 series.  EXPLORATORY; multiple comparisons; no claim.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from research.experiments.preflight import _ensure_project_src
_ensure_project_src()
from research.benchmarks.rolling import NOV_BLIND, build_rolling_benchmark
from research.v5.distill_rules import DEVICE, MU, encode_task, topk_from_logits
from research.v5.frozen_a05 import FrozenA05
from research.v5.rebuild_all_series import rebuild_all
from research.v5.rule_variants import RulePriorV

REPORT = Path("reports/v5_distill_sweep.md")
N_TRAIN = 8000


def stage(s):
    return "ban2" if 10 <= s <= 15 else "other"


def main():
    torch.manual_seed(42)
    bundle = build_rolling_benchmark(NOV_BLIND.name, split="test", seed=42,
                                      synthetic=False, validity="rework_tier_b",
                                      meta_rate_mode="asof_full")
    train_tasks = list(bundle.train)[:N_TRAIN]
    nov_tasks = rebuild_all()

    a05 = FrozenA05()
    base_model = copy.deepcopy(a05.model).eval()
    for p in base_model.parameters():
        p.requires_grad_(False)
    rp = RulePriorV(train_tasks[0].state.hero_table.hero_ids, {"combo_mode": "partner+role"})
    nov_rules = [rp.priors(t) for t in nov_tasks]

    def base_logits(task, mdl):
        pt, ct, qt = encode_task(task, mdl, a05.policy)
        with torch.no_grad():
            return mdl(pt, ct, qt)[0].cpu().numpy()

    # fixed targets once
    targets = [(t, base_logits(t, base_model), rp.priors(t)) for t in train_tasks]
    # fixed eval base logits + labels + masks once
    eval_base = [base_logits(t, base_model) for t in nov_tasks]

    results = {}
    for anchor in (0.1, 0.5):
        for epochs in (3, 8):
            model = copy.deepcopy(base_model).train()
            for p in model.parameters():
                p.requires_grad_(True)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            tg = list(targets)
            for ep in range(epochs):
                np.random.shuffle(tg)
                for t, zb, rule in tg:
                    zt = zb + MU * rule
                    pt, ct, qt = encode_task(t, model, a05.policy)
                    zs = model(pt, ct, qt)[0]
                    zt_t = torch.as_tensor(zt, dtype=torch.float32, device=DEVICE)
                    zb_t = torch.as_tensor(zb, dtype=torch.float32, device=DEVICE)
                    loss = F.mse_loss(zs, zt_t) + anchor * F.mse_loss(zs, zb_t)
                    opt.zero_grad(); loss.backward(); opt.step()
            model.eval()
            # eval
            c_all = c_b2 = n_b2 = 0
            for t, zb, rule in zip(nov_tasks, eval_base, nov_rules):
                pt, ct, qt = encode_task(t, model, a05.policy)
                with torch.no_grad():
                    zd = model(pt, ct, qt)[0].cpu().numpy()
                lab = int(t.expert_index); mask = np.asarray(t.legal_mask, dtype=bool)
                c_all += topk_from_logits(zd, mask, lab)
                if 10 <= t.hand_index <= 15:
                    c_b2 += topk_from_logits(zd, mask, lab); n_b2 += 1
            key = f"anchor{anchor}_ep{epochs}"
            results[key] = {"overall": round(c_all/len(nov_tasks), 4), "ban2": round(c_b2/n_b2, 4)}
            print(key, results[key])

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({
        "scope": "EXPLORATORY distillation sweep; eval 11-01..11-08; NOT blind test",
        "external_ceiling_ban2": 0.333, "raw_a05_ban2": 0.261,
        "results": results,
        "verdict": "if any variant approaches external ceiling, rule mostly internalizable",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", REPORT)


if __name__ == "__main__":
    main()
