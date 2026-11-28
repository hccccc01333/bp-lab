"""V5 distillation v2: legal-masked loss (fix 133-d dilution).

v1 distilled with MSE over all 133 heroes -> most illegal heroes dominate and
dilute the signal (ban2 only 0.261->0.277 vs ceiling 0.333).  v2 computes the
distillation loss only over LEGAL candidates, matching how A05 is actually used.

Student target on legal set = softmax(z_A05 + mu*rule); anchor = softmax(z_A05).
Loss = KL(target || student) + anchor * KL(base || student), over legal only.
Eval three-way on 11-01..11-08.  EXPLORATORY.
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

REPORT = Path("reports/v5_distill_masked.md")
N_TRAIN = 8000
EPOCHS = 8
ANCHOR = 0.3
TEMP = 1.0


def main():
    torch.manual_seed(42)
    bundle = build_rolling_benchmark(NOV_BLIND.name, split="test", seed=42,
                                      synthetic=False, validity="rework_tier_b",
                                      meta_rate_mode="asof_full")
    train_tasks = list(bundle.train)[:N_TRAIN]
    nov_tasks = rebuild_all()
    a05 = FrozenA05()
    base_model = copy.deepcopy(a05.model).eval()
    for p in base_model.parameters(): p.requires_grad_(False)
    rp = RulePriorV(train_tasks[0].state.hero_table.hero_ids, {"combo_mode": "partner+role"})
    nov_rules = [rp.priors(t) for t in nov_tasks]

    def base_logits(task, mdl):
        pt, ct, qt = encode_task(task, mdl, a05.policy)
        with torch.no_grad():
            return mdl(pt, ct, qt)[0].cpu().numpy()

    targets = []
    for t in train_tasks:
        zb = base_logits(t, base_model)
        mask = np.asarray(t.legal_mask, dtype=bool)
        targets.append((t, zb, rp.priors(t), mask))
    eval_base = [base_logits(t, base_model) for t in nov_tasks]
    print("precomputed", len(targets))

    model = copy.deepcopy(base_model).train()
    for p in model.parameters(): p.requires_grad_(True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    def masked_softmax(logits, mask, temp=TEMP):
        l = torch.where(torch.as_tensor(mask, device=DEVICE), logits, torch.tensor(-1e9, device=DEVICE))
        return F.softmax(l / temp, dim=-1)

    for ep in range(EPOCHS):
        np.random.shuffle(targets)
        total = 0.0
        for t, zb, rule, mask in targets:
            pt, ct, qt = encode_task(t, model, a05.policy)
            zs = model(pt, ct, qt)[0]
            zb_t = torch.as_tensor(zb, dtype=torch.float32, device=DEVICE)
            zt_t = torch.as_tensor(zb + MU * rule, dtype=torch.float32, device=DEVICE)
            # numerical-stable KL: log_softmax for student, softmax for targets,
            # mask illegal heroes with -1e9 (never exactly -inf after softmax).
            neg = torch.tensor(-1e9, device=DEVICE)
            mask_t = torch.as_tensor(mask, device=DEVICE)
            zs_m = torch.where(mask_t, zs, neg)
            zb_m = torch.where(mask_t, zb_t, neg)
            zt_m = torch.where(mask_t, zt_t, neg)
            log_stu = F.log_softmax(zs_m / TEMP, dim=-1)
            p_tgt = F.softmax(zt_m / TEMP, dim=-1)
            p_base = F.softmax(zb_m / TEMP, dim=-1)
            loss = F.kl_div(log_stu, p_tgt, reduction="batchmean") + \
                   ANCHOR * F.kl_div(log_stu, p_base, reduction="batchmean")
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item())
        print(f"epoch {ep}: loss {total/len(targets):.4f}")
    model.eval()

    c = {"raw": [0, 0], "distill": [0, 0], "external": [0, 0]}
    for t, zb, rule in zip(nov_tasks, eval_base, nov_rules):
        pt, ct, qt = encode_task(t, model, a05.policy)
        with torch.no_grad():
            zd = model(pt, ct, qt)[0].cpu().numpy()
        lab = int(t.expert_index); mask = np.asarray(t.legal_mask, dtype=bool)
        b2 = 10 <= t.hand_index <= 15
        for key, z in [("raw", zb), ("distill", zd), ("external", zb + MU * rule)]:
            h = topk_from_logits(z, mask, lab)
            c[key][0] += h
            if b2: c[key][1] += h
    n = len(nov_tasks); nb = sum(1 for t in nov_tasks if 10 <= t.hand_index <= 15)
    print(f"n={n} nb={nb}")
    for key in c: print(f"{key:9s} overall={c[key][0]/n:.3f} ban2={c[key][1]/nb:.3f}")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({
        "scope": "EXPLORATORY masked distillation; eval 11-01..11-08; NOT blind test",
        "n_train": N_TRAIN, "epochs": EPOCHS, "anchor": ANCHOR, "mu": MU,
        "overall": {k: round(v[0]/n, 4) for k, v in c.items()},
        "ban2": {k: round(v[1]/nb, 4) for k, v in c.items()},
        "verdict": "masked KL vs 133d MSE; did it close gap to external ceiling 0.333?",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", REPORT)


if __name__ == "__main__":
    main()
