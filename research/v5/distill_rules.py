"""V5 rule distillation: teach A05 to INTERNALIZE the D3 rule (user's '植入后教会').

Rule injection as inference-time prior worked (D3).  User's original wish: inject
the rule first, then let the model LEARN it.  This script distills the D3 rule
into A05 weights: train a student (copy of A05) so its logits approach the
teacher target z_A05 + mu*rule, with an anchor to prevent forgetting A05's base.

Evaluation on 11-01..11-08 (8 series, 880 hands), comparing THREE:
  1) raw A05 (no rule, no distill)          -- baseline
  2) distilled A05 (no external rule)       -- did the model learn it?
  3) raw A05 + external D3 rule             -- known ceiling of rule prior

If (2) > (1) on ban2, the rule was genuinely internalized.  If (2) ~= (3),
distillation captured the rule.  All EXPLORATORY; single tournament; no claim.

Data: train subset of 44188 (2021-2026.8), val for early stop; rule+mu fixed
from prior search (combo_mode=partner+role, mu=1.0).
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
import torch
from research.methods.base import action_prefix, draft_context
from research.v5.frozen_a05 import FrozenA05
from research.v5.rebuild_all_series import rebuild_all
from research.v5.rule_variants import RulePriorV


def encode_task(task, model, policy):
    """Mirror FrozenA05.raw_logits encoding, but return tensors for training."""
    pad = model.pad_index
    prefix = action_prefix(task, max_len=model.max_len)
    qpos = min(len(prefix), model.max_len)
    if policy.feature_mode == "context_only":
        prefix = []; qpos = 0
    prefix_ids = prefix + [pad] * (model.max_len - len(prefix))
    pt = torch.tensor([prefix_ids], dtype=torch.long, device=DEVICE)
    ctx = draft_context(task)
    if policy.feature_mode == "prefix_only":
        ctx = np.zeros_like(ctx)
    ct = torch.tensor(ctx[None, :], dtype=torch.float32, device=DEVICE)
    qt = torch.tensor([qpos], dtype=torch.long, device=DEVICE)
    return pt, ct, qt

REPORT = Path("reports/v5_distill.md")
N_TRAIN = 8000
MU = 1.0
ANCHOR = 0.5            # weight on staying close to original A05 logits
LR = 1e-3
EPOCHS = 3
DEVICE = "cpu"


def stage(s):
    return "ban2" if 10 <= s <= 15 else ("pick1" if 4 <= s <= 9 else "other")


def topk_from_logits(z_logits, mask, label, k=3):
    z = np.where(mask, z_logits, -np.inf)
    o = [int(i) for i in np.argsort(-z) if mask[i]]
    return int(label in o[:k])


def main():
    torch.manual_seed(42)
    bundle = build_rolling_benchmark(NOV_BLIND.name, split="test", seed=42,
                                      synthetic=False, validity="rework_tier_b",
                                      meta_rate_mode="asof_full")
    train_tasks = list(bundle.train)[:N_TRAIN]
    # load A05 model once; get raw logits as teacher base (frozen copy for anchor)
    a05 = FrozenA05()
    model = a05.model           # torch module
    model = model.to(DEVICE)
    teacher_base = copy.deepcopy(model).eval()
    for p in teacher_base.parameters():
        p.requires_grad_(False)

    rp = RulePriorV(train_tasks[0].state.hero_table.hero_ids, {"combo_mode": "partner+role"})

    def base_logits(task):
        """ORIGINAL A05 logits from frozen teacher copy (never changes)."""
        pt, ct, qt = encode_task(task, teacher_base, a05.policy)
        with torch.no_grad():
            return teacher_base(pt, ct, qt)[0].cpu().numpy()

    # precompute teacher targets on train subset (fixed before any weight update)
    targets = []
    for t in train_tasks:
        zb = base_logits(t)
        rule = rp.priors(t)
        targets.append((t, zb, rule))
    print("precomputed", len(targets), "teacher targets")

    # student must be trainable now
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    for ep in range(EPOCHS):
        np.random.shuffle(targets)
        total = 0.0
        for t, zb, rule in targets:
            zt = zb + MU * rule                      # distillation target
            prefix, ctx, qpos = encode_task(t, model, a05.policy)
            zs = model(prefix, ctx, qpos)[0]         # (133,)
            zt_t = torch.as_tensor(zt, dtype=torch.float32, device=DEVICE)
            zb_t = torch.as_tensor(zb, dtype=torch.float32, device=DEVICE)
            # learn target, but stay anchored to base A05 logits
            loss = F.mse_loss(zs, zt_t) + ANCHOR * F.mse_loss(zs, zb_t)
            opt.zero_grad(); loss.backward(); opt.step()
            total += float(loss.item())
        print(f"epoch {ep}: mean loss {total/len(targets):.4f}")
    model.eval()

    # evaluate three-way on 11-08 series
    nov_tasks = rebuild_all()
    nov_rules = [rp.priors(t) for t in nov_tasks]
    counts = {"raw": [0, 0], "distill": [0, 0], "external": [0, 0]}  # [all, ban2]
    for t, rule in zip(nov_tasks, nov_rules):
        label = int(t.expert_index); mask = np.asarray(t.legal_mask, dtype=bool)
        prefix, ctx, qpos = encode_task(t, model, a05.policy)
        with torch.no_grad():
            zb = teacher_base(prefix, ctx, qpos)[0].cpu().numpy()  # ORIGINAL A05
            zd = model(prefix, ctx, qpos)[0].cpu().numpy()
        is_ban2 = 10 <= t.hand_index <= 15
        for key, z in [("raw", zb), ("distill", zd), ("external", zb + MU * rule)]:
            hit = topk_from_logits(z, mask, label)
            counts[key][0] += hit
            if is_ban2:
                counts[key][1] += hit
    n = len(nov_tasks); n_b2 = sum(1 for t in nov_tasks if 10 <= t.hand_index <= 15)
    print(f"n={n} n_ban2={n_b2}")
    for key in counts:
        print(f"{key:9s} overall={counts[key][0]/n:.3f} ban2={counts[key][1]/n_b2:.3f}")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({
        "scope": "EXPLORATORY rule distillation; eval on 11-01..11-08; NOT blind intent test",
        "n_train": N_TRAIN, "mu": MU, "anchor": ANCHOR, "epochs": EPOCHS,
        "overall": {k: round(v[0]/n, 4) for k, v in counts.items()},
        "ban2": {k: round(v[1]/n_b2, 4) for k, v in counts.items()},
        "verdict": "distill > raw on ban2 => rule internalized; compare to external ceiling",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", REPORT)


if __name__ == "__main__":
    main()
