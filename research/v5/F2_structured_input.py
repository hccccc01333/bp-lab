"""V5 F2: feed rule signals as STRUCTURED INPUT to a learned head (not distillation).

F1 failed with weak linear features; distillation only internalized ~1/4 of the
rule.  F2's hypothesis: the rule is strong, but A05 can't absorb it via soft
targets -- so give it directly as input to a trainable head, supervised by the
coach's actual action (CE).  z_final = z_A05 + g(rule_features(s,h); w).

Rule features per hero (computed from PRE-action state only, no label leak):
  [gap_block, combo_break, carry_priority, role_fill] each 133-d, from RulePriorV
  component toggles.  Head = tiny MLP(4->8->1) producing a per-hero logit bump,
  plus a learnable gate so it can degrade to plain A05.

Train on 8000 benchmark-train tasks (CE over legal heroes).  Evaluate on 11-01..08:
  raw A05 / F2 (no external rule) / raw A05 + external D3 (ceiling).
EXPLORATORY, single tournament, no claim.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from research.experiments.preflight import _ensure_project_src
_ensure_project_src()
from research.benchmarks.rolling import NOV_BLIND, build_rolling_benchmark
from research.v5.distill_rules import DEVICE, encode_task, topk_from_logits
from research.v5.frozen_a05 import FrozenA05
from research.v5.rebuild_all_series import rebuild_all
from research.v5.rule_variants import RulePriorV

REPORT = Path("reports/v5_f2_structured.md")
N_TRAIN = 8000
EPOCHS = 5

# per-component toggles: one rule active, others zeroed
COMPONENTS = {
    "gap":   {"w_gap": 1.0, "w_combo": 0.0, "w_carry": 0.0, "w_fill": 0.0},
    "combo": {"w_gap": 0.0, "w_combo": 1.5, "w_carry": 0.0, "w_fill": 0.0},
    "carry": {"w_gap": 0.0, "w_combo": 0.0, "w_carry": 1.0, "w_fill": 0.0},
    "fill":  {"w_gap": 0.0, "w_combo": 0.0, "w_carry": 0.0, "w_fill": 1.0},
}


class RuleHead(nn.Module):
    def __init__(self, n_feat=4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_feat, 8), nn.ReLU(), nn.Linear(8, 1))
        self.gate = nn.Parameter(torch.tensor(0.0))

    def forward(self, feats):  # (n_hero, n_feat)
        return self.net(feats).squeeze(-1) * torch.sigmoid(self.gate)


def make_featurizer(hero_ids):
    engines = {name: RulePriorV(hero_ids, {**cfg, "combo_mode": "partner+role"})
               for name, cfg in COMPONENTS.items()}

    def feat(task):
        return np.stack([engines[name].priors(task) for name in COMPONENTS], axis=-1)  # (133,4)
    return feat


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

    featurizer = make_featurizer(a05.hero_ids)
    def base_logits(task):
        pt, ct, qt = encode_task(task, base_model, a05.policy)
        with torch.no_grad():
            return base_model(pt, ct, qt)[0].cpu().numpy()

    targets = [(t, base_logits(t), featurizer(t), np.asarray(t.legal_mask, dtype=bool), int(t.expert_index))
               for t in train_tasks]
    print("precomputed", len(targets), "train; feat dim", targets[0][2].shape)
    eval_base = [base_logits(t) for t in nov_tasks]
    eval_feat = [featurizer(t) for t in nov_tasks]

    head = RuleHead(4).to(DEVICE)
    opt = torch.optim.Adam(head.parameters(), lr=2e-3)

    for ep in range(EPOCHS):
        np.random.shuffle(targets)
        total = 0.0
        for t, zb, rf, mask, lab in targets:
            ft = torch.as_tensor(rf, dtype=torch.float32, device=DEVICE)
            bump = head(ft)  # (133,)
            z = torch.as_tensor(zb, dtype=torch.float32, device=DEVICE) + bump
            z = torch.where(torch.as_tensor(mask, device=DEVICE), z, torch.tensor(-1e9, device=DEVICE))
            logp = F.log_softmax(z, dim=-1)
            loss = -logp[lab]
            opt.zero_grad(); loss.backward(); opt.step()
            total += float(loss.item())
        print(f"epoch {ep}: CE {total/len(targets):.4f} gate={float(torch.sigmoid(head.gate)):.3f}")

    head.eval()
    c = {"raw": [0, 0], "F2": [0, 0], "external": [0, 0]}
    d3 = RulePriorV(a05.hero_ids, {"combo_mode": "partner+role"})
    for t, zb, rf in zip(nov_tasks, eval_base, eval_feat):
        with torch.no_grad():
            bump = head(torch.as_tensor(rf, dtype=torch.float32, device=DEVICE)).cpu().numpy()
        lab = int(t.expert_index); mask = np.asarray(t.legal_mask, dtype=bool)
        b2 = 10 <= t.hand_index <= 15
        for key, z in [("raw", zb), ("F2", zb + bump), ("external", zb + d3.priors(t))]:
            h = topk_from_logits(z, mask, lab)
            c[key][0] += h
            if b2: c[key][1] += h
    n = len(nov_tasks); nb = sum(1 for t in nov_tasks if 10 <= t.hand_index <= 15)
    print(f"n={n} nb={nb}")
    for key in c: print(f"{key:9s} overall={c[key][0]/n:.3f} ban2={c[key][1]/nb:.3f}")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({
        "scope": "EXPLORATORY F2 structured rule input; eval 11-01..11-08; NOT blind test",
        "n_train": N_TRAIN, "epochs": EPOCHS,
        "final_gate": float(torch.sigmoid(head.gate)),
        "overall": {k: round(v[0]/n, 4) for k, v in c.items()},
        "ban2": {k: round(v[1]/nb, 4) for k, v in c.items()},
        "verdict": "F2 ban2 vs raw 0.261 and external 0.333; did structured input beat distillation 0.277?",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", REPORT)


if __name__ == "__main__":
    main()
