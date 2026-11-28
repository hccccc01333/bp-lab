"""V5 F2-v2: STAGE-GATED rule head (fix pick1 side-effect).

F2-v1 (global head) learned ban2 well (0.261->0.330, bootstrap CI[+0.0455,+0.0909])
but wrecked pick1 (0.455->0.371) because carry/fill bumps were applied at the
wrong stage.  Fix: add stage one-hot (ban1/pick1/ban2/pick2) to the head input,
so it learns WHEN to apply each rule.  This matches the framework's stage logic.

z_final = z_A05 + head(rule_feats(4), stage_onehot(4)).  CE-supervised.
Eval three-way on 11-01..08.  EXPLORATORY.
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
from research.v5.F2_structured_input import EPOCHS, N_TRAIN, make_featurizer
from research.v5.frozen_a05 import FrozenA05
from research.v5.rebuild_all_series import rebuild_all

REPORT = Path("reports/v5_f2_staged.md")
RNG = np.random.default_rng(42)


def stage_onehot(step):
    v = np.zeros(4, dtype=np.float64)
    v[0 if step <= 3 else (1 if step <= 9 else (2 if step <= 15 else 3))] = 1.0
    return v


class StagedRuleHead(nn.Module):
    def __init__(self, n_feat=8):  # 4 rule + 4 stage
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_feat, 12), nn.ReLU(), nn.Linear(12, 1))

    def forward(self, x):  # (n_hero, 8)
        return self.net(x).squeeze(-1)


def main():
    torch.manual_seed(42)
    bundle = build_rolling_benchmark(NOV_BLIND.name, split="test", seed=42,
                                      synthetic=False, validity="rework_tier_b",
                                      meta_rate_mode="asof_full")
    train_tasks = list(bundle.train)[:N_TRAIN]
    nov_tasks = rebuild_all()
    a05 = FrozenA05()
    base_model = a05.model.eval()
    for p in base_model.parameters(): p.requires_grad_(False)
    featurizer = make_featurizer(a05.hero_ids)

    def base_logits(task):
        pt, ct, qt = encode_task(task, base_model, a05.policy)
        with torch.no_grad():
            return base_model(pt, ct, qt)[0].cpu().numpy()

    def full_feat(task):
        rf = featurizer(task)                       # (133,4)
        so = stage_onehot(task.hand_index)          # (4,)
        return np.concatenate([rf, np.tile(so, (len(rf), 1))], axis=-1)  # (133,8)

    targets = [(t, base_logits(t), full_feat(t), np.asarray(t.legal_mask, dtype=bool), int(t.expert_index))
               for t in train_tasks]
    eval_base = [base_logits(t) for t in nov_tasks]
    eval_feat = [full_feat(t) for t in nov_tasks]
    print("precomputed", len(targets))

    head = StagedRuleHead(8).to(DEVICE)
    opt = torch.optim.Adam(head.parameters(), lr=2e-3)
    for ep in range(EPOCHS):
        np.random.shuffle(targets)
        total = 0.0
        for t, zb, ff, mask, lab in targets:
            ft = torch.as_tensor(ff, dtype=torch.float32, device=DEVICE)
            z = torch.as_tensor(zb, dtype=torch.float32, device=DEVICE)
            # HARD gate: only train/apply head on ban2; other stages stay raw A05.
            if 10 <= t.hand_index <= 15:
                z = z + head(ft)
            z = torch.where(torch.as_tensor(mask, device=DEVICE), z, torch.tensor(-1e9, device=DEVICE))
            loss = -F.log_softmax(z, dim=-1)[lab]
            opt.zero_grad(); loss.backward(); opt.step()
            total += float(loss.item())
        print(f"epoch {ep}: CE {total/len(targets):.4f}")
    head.eval()

    bumps = []
    for ff, t in zip(eval_feat, nov_tasks):
        with torch.no_grad():
            b = head(torch.as_tensor(ff, dtype=torch.float32, device=DEVICE)).cpu().numpy()
        # HARD gate: rule head only applies in ban2 (step10-15), where the D3
        # rule is valid.  Other stages must equal raw A05 exactly (no side-effect).
        bumps.append(b if 10 <= t.hand_index <= 15 else np.zeros_like(b))

    def stg(step): return "ban1" if step<=3 else ("pick1" if step<=9 else ("ban2" if step<=15 else "pick2"))
    stage_c = {s: [0, 0, 0] for s in ["ban1","pick1","ban2","pick2"]}
    c = {"raw": 0, "F2v2": 0}
    for t, zb, bump in zip(nov_tasks, eval_base, bumps):
        lab = int(t.expert_index); mask = np.asarray(t.legal_mask, dtype=bool)
        s = stg(t.hand_index)
        rh = topk_from_logits(zb, mask, lab); fh = topk_from_logits(zb + bump, mask, lab)
        stage_c[s][0] += 1; stage_c[s][1] += rh; stage_c[s][2] += fh
        c["raw"] += rh; c["F2v2"] += fh
    n = len(nov_tasks)
    print("stage: n raw F2v2")
    for s, v in stage_c.items():
        print(f"{s:6s} {v[0]:4d} raw={v[1]/v[0]:.3f} F2v2={v[2]/v[0]:.3f}")
    print(f"overall raw={c['raw']/n:.3f} F2v2={c['F2v2']/n:.3f}")

    # bootstrap ban2
    series = sorted(set(t.series_id for t in nov_tasks))
    dif = []
    for _ in range(3000):
        pick = set(RNG.choice(series, size=len(series), replace=True))
        idx = [i for i, t in enumerate(nov_tasks) if t.series_id in pick and 10 <= t.hand_index <= 15]
        d = np.mean([topk_from_logits(eval_base[i]+bumps[i], np.asarray(nov_tasks[i].legal_mask, dtype=bool), int(nov_tasks[i].expert_index)) -
                     topk_from_logits(eval_base[i], np.asarray(nov_tasks[i].legal_mask, dtype=bool), int(nov_tasks[i].expert_index))
                     for i in idx])
        dif.append(d)
    dif = np.array(dif); lo, hi = np.percentile(dif, [2.5, 97.5])
    print(f"F2v2-raw ban2 bootstrap: mean={dif.mean():+.4f} CI[{lo:+.4f},{hi:+.4f}]")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({
        "scope": "EXPLORATORY stage-gated F2; eval 11-01..11-08; NOT blind test",
        "stage": {s: {"n": v[0], "raw": round(v[1]/v[0],4), "F2v2": round(v[2]/v[0],4)} for s, v in stage_c.items()},
        "overall": {"raw": round(c["raw"]/n,4), "F2v2": round(c["F2v2"]/n,4)},
        "ban2_bootstrap": {"mean": float(dif.mean()), "ci_low": float(lo), "ci_high": float(hi)},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", REPORT)


if __name__ == "__main__":
    main()
