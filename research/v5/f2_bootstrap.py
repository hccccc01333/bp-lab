"""F2 bootstrap CI by series + per-stage breakdown (is the ban2 gain real?).

F2 ban2 0.330 vs raw 0.261, near external ceiling 0.333, but overall dropped
0.414->0.409.  Need: (1) cluster bootstrap CI on F2-raw ban2; (2) per-stage
breakdown to see where overall loss comes from.  EXPLORATORY.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from research.experiments.preflight import _ensure_project_src
_ensure_project_src()
from research.benchmarks.rolling import NOV_BLIND, build_rolling_benchmark
from research.v5.distill_rules import DEVICE, encode_task, topk_from_logits
from research.v5.F2_structured_input import EPOCHS, N_TRAIN, RuleHead, make_featurizer
from research.v5.frozen_a05 import FrozenA05
from research.v5.rebuild_all_series import rebuild_all

REPORT = Path("reports/v5_f2_bootstrap.md")
RNG = np.random.default_rng(42)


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

    targets = [(t, base_logits(t), featurizer(t), np.asarray(t.legal_mask, dtype=bool), int(t.expert_index))
               for t in train_tasks]
    eval_base = [base_logits(t) for t in nov_tasks]
    eval_feat = [featurizer(t) for t in nov_tasks]

    head = RuleHead(4).to(DEVICE)
    opt = torch.optim.Adam(head.parameters(), lr=2e-3)
    for ep in range(EPOCHS):
        np.random.shuffle(targets)
        for t, zb, rf, mask, lab in targets:
            ft = torch.as_tensor(rf, dtype=torch.float32, device=DEVICE)
            z = torch.as_tensor(zb, dtype=torch.float32, device=DEVICE) + head(ft)
            z = torch.where(torch.as_tensor(mask, device=DEVICE), z, torch.tensor(-1e9, device=DEVICE))
            loss = -F.log_softmax(z, dim=-1)[lab]
            opt.zero_grad(); loss.backward(); opt.step()
    head.eval()
    bumps = []
    for rf in eval_feat:
        with torch.no_grad():
            bumps.append(head(torch.as_tensor(rf, dtype=torch.float32, device=DEVICE)).cpu().numpy())

    series = sorted(set(t.series_id for t in nov_tasks))
    def stg(step): return "ban1" if step<=3 else ("pick1" if step<=9 else ("ban2" if step<=15 else "pick2"))
    # per-stage hit counts: [raw, F2]
    stage_c = {s: [0, 0, 0] for s in ["ban1","pick1","ban2","pick2"]}  # [n, raw_hit, f2_hit]
    for t, zb, bump in zip(nov_tasks, eval_base, bumps):
        s = stg(t.hand_index); lab = int(t.expert_index); mask = np.asarray(t.legal_mask, dtype=bool)
        stage_c[s][0] += 1
        stage_c[s][1] += topk_from_logits(zb, mask, lab)
        stage_c[s][2] += topk_from_logits(zb + bump, mask, lab)
    print("stage: n  raw  F2")
    for s, v in stage_c.items():
        print(f"{s:6s} {v[0]:4d} raw={v[1]/v[0]:.3f} F2={v[2]/v[0]:.3f}")

    # bootstrap by series on ban2 F2-raw
    dif = []
    for _ in range(3000):
        pick = set(RNG.choice(series, size=len(series), replace=True))
        idx = [i for i, t in enumerate(nov_tasks) if t.series_id in pick and 10 <= t.hand_index <= 15]
        d = np.mean([topk_from_logits(eval_base[i]+bumps[i], np.asarray(nov_tasks[i].legal_mask, dtype=bool), int(nov_tasks[i].expert_index)) -
                     topk_from_logits(eval_base[i], np.asarray(nov_tasks[i].legal_mask, dtype=bool), int(nov_tasks[i].expert_index))
                     for i in idx])
        dif.append(d)
    dif = np.array(dif); lo, hi = np.percentile(dif, [2.5, 97.5])
    print(f"F2-raw ban2 bootstrap: mean={dif.mean():+.4f} CI[{lo:+.4f},{hi:+.4f}]")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({
        "scope": "EXPLORATORY F2 bootstrap+stage; eval 11-01..11-08; NOT blind test",
        "stage": {s: {"n": v[0], "raw": round(v[1]/v[0],4), "F2": round(v[2]/v[0],4)} for s, v in stage_c.items()},
        "F2_minus_raw_ban2_bootstrap": {"mean": float(dif.mean()), "ci_low": float(lo), "ci_high": float(hi)},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", REPORT)


if __name__ == "__main__":
    main()
