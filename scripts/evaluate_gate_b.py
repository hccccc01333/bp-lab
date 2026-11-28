"""Gate B evaluation: paired baseline vs combo-reward policy on 2026 LOTO decisions.

Protocol: docs/agent_combo_expert_alignment_prereg.md §4

Metrics (per decision, expert action):
  NLL   = -log P(expert | legal candidates)
  ECE   = top-class confidence calibration (10 equal-width bins)
  Top-3 = P(expert in top-3 of legal candidates)

Comparison: Δ = combo − baseline.  PASS iff
  ΔNLL < 0 with 98.75% CI upper < 0
  ΔECE ≤ 0
  ΔTop-3 ≥ −1.0pp
using 3 tournament clusters (Bonferroni m=4).

Outputs
-------
reports/gate_b_combo.json / .md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from evaluate_expert import policy_logits  # noqa: E402
from tune_blend import logits_for  # noqa: E402
import train_bc_kpl as bc  # noqa: E402
from kplbp.env.draft import HeroTable  # noqa: E402
from kplbp.models.outcome import OutcomeEnsemble  # noqa: E402
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, MODELS_DIR, REPORTS_DIR  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402

LEAGUES_2026 = ("20260002", "20260003", "20260004")
ALPHA = 0.05 / 4
LOW_Q, HIGH_Q = 100 * ALPHA / 2, 100 * (1 - ALPHA / 2)


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for i in range(bins):
        sel = (conf >= edges[i]) & (conf < edges[i + 1] if i + 1 < bins else conf <= edges[i + 1])
        if sel.any():
            total += float(sel.sum()) * abs(float(conf[sel].mean()) - float(correct[sel].mean()))
    return total / max(1, len(conf))


def per_decision(logits: torch.Tensor, data: dict, idx: np.ndarray) -> dict:
    lg = logits[idx]
    mask = data["mask"][idx]
    logp = F.log_softmax(lg.masked_fill(~mask, -1e9), dim=-1)
    probs = logp.exp()
    actions = data["actions"][idx]
    pex = probs.gather(1, actions.unsqueeze(1)).squeeze(1)
    order = logp.argsort(dim=-1, descending=True)
    rank = (order == actions.unsqueeze(1)).float().argmax(dim=1) + 1
    conf = probs.max(dim=-1).values
    correct = (rank == 1).float()
    return {
        "nll": -pex.log().numpy(),
        "ece": ece(conf.numpy(), correct.numpy()),
        "top3": (rank <= 3).float().numpy(),
        "conf": conf.numpy(),
        "correct": correct.numpy(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, default=Path("runs/ppo/gateB_baseline_seed0/policy_final.pt"))
    ap.add_argument("--combo", type=Path, default=Path("runs/ppo/gateB_combo_seed0/policy_final.pt"))
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.set_num_threads(1)
    ensemble = OutcomeEnsemble.load(MODELS_DIR / "outcome_ensemble_full.joblib")
    hero_table = HeroTable.from_records(
        pq.read_table(HEROES_PARQUET).to_pylist(), ensemble.spec.hero_ids
    )
    hero_pos = {hid: i for i, hid in enumerate(hero_table.hero_ids)}

    games = pd.read_parquet(GAMES_PARQUET)
    games = games[games.league_id.astype(str).isin(LEAGUES_2026)]
    games = games[games.picks_blue.map(lambda x: len(x) == 5) & games.picks_red.map(lambda x: len(x) == 5)]
    games = games.sort_values(["match_id", "game_no"])

    samples, league_of = [], []
    for mid, series in games.groupby("match_id", sort=False):
        seq, err = bc.replay_series(series, hero_table, hero_pos)
        if err:
            continue
        lg = str(series.league_id.iloc[0])
        samples.extend(seq)
        league_of.extend([lg] * len(seq))
    data = bc.to_tensors(samples, hero_table)
    leagues = np.array(league_of)
    print(f"[gateB] decisions={len(samples)} by league={dict(pd.Series(leagues).value_counts())}", flush=True)

    base_policy = DraftPolicy.load(args.baseline)
    combo_policy = DraftPolicy.load(args.combo)
    logits_b = logits_for(base_policy, data)
    logits_c = logits_for(combo_policy, data)

    n = len(samples)
    idx_all = np.arange(n)
    mb = per_decision(logits_b, data, idx_all)
    mc = per_decision(logits_c, data, idx_all)

    dnll = mc["nll"] - mb["nll"]
    dtop3 = mc["top3"] - mb["top3"]
    dece = mc["ece"] - mb["ece"]

    # tournament-cluster bootstrap on the decision-level deltas
    rng = np.random.default_rng(args.seed)
    uniq = np.unique(leagues)
    gidx = {c: np.flatnonzero(leagues == c) for c in uniq}
    boot_nll, boot_top3 = [], []
    for _ in range(args.bootstrap):
        ii = np.concatenate([gidx[c] for c in rng.choice(uniq, size=len(uniq), replace=True)])
        boot_nll.append(float(dnll[ii].mean()))
        boot_top3.append(float(dtop3[ii].mean()))
    nlo, nhi = float(np.percentile(boot_nll, LOW_Q)), float(np.percentile(boot_nll, HIGH_Q))
    tlo, thi = float(np.percentile(boot_top3, LOW_Q)), float(np.percentile(boot_top3, HIGH_Q))

    b1 = bool(float(dnll.mean()) < 0 and nhi < 0)
    b2 = bool(dece <= 0)
    b3 = bool(float(dtop3.mean()) >= -0.01 and tlo >= -0.01)

    result = {
        "protocol": "docs/agent_combo_expert_alignment_prereg.md",
        "n_decisions": n, "n_tournaments": int(len(uniq)),
        "baseline": {
            "nll": float(mb["nll"].mean()), "ece": float(mb["ece"]),
            "top3": float(mb["top3"].mean()),
        },
        "combo": {
            "nll": float(mc["nll"].mean()), "ece": float(mc["ece"]),
            "top3": float(mc["top3"].mean()),
        },
        "delta": {
            "nll": float(dnll.mean()), "nll_ci_9875": [nlo, nhi],
            "ece": float(dece),
            "top3": float(dtop3.mean()), "top3_ci_9875": [tlo, thi],
        },
        "B1": {"pass": b1}, "B2": {"pass": b2}, "B3": {"pass": b3},
        "GATE_B_PASS": bool(b1 and b2 and b3),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "gate_b_combo.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# Gate B：组合 reward 配对训练结果", "",
        "> 协议：`docs/agent_combo_expert_alignment_prereg.md`。",
        f"> {n:,} 个决策 / {len(uniq)} 赛事（2026 挑杯、夏季赛、年总）。",
        "",
        "| 指标 | 基线 | 组合臂 | Δ | 98.75% CI | 判定 |",
        "|---|---:|---:|---:|---|---|",
        f"| NLL | {mb['nll'].mean():.4f} | {mc['nll'].mean():.4f} | {dnll.mean():+.4f} | [{nlo:+.4f}, {nhi:+.4f}] | {'PASS' if b1 else 'FAIL'} |",
        f"| ECE | {mb['ece']:.4f} | {mc['ece']:.4f} | {dece:+.4f} | — | {'PASS' if b2 else 'FAIL'} |",
        f"| Top-3 | {mb['top3'].mean():.4f} | {mc['top3'].mean():.4f} | {dtop3.mean():+.4f} | [{tlo:+.4f}, {thi:+.4f}] | {'PASS' if b3 else 'FAIL'} |",
        "",
        f"**GATE B：{'PASS' if result['GATE_B_PASS'] else 'FAIL'}**", "",
    ]
    (REPORTS_DIR / "gate_b_combo.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
