"""D21 · 普通玩家 BP 推荐随机前向试验：样本量与功效分析（设计阶段）

不做试验、不产出因果结论。只回答：要检测 +2/+3/+5pp 胜率提升，需要多大样本，
以及重复玩家聚类、采纳率稀释会怎样改变功效。含 Monte Carlo 校验解析公式。

产物：dapan_bp/findings/D21_rct_power.json
"""
from __future__ import annotations

import json
from math import ceil, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "findings" / "D21_rct_power.json"
RNG = np.random.default_rng(20261125)
ALPHA, POWER, P0 = 0.05, 0.80, 0.50
SIM = 2000


def n_per_arm(p0: float, delta: float) -> int:
    p1 = p0 + delta
    pbar = (p0 + p1) / 2
    z = norm.ppf(1 - ALPHA / 2) + norm.ppf(POWER)
    return int(ceil(2 * pbar * (1 - pbar) * z * z / (delta * delta)))


def simulate(p0: float, delta: float, n: int, sims: int = SIM) -> tuple[float, float]:
    """两比例 z 检验的经验功效 / 第一类错误（delta=0 时后者）"""
    hits = 0
    for _ in range(sims):
        a = RNG.binomial(n, p0) / n
        b = RNG.binomial(n, p0 + delta) / n
        pbar = (a + b) / 2
        se = sqrt(2 * pbar * (1 - pbar) / n)
        if se > 0 and abs(b - a) / se > norm.ppf(1 - ALPHA / 2):
            hits += 1
    return hits / sims, 0.0


def main() -> None:
    out: dict = {"status": "D21_design_only", "no_causal_claim": True,
                 "assumptions": {"alpha": ALPHA, "power_target": POWER, "p0": P0,
                                 "randomization": "player-level 1:1", "test": "two-sided two-proportion z"}}
    scenarios = {}
    for delta in (0.02, 0.03, 0.05):
        n = n_per_arm(P0, delta)
        pw, _ = simulate(P0, delta, n)
        scenarios[f"+{int(delta*100)}pp"] = {
            "n_per_arm_analytic": n, "total_players": 2 * n,
            "monte_carlo_power": round(pw, 3)}
    out["A_basic_sample_size"] = scenarios
    null_pw, _ = simulate(P0, 0.0, n_per_arm(P0, 0.02), SIM)
    out["A_basic_sample_size"]["type_I_error_at_n_for_2pp"] = round(null_pw, 3)

    # 聚类设计效应：每人 m 局、组内相关 ICC
    cluster = {}
    for m in (2, 3, 5):
        row = {}
        for icc in (0.05, 0.10, 0.20):
            de = 1 + (m - 1) * icc
            n = n_per_arm(P0, 0.02)
            row[f"icc_{icc}"] = {"design_effect": round(de, 3),
                                  "n_players_per_arm": int(ceil(n * de)),
                                  "total_games_per_arm": int(ceil(n * de)) * m}
        cluster[f"games_per_player_{m}"] = row
    out["B_cluster_adjustment_for_2pp"] = cluster

    # 采纳率稀释：ITT 效应 = 采纳率 × 条件效应
    dil = {}
    for adopt in (0.3, 0.5, 0.7):
        itt = 0.02 * adopt
        n2 = n_per_arm(P0, itt)
        dil[f"adoption_{int(adopt*100)}pct"] = {
            "itt_effect_if_conditional_2pp": round(itt, 4),
            "n_per_arm_to_detect_that_itt": n2}
    out["C_adoption_dilution"] = dil

    # 数据可得性审计：能否从离线数据估计基线/ICC
    r = pd.read_parquet(DATA / "camp_player_roles.parquet")
    r = r[r.groupby("game_key").game_key.transform("size") == 10]
    pg = r.groupby("player_hash").agg(n=("won", "size"), w=("won", "mean"))
    multi = pg[pg.n >= 2]
    obs_var = float(multi.w.var())
    exp_var = float((multi.w * (1 - multi.w) / multi.n).mean())
    out["D_offline_baseline_audit"] = {
        "execution_games": int(r.game_key.nunique()),
        "win_rate": round(float(r.won.mean()), 4),
        "players": int(pg.shape[0]),
        "players_ge2_games": int(multi.shape[0]),
        "observed_winrate_var": round(obs_var, 5),
        "binomial_expected_var": round(exp_var, 5),
        "overdispersion_ratio": round(obs_var / exp_var, 3) if exp_var else None,
        "note": "离线只能估基线/离散度；无法随机化，不能替代 RCT"}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out["A_basic_sample_size"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
