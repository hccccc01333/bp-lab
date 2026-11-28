"""Pre-registered test: does combo value explain expert picks BEYOND popularity?

Protocol: docs/agent_combo_expert_alignment_prereg.md
This is NOT a rerun of A2.  It tests the previously untested confound question.

Outputs
-------
reports/expert_alignment.json / .md
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from kplbp.paths import GAMES_PARQUET, PROCESSED_DIR, REPORTS_DIR  # noqa: E402

LABELS = PROCESSED_DIR / "combo_counterfactual_labels.parquet"
LEAGUES_2026 = ("20260002", "20260003", "20260004")
ALPHA = 0.05 / 4
LOW_Q, HIGH_Q = 100 * ALPHA / 2, 100 * (1 - ALPHA / 2)


def build_decisions(label_path: Path = LABELS) -> pd.DataFrame:
    labels = pd.read_parquet(label_path)
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[games.league_id.astype(str).isin(LEAGUES_2026)]
    games = games[games.picks_blue.map(lambda x: len(x) == 5) & games.picks_red.map(lambda x: len(x) == 5)]

    pop = Counter(
        int(h)
        for row in games.itertuples(index=False)
        for h in list(row.picks_blue) + list(row.picks_red)
    )
    league = dict(zip(games.battle_id, games.league_id.astype(str)))

    rows = []
    for (bid, side, pos), grp in labels.groupby(["battle_id", "side", "position"]):
        original = int(grp.original_hero.iloc[0])
        cand_ids = [int(h) for h in grp.candidate_hero.unique()]
        heroes = [original] + [h for h in cand_ids if h != original]
        vals = [float(grp.original_value.iloc[0])]
        val_map = dict(zip(grp.candidate_hero.astype(int), grp.candidate_value))
        vals += [float(val_map[h]) for h in heroes[1:]]
        pops = [float(pop.get(h, 0)) for h in heroes]
        if len(heroes) < 3:
            continue
        vc, pc = np.array(vals), np.array(pops)
        if np.std(vc) < 1e-9 or np.std(pc) < 1e-9:
            continue
        zc = (vc - vc.mean()) / vc.std()
        zp = (pc - pc.mean()) / pc.std()
        rows.append(
            {
                "battle_id": bid,
                "side": side,
                "position": pos,
                "z_combo": float(zc[0]),
                "z_pop": float(zp[0]),
                "combo_rank": float((vc > vc[0]).mean()),
                "pop_rank": float((pc > pc[0]).mean()),
                "league": league.get(bid, "unknown"),
            }
        )
    return pd.DataFrame(rows)


def intercept(zc: np.ndarray, zp: np.ndarray) -> float:
    X = np.column_stack([np.ones(len(zp)), zp])
    beta = np.linalg.lstsq(X, zc, rcond=None)[0]
    return float(beta[0])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", type=Path, default=LABELS)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    d = build_decisions(args.labels)
    print(f"[align] decisions={len(d)} games={d.battle_id.nunique()} leagues={d.league.unique()}", flush=True)

    zc, zp = d["z_combo"].to_numpy(), d["z_pop"].to_numpy()
    corr = float(np.corrcoef(zc, zp)[0, 1])
    b0 = intercept(zc, zp)
    d5 = float(zc.mean())

    # D4 (diagnostic): decisions where coach did NOT pick the most popular hero
    sub = d[d["pop_rank"] > 0]
    d4 = float((sub["combo_rank"] > sub["pop_rank"]).mean()) if len(sub) else float("nan")

    # cluster bootstrap by tournament
    rng = np.random.default_rng(args.seed)
    clusters = d["league"].astype(str).to_numpy()
    uniq = np.unique(clusters)
    idx = {c: np.flatnonzero(clusters == c) for c in uniq}
    boot_b0, boot_d5 = [], []
    for _ in range(args.bootstrap):
        ii = np.concatenate([idx[c] for c in rng.choice(uniq, size=len(uniq), replace=True)])
        boot_b0.append(intercept(zc[ii], zp[ii]))
        boot_d5.append(float(zc[ii].mean()))
    lo, hi = float(np.percentile(boot_b0, LOW_Q)), float(np.percentile(boot_b0, HIGH_Q))

    d1 = bool(b0 > 0 and lo > 0)
    d2 = bool(abs(corr) < 0.90)
    d3 = bool(len(d) >= 2000 and d.battle_id.nunique() >= 300)

    result = {
        "protocol": "docs/agent_combo_expert_alignment_prereg.md",
        "n_decisions": int(len(d)), "n_games": int(d.battle_id.nunique()),
        "n_clusters": int(len(uniq)),
        "D1": {"intercept": b0, "ci_9875": [lo, hi], "pass": d1},
        "D2": {"corr_zcombo_zpop": corr, "threshold": 0.90, "pass": d2},
        "D3": {"n_decisions": int(len(d)), "n_games": int(d.battle_id.nunique()), "pass": d3},
        "D4_diagnostic": {"rate_combo_rank_gt_pop_rank_when_not_top_pop": d4, "n": int(len(sub))},
        "D5_diagnostic": {"unconditional_z_combo_mean": d5, "n_boot": args.bootstrap},
        "PASS": bool(d1 and d2 and d3),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    # Only the canonical combo labels own the main report path.  Any other
    # label set (e.g. an exploratory process-value table) writes to a sidecar
    # so it can never silently overwrite the preregistered protocol result.
    if args.labels.resolve() == LABELS.resolve():
        json_path = REPORTS_DIR / "expert_alignment.json"
        md_path = REPORTS_DIR / "expert_alignment.md"
    else:
        suffix = args.labels.stem
        json_path = REPORTS_DIR / f"expert_alignment_{suffix}.json"
        md_path = REPORTS_DIR / f"expert_alignment_{suffix}.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# 组合价值 vs 专家决策：去热度混杂检验", "",
        "> 协议：`docs/agent_combo_expert_alignment_prereg.md`。",
        "> 这不是重跑 A2；检验的是 A2 是否只是热度混杂。",
        f"> 决策 {len(d):,} 组 / {d.battle_id.nunique():,} 局 / {len(uniq)} 赛事。",
        "",
        "| 判据 | 点估计 | 98.75% CI | 阈值 | 结果 |",
        "|---|---:|---|---|---|",
        f"| D1 控制热度后截距 | {b0:+.5f} | [{lo:+.5f}, {hi:+.5f}] | >0 且下界>0 | {'PASS' if d1 else 'FAIL'} |",
        f"| D2 z_combo/z_pop 相关性 | {corr:+.4f} | — | |r|<0.90 | {'PASS' if d2 else 'FAIL'} |",
        f"| D3 覆盖 | {len(d):,} 组 / {d.battle_id.nunique():,} 局 | — | ≥2000 / ≥300 | {'PASS' if d3 else 'FAIL'} |",
        "",
        "## 辅助诊断（不参与判定）", "",
        f"- D4 教练没选最热门英雄时，combo 排名高于热度排名的比例：{d4:.3f}（n={len(sub):,}）",
        f"- D5 无条件 z_combo 均值（旧 A2 的连续版本）：{d5:+.5f}",
        "",
        f"**结果：{'PASS' if result['PASS'] else 'FAIL'}**", "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[align] wrote {json_path} / {md_path}", flush=True)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
