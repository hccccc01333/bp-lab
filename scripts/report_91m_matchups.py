"""Render a human-readable 91m peak-ladder matchup report.

Reads ``data/processed/91m/matchup_matrix.npz`` (built by
``fetch_91m_matchups.py``) and writes Markdown tables of the strongest and
weakest same-role matchups for KPL-relevant heroes.

The matrix is side-adjusted: for an unordered pair (a, b), ``combined_win`` is
a's win rate across both blue and red sides.  Only cells with at least
``--min-n`` games are shown.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ROLE_ORDER = ["对抗路", "中路", "发育路", "打野", "游走"]
ROLE_CID = {role: i + 1 for i, role in enumerate(ROLE_ORDER)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/processed/91m/matchup_matrix.npz")
    ap.add_argument("--pools", type=Path, default=ROOT / "data/processed/91m/matchup_raw/role_pools.json")
    ap.add_argument("--heroes", type=Path, default=ROOT / "data/processed/heroes.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/91m_matchups.md")
    ap.add_argument(
        "--residual",
        type=Path,
        default=None,
        help="optional residual NPZ; when set, show residual instead of raw win rate",
    )
    ap.add_argument("--min-n", type=int, default=200)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--heroes-per-role", type=int, default=8)
    args = ap.parse_args()

    z = np.load(args.matrix, allow_pickle=False)
    hero_ids = [int(x) for x in z["hero_ids"]]
    hidx = {h: i for i, h in enumerate(hero_ids)}
    role_names = [str(x) for x in z["role_names"]]
    combined = z["combined_win"]
    combined_n = z["combined_n"]
    metric = combined
    metric_label = "胜率"
    metric_fmt = "{:.1%}"
    intro = [
        "# 91m 巅峰千强同分路对位表",
        "",
        "> 数据：`getExplorer`，单英雄过滤，同分路双向合并；",
        "> 胜率 = 该英雄在蓝+红两边的合计胜率，已抵消一部分边侧优势。",
        f"> 只展示样本量 ≥ {args.min_n} 的对位。",
        "",
    ]
    if args.residual is not None and args.residual.exists():
        residual = np.load(args.residual, allow_pickle=False)["residual_win"]
        if residual.shape == combined.shape:
            metric = residual
            metric_label = "残差"
            metric_fmt = "{:+.1%}"
            intro = [
                "# 91m 巅峰千强同分路对位残差表",
                "",
                "> 数据：`getExplorer`，同分路双向合并；",
                "> 残差 = 实际胜率 − 英雄强度预测胜率（logit 加性模型）。",
                f"> 只展示样本量 ≥ {args.min_n} 的对位。",
                "",
            ]

    pools = json.loads(args.pools.read_text(encoding="utf-8"))
    names: dict[int, str] = {}
    for pool in pools.values():
        for h in pool:
            names[int(h["hero_id"])] = h["hero_name"]

    heroes = pd.read_parquet(args.heroes)
    kpl_rank = heroes.set_index("hero_id")["n_picks_2025_26"].to_dict()
    hero_role = heroes.set_index("hero_id")["role"].to_dict()

    lines = list(intro)

    for role in ROLE_ORDER:
        if role not in role_names:
            continue
        r = role_names.index(role)
        pool = [int(h["hero_id"]) for h in pools[str(ROLE_CID[role])]]
        # KPL-relevant heroes in this role: highest 2025-26 pick count.
        candidates = [
            h for h in pool
            if h in hidx
            and kpl_rank.get(h, 0) > 0
            and hero_role.get(h) == role
        ]
        candidates.sort(key=lambda h: -kpl_rank.get(h, 0))
        candidates = candidates[: args.heroes_per_role]
        if not candidates:
            continue
        lines.append(f"## {role}")
        lines.append("")
        for hid in candidates:
            i = hidx[hid]
            rows = []
            for j, opp in enumerate(hero_ids):
                n = int(combined_n[r, i, j])
                if j == i or n < args.min_n or not np.isfinite(metric[r, i, j]):
                    continue
                rows.append((names.get(opp, str(opp)), n, float(metric[r, i, j])))
            if len(rows) < 3:
                continue
            rows.sort(key=lambda x: -x[2])
            best = rows[: args.top_k]
            worst = rows[-args.top_k :][::-1]
            if len(rows) < 2 * args.top_k:
                best_n = min(args.top_k, (len(rows) + 1) // 2)
                best = rows[:best_n]
                worst = rows[best_n:][::-1]
            lines.append(f"### {names.get(hid, hid)}（{role}，KPL 2025-26 出场 {int(kpl_rank.get(hid, 0))}）")
            lines.append("")
            lines.append(f"| 好打 | 对局数 | {metric_label} | 难打 | 对局数 | {metric_label} |")
            lines.append("|---|---:|---:|---|---:|---:|")
            for k in range(args.top_k):
                b = best[k] if k < len(best) else ("", "", "")
                w = worst[k] if k < len(worst) else ("", "", "")
                btxt = f"{b[0]} | {b[1]} | {metric_fmt.format(b[2])}" if b[0] else " | | "
                wtxt = f"{w[0]} | {w[1]} | {metric_fmt.format(w[2])}" if w[0] else " | | "
                lines.append(f"| {btxt} | {wtxt} |")
            lines.append("")
    lines.append("")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.out} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
