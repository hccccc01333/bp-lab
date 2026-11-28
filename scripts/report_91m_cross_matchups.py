"""Markdown report for a 91m cross-role matchup slice.

Reads the residual NPZ produced by ``build_matchup_residuals.py`` for the
jungle-vs-marksman matrix and lists, for KPL-relevant heroes, the opposing
role matchups with the strongest positive/negative residual.

Negative residual for a jungle hero means the marksman's team does better than
the heroes' individual strengths predict; the marksman table flips the sign.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--residual",
        type=Path,
        default=ROOT / "data/processed/91m/cross_jungle_adc_residual.npz",
    )
    ap.add_argument(
        "--pools",
        type=Path,
        default=ROOT / "data/processed/91m/cross_jungle_adc_raw/pools.json",
    )
    ap.add_argument("--heroes", type=Path, default=ROOT / "data/processed/heroes.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/91m_cross_jungle_adc.md")
    ap.add_argument("--min-n", type=int, default=500)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--heroes-per-role", type=int, default=6)
    args = ap.parse_args()

    z = np.load(args.residual, allow_pickle=False)
    a_ids = [int(x) for x in z["a_ids"]]
    b_ids = [int(x) for x in z["b_ids"]]
    residual = z["residual_win"]
    n = z["n"]
    a_role = str(z["a_role"][0])
    b_role = str(z["b_role"][0])
    pools = json.loads(args.pools.read_text(encoding="utf-8"))
    names: dict[int, str] = {}
    for pool in pools.values():
        for h in pool:
            names[int(h["hero_id"])] = h["hero_name"]

    heroes = pd.read_parquet(args.heroes)
    rank = heroes.set_index("hero_id")["n_picks_2025_26"].to_dict()
    role = heroes.set_index("hero_id")["role"].to_dict()

    def pick_heroes(ids: list[int], role_name: str) -> list[int]:
        rows = [h for h in ids if rank.get(h, 0) > 0 and role.get(h) == role_name]
        rows.sort(key=lambda h: -rank.get(h, 0))
        return rows[: args.heroes_per_role]

    def best_worst(hero_id: int, is_a: bool) -> list[tuple[str, int, float, float]]:
        rows = []
        if is_a:
            i = a_ids.index(hero_id)
            for j, other in enumerate(b_ids):
                if n[i, j] < args.min_n or not np.isfinite(residual[i, j]):
                    continue
                rows.append((names.get(other, str(other)), int(n[i, j]), float(residual[i, j])))
        else:
            j = b_ids.index(hero_id)
            for i, other in enumerate(a_ids):
                if n[i, j] < args.min_n or not np.isfinite(residual[i, j]):
                    continue
                rows.append((names.get(other, str(other)), int(n[i, j]), float(-residual[i, j])))
        rows.sort(key=lambda x: -x[2])
        return rows

    lines = [
        f"# 91m 跨分路对位：{a_role} ↔ {b_role}",
        "",
        "> 数据：`getExplorer`，每个 camp 只填 1 个英雄；正反双向合并。",
        "> 表中是**剔除英雄强度后的对位残差**：正数=比英雄本身强度预测得更好。",
        (
            "> 跨分路是队伍级胜率，不是纯对线；只展示样本量 ≥ "
            f"{args.min_n} 的对位。"
        ),        "",
    ]
    for title, ids, is_a, role_name in (
        (a_role, a_ids, True, a_role),
        (b_role, b_ids, False, b_role),
    ):
        lines.append(f"## {title}")
        lines.append("")
        for hid in pick_heroes(ids, role_name):
            rows = best_worst(hid, is_a)
            if len(rows) < 3:
                continue
            best = rows[: args.top_k]
            worst = rows[-args.top_k :][::-1]
            if len(rows) < 2 * args.top_k:
                best_n = min(args.top_k, (len(rows) + 1) // 2)
                best = rows[:best_n]
                worst = rows[best_n:][::-1]
            lines.append(f"### {names.get(hid, hid)}（KPL 2025-26 出场 {int(rank.get(hid, 0))}）")
            lines.append("")
            lines.append("| 残差好打 | 对局数 | 残差 | 残差难打 | 对局数 | 残差 |")
            lines.append("|---|---:|---:|---|---:|---:|")
            for k in range(args.top_k):
                b = best[k] if k < len(best) else ("", "", "")
                w = worst[k] if k < len(worst) else ("", "", "")
                btxt = f"{b[0]} | {b[1]} | {b[2]:+.1%}" if b[0] else " | | "
                wtxt = f"{w[0]} | {w[1]} | {w[2]:+.1%}" if w[0] else " | | "
                lines.append(f"| {btxt} | {wtxt} |")
            lines.append("")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.out} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
