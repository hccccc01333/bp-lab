"""Combine the four jungle cross-role slices into one report.

Reads the residual NPZ files for jungle-vs-marksman / top / mid / support and
builds, for each KPL-relevant jungler, the strongest and weakest cross-role
residuals across all four opposing roles.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MATRICES = [
    ROOT / "data/processed/91m/cross_jungle_adc_residual.npz",
    ROOT / "data/processed/91m/cross_jungle_top_residual.npz",
    ROOT / "data/processed/91m/cross_jungle_mid_residual.npz",
    ROOT / "data/processed/91m/cross_jungle_support_residual.npz",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matrices", nargs="*", type=Path, default=DEFAULT_MATRICES)
    ap.add_argument("--heroes", type=Path, default=ROOT / "data/processed/heroes.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/91m_cross_jungle_summary.md")
    ap.add_argument("--min-n", type=int, default=500)
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--heroes-per-role", type=int, default=10)
    args = ap.parse_args()

    heroes = pd.read_parquet(args.heroes)
    names = heroes.set_index("hero_id")["hero_name"].to_dict()
    rank = heroes.set_index("hero_id")["n_picks_2025_26"].to_dict()
    role = heroes.set_index("hero_id")["role"].to_dict()

    cells: dict[int, list[tuple[str, str, int, float]]] = {}
    all_cells: list[tuple[float, str, str, str, int]] = []
    for path in args.matrices:
        if not path.exists():
            continue
        z = np.load(path, allow_pickle=False)
        a_ids = [int(x) for x in z["a_ids"]]
        b_ids = [int(x) for x in z["b_ids"]]
        res = z["residual_win"]
        n = z["n"]
        a_role = str(z["a_role"][0])
        b_role = str(z["b_role"][0])
        if a_role != "打野":
            continue
        for i, a in enumerate(a_ids):
            for j, b in enumerate(b_ids):
                if n[i, j] < args.min_n or not np.isfinite(res[i, j]):
                    continue
                v = float(res[i, j])
                cells.setdefault(a, []).append((b_role, names.get(b, str(b)), int(n[i, j]), v))
                all_cells.append((v, b_role, names.get(a, str(a)), names.get(b, str(b)), int(n[i, j])))

    jungle = [h for h in cells if role.get(h) == "打野"]
    jungle.sort(key=lambda h: -rank.get(h, 0))
    jungle = jungle[: args.heroes_per_role]

    lines = [
        "# 91m 跨分路：打野 × 四个位置",
        "",
        "> 残差 = 剔除双方英雄强度后的对位优势；正数=打野所在队伍表现更好。",
        (
            "> 跨分路是队伍级信号，不是纯对线；只展示样本量 ≥ "
            f"{args.min_n} 的对位。"
        ),
        "",
        "## 打野视角",
        "",
    ]
    for h in jungle:
        rows = sorted(cells[h], key=lambda x: -x[3])
        best = rows[: args.top_k]
        worst = rows[-args.top_k :][::-1]
        if len(rows) < 2 * args.top_k:
            best_n = min(args.top_k, (len(rows) + 1) // 2)
            best = rows[:best_n]
            worst = rows[best_n:][::-1]
        lines.append(f"### {names.get(h, h)}（KPL 2025-26 出场 {int(rank.get(h, 0))}）")
        lines.append("")
        lines.append("| 好打 | 位置 | 对局数 | 残差 | 难打 | 位置 | 对局数 | 残差 |")
        lines.append("|---|---|---:|---:|---|---|---:|---:|")
        for k in range(args.top_k):
            b = best[k] if k < len(best) else ("", "", "", "")
            w = worst[k] if k < len(worst) else ("", "", "", "")
            btxt = f"{b[1]} | {b[0]} | {b[2]} | {b[3]:+.1%}" if b[0] else " | | | "
            wtxt = f"{w[1]} | {w[0]} | {w[2]} | {w[3]:+.1%}" if w[0] else " | | | "
            lines.append(f"| {btxt} | {wtxt} |")
        lines.append("")

    all_cells.sort(key=lambda x: -abs(x[0]))
    lines.append("## 最一边倒的跨分路残差")
    lines.append("")
    lines.append("| 打野 | 对手 | 对手位置 | 对局数 | 残差 |")
    lines.append("|---|---|---|---:|---:|")
    for v, brole, a, b, n in all_cells[:15]:
        lines.append(f"| {a} | {b} | {brole} | {n} | {v:+.1%} |")
    lines.append("")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.out} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
