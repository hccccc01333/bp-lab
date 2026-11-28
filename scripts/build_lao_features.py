"""Build the LAO five-attribute table (E/T/C/V/F) for the 133 heroes.

Source: 零猫《KPL 基础研究方向》(2026) assigns every hero to one of twelve career
paths (TCP) and publishes a 12x5 standard table of macro attributes
(输出 E / 坦度 T / 控制 C / 速率 V / 功能 F).  This script encodes that table and
maps our own twelve `train_style` classes onto it.

Mapping (11 of 12 are 1:1, 战野 has no LAO lane and borrows 坦野, the closest
warrior-jungler archetype):

    train_style   LAO lane
    坦边          1-1 坦边
    战边          1-2 战边
    刺野          2-1 野核 (assassin jungler)
    坦野 / 战野   2-2 坦野 (fighter jungler)
    法核          3-1 炮台法师 (poke mage)
    工具人        3-2 工具人法师 (utility mage)
    呆射          4-1 呆射 (immobile marksman)
    游射          4-2 游射 (mobile marksman)
    开团辅        5-1 硬辅 (engage support)
    保护辅        5-2 软辅 (protective/enchanter support)
    功能辅        5-3 功能辅 (utility support)

Output: data/kb/hero_lao_133.csv  (hero_id, hero_name, train_style, lao_lane, E, T, C, V, F)

Usage
-----
    python scripts/build_lao_features.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# 零猫 LAO 法则十二分路标准值 (E, T, C, V, F)
LAO = {
    "1-1": ("坦边", (0.5, 1.5, 0.5, 0.5, 0.0)),
    "1-2": ("战边", (1.0, 1.0, 0.5, 1.0, 0.5)),
    "2-1": ("野核", (1.5, 0.5, 0.0, 1.5, 0.0)),
    "2-2": ("坦野", (0.5, 1.5, 1.0, 0.5, 1.0)),
    "3-1": ("炮台法师", (1.0, 0.5, 0.5, 1.0, 0.5)),
    "3-2": ("工具人法师", (0.5, 0.5, 1.5, 1.0, 1.5)),
    "3-3": ("法刺", (1.5, 0.5, 0.5, 1.0, 0.5)),
    "4-1": ("呆射", (2.0, 0.5, 0.0, 0.5, 0.0)),
    "4-2": ("游射", (1.5, 0.5, 0.0, 1.0, 0.5)),
    "5-1": ("硬辅", (0.5, 2.0, 1.5, 0.5, 1.0)),
    "5-2": ("软辅", (0.5, 1.0, 0.5, 1.0, 1.5)),
    "5-3": ("功能辅", (0.5, 1.0, 1.5, 1.0, 2.0)),
}

STYLE_TO_LANE = {
    "坦边": "1-1",
    "战边": "1-2",
    "刺野": "2-1",
    "坦野": "2-2",
    "战野": "2-2",      # no LAO lane; closest warrior-jungler archetype
    "法核": "3-1",
    "工具人": "3-2",
    "法刺": "3-3",
    "呆射": "4-1",
    "游射": "4-2",
    "开团辅": "5-1",
    "保护辅": "5-2",
    "功能辅": "5-3",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roles", type=Path, default=Path("data/kb/hero_roles_133.csv"))
    ap.add_argument("--out", type=Path, default=Path("data/kb/hero_lao_133.csv"))
    args = ap.parse_args()

    roles = pd.read_csv(args.roles)
    missing_styles = sorted(set(roles["train_style"].fillna("")) - set(STYLE_TO_LANE))
    if missing_styles:
        raise SystemExit(f"unmapped train_style values: {missing_styles}")

    rows = []
    for _, r in roles.iterrows():
        lane = STYLE_TO_LANE[str(r["train_style"])]
        name, (e, t, c, v, f) = LAO[lane]
        rows.append({
            "hero_id": int(r["hero_id"]),
            "hero_name": r["hero_name"],
            "train_style": r["train_style"],
            "lao_lane": lane,
            "lao_lane_name": name,
            "E": e, "T": t, "C": c, "V": v, "F": f,
        })
    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, encoding="utf-8-sig")

    print(f"[out] {args.out}  rows={len(out)}")
    print("\nlane distribution:")
    print(out["lao_lane"].value_counts().sort_index().to_string())
    print("\nattribute means:")
    print(out[["E", "T", "C", "V", "F"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
