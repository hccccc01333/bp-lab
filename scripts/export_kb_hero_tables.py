"""Export the two small hero tables from the knowledge base into the repo.

The source workbook lives outside the repository (a Camp/赛训 knowledge base the
user downloaded), so two derived tables are versioned here instead:

``data/kb/hero_roles_133.csv``
    hero_id, hero_name, default_role, alt_roles, train_role, capability tags.
    ``train_role`` is the role the pipeline should use -- the KPL-usage role from
    ``data/processed/heroes.parquet`` when known, otherwise the KB default.

``data/kb/hero_capabilities_133.csv``
    the 19 binary capability columns (前排/承伤/开团/.../团队增益) keyed by
    hero_id.  These are mechanism priors, not validated per-game facts.

Usage
-----
    python scripts/export_kb_hero_tables.py
"""

from __future__ import annotations
import os

import argparse
from pathlib import Path

import pandas as pd

KB_DIR = Path(os.environ.get("KPL_KB_ROOT", "external_kb"))
KB_BOOK = os.environ.get("KPL_KB_BOOK", "hero_role_labels.xlsx")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kb", type=Path, default=KB_DIR / KB_BOOK)
    ap.add_argument("--heroes", type=Path, default=Path("data/processed/heroes.parquet"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/kb"))
    args = ap.parse_args()

    heroes = pd.read_parquet(args.heroes)
    heroes["hero_id"] = heroes["hero_id"].astype(int)

    tags = pd.read_excel(args.kb, sheet_name="133英雄赛事标签")
    tags = tags[["英雄ID", "英雄名称", "默认分路", "可选分路", "默认赛训类型",
                 "英雄能力标签", "分类置信度", "赛事核验状态"]].dropna(subset=["英雄ID"])
    tags["英雄ID"] = tags["hero_id"] = tags["英雄ID"].astype(int)
    roles = tags.merge(heroes[["hero_id", "role"]], on="hero_id", how="left")
    role_csv = pd.DataFrame({
        "hero_id": roles["hero_id"],
        "hero_name": roles["英雄名称"],
        "default_role": roles["默认分路"].astype(str).str.strip(),
        "alt_roles": roles["可选分路"].fillna("").astype(str),
        "kpl_role": roles["role"].fillna("unknown").astype(str),
        "train_role": roles["role"].where(roles["role"] != "unknown",
                                          roles["默认分路"].astype(str).str.strip()),
        "train_style": roles["默认赛训类型"].fillna("").astype(str),
        "capability_tags": roles["英雄能力标签"].fillna("").astype(str),
        "confidence": roles["分类置信度"].fillna("").astype(str),
        "verification": roles["赛事核验状态"].fillna("").astype(str),
    })

    cap = pd.read_excel(args.kb, sheet_name="能力矩阵_0-1")
    cap.columns = [str(c).strip() for c in cap.columns]
    cap = cap.rename(columns={"hero_id": "hero_id", "英雄": "hero_name",
                              "默认分路": "default_role", "默认主分类": "default_style"})
    cap["hero_id"] = cap["hero_id"].astype(int)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    role_csv.to_csv(args.out_dir / "hero_roles_133.csv", index=False, encoding="utf-8-sig")
    cap.to_csv(args.out_dir / "hero_capabilities_133.csv", index=False, encoding="utf-8-sig")
    print(f"[out] {args.out_dir / 'hero_roles_133.csv'}  rows={len(role_csv)}")
    print(f"[out] {args.out_dir / 'hero_capabilities_133.csv'}  rows={len(cap)}")
    print("\nrole split (train_role):")
    print(role_csv["train_role"].value_counts().to_string())
    print("\ncapability columns:", [c for c in cap.columns][4:])
    print("capability density:", round(float(cap.iloc[:, 4:].mean().mean()), 3))


if __name__ == "__main__":
    main()
