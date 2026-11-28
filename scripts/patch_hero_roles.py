"""Fill the unknown hero roles from the Camp/赛训 knowledge base.

`data/processed/heroes.parquet` assigns each hero a single role derived from the
2026 KPL player data.  Heroes that never appear in that data end up as
``unknown`` -- 30 of 133, which is 6.6% of all historical picks and 7.9% of bans.
The role-composition features (v28/v29) count roles per team from the draft
prefix, so an unknown-role pick contributes nothing and both ``own_role_missing``
and the denial term silently go wrong for those decisions.

The knowledge base workbook (path via ``KPL_KB_BOOK``)
carries a mechanism-based default role for all 133 heroes, with identical
hero ids and names (verified: 133/133 joined, 0 name mismatches).  This script
fills **only** the unknown rows -- the 88 heroes whose KPL-usage role already
matches, and the 12 that differ because KPL uses them off-role (e.g. 廉颇 游走),
are left untouched.

Writes the patched parquet plus ``data/processed/hero_role_patch.json`` as
provenance, and keeps ``heroes_before_role_patch.parquet`` as a backup.

Usage
-----
    python scripts/patch_hero_roles.py --dry-run
    python scripts/patch_hero_roles.py
"""

from __future__ import annotations
import os

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

ROLES = {"对抗路", "打野", "中路", "发育路", "游走"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--heroes", type=Path, default=Path("data/processed/heroes.parquet"))
    ap.add_argument("--kb", type=Path, default=(
        Path(os.environ.get("KPL_KB_ROOT", "external_kb"))
        / os.environ.get("KPL_KB_BOOK", "hero_role_labels.xlsx")))
    ap.add_argument("--patch-json", type=Path,
                    default=Path("data/processed/hero_role_patch.json"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    heroes = pd.read_parquet(args.heroes)
    heroes["hero_id"] = heroes["hero_id"].astype(int)
    kb = pd.read_excel(args.kb, sheet_name="133英雄赛事标签")
    kb = kb[["英雄ID", "英雄名称", "默认分路", "可选分路"]].dropna(subset=["英雄ID"])
    kb["英雄ID"] = kb["hero_id"] = kb["英雄ID"].astype(int)
    default_role = dict(zip(kb["英雄ID"], kb["默认分路"].astype(str).str.strip()))

    bad = {h: r for h, r in default_role.items() if r not in ROLES}
    if bad:
        raise SystemExit(f"unexpected role labels in KB: {bad}")

    filled = []
    out = heroes.copy()
    for i, row in heroes.iterrows():
        role = str(row["role"]).strip()
        if role in ROLES:
            continue
        new = default_role.get(int(row["hero_id"]))
        if new is None:
            continue
        filled.append({"hero_id": int(row["hero_id"]), "hero": row["hero_name"],
                       "old": role, "new": new})
        out.at[i, "role"] = new

    print(f"unknown before: {len(filled) + (heroes['role'].eq('unknown').sum() - len(filled))}")
    print(f"filled: {len(filled)}")
    for f in filled[:12]:
        print(f"  {f['hero']:8s} unknown -> {f['new']}")
    print("\nrole distribution after:")
    print(out["role"].value_counts().to_string())

    if args.dry_run:
        print("\n[dry-run] nothing written")
        return

    backup = args.heroes.with_name("heroes_before_role_patch.parquet")
    if not backup.exists():
        shutil.copy2(args.heroes, backup)
        print(f"\n[backup] {backup}")
    out.to_parquet(args.heroes, index=False)
    args.patch_json.write_text(json.dumps({
        "source": str(args.kb),
        "rule": "fill only role=='unknown' with the KB 默认分路; keep KPL-usage roles",
        "n_filled": len(filled),
        "filled": filled,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {args.heroes}\n[patch] {args.patch_json}")


if __name__ == "__main__":
    main()
