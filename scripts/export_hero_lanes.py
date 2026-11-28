"""Export the multi-lane map from the hero knowledge base and check coverage."""

import os
import json
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
SRC = Path(os.environ.get("KPL_KB_ROOT", "external_kb")) / os.environ.get("KPL_KB_PROFILES", "hero_profiles.jsonl")
OUT = Path("data/kb/hero_lanes_143.csv")

rows = []
for line in SRC.open(encoding="utf-8", errors="ignore"):
    rec = json.loads(line)
    lanes = rec.get("lanes") or []
    raw_id = rec["hero_id"]
    try:
        hero_id = int(raw_id)
    except (TypeError, ValueError):
        hero_id = -1            # event-only identities (9 of them) have string ids
    rows.append({
        "hero_id": hero_id,
        "raw_id": str(raw_id),
        "name": rec.get("name"),
        "identity_kind": rec.get("identity_kind"),
        "lanes": "|".join(lanes),
        "n_lanes": len(lanes),
        "in_tencent_index": rec.get("in_tencent_hero_index"),
        "availability": rec.get("availability_scope"),
    })
df = pd.DataFrame(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT, index=False, encoding="utf-8-sig")
print(f"[out] {OUT} rows={len(df)}")
print("lane count distribution:")
print(df["n_lanes"].value_counts().sort_index().to_string())

ours = pd.read_parquet("data/processed/heroes.parquet")[["hero_id", "hero_name", "role"]]
ours["hero_id"] = ours["hero_id"].astype(int)
merged = ours.merge(df[["hero_id", "lanes", "n_lanes"]], on="hero_id", how="left")
print(f"\nour 124 heroes covered: {merged['lanes'].notna().sum()}/{len(merged)}")
print("missing:", merged[merged["lanes"].isna()]["hero_name"].tolist()[:10])
print("\nheroes with >1 lane:", int((merged["n_lanes"] > 1).sum()))
print(merged[merged["n_lanes"] > 1][["hero_name", "role", "lanes"]].head(10).to_string(index=False))
