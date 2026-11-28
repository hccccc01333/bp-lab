# -*- coding: utf-8 -*-
"""D9 scratch probe 2: dump role/lane mapping details to a utf-8 scratch file."""
import os, glob, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
KB = ROOT / "dapan_bp" / "data" / "kb"
BASE = ROOT / "dapan_bp" / "data" / "processed"
ROOT = Path(__file__).resolve().parents[2]
out = []
def p(*a):
    out.append(" ".join(str(x) for x in a))

roles = pd.read_csv(os.path.join(KB, "hero_roles_133.csv"))
p("ROLES cols", list(roles.columns))
p("default_role values:", roles.default_role.value_counts(dropna=False).to_dict())
p("kpl_role values:", roles.kpl_role.value_counts(dropna=False).to_dict())
p("alt_roles non-null:", roles.alt_roles.notna().sum(), "sample:", roles[roles.alt_roles.notna()][["hero_name","default_role","alt_roles","kpl_role"]].head(12).to_dict("records"))
p("cases default_role != kpl_role:", roles[roles.default_role != roles.kpl_role][["hero_name","default_role","alt_roles","kpl_role"]].to_dict("records"))

lanes = pd.read_csv(os.path.join(KB, "hero_lanes_143.csv"))
p("LANES lanes values:", lanes.lanes.value_counts(dropna=False).to_dict())
p("LANES multi-lane rows:", lanes[lanes.lanes.str.contains("\\|", na=False)][["hero_id","name","lanes","n_lanes"]].to_dict("records"))

# check KPL-side games.parquet for kpl_role column
cands = glob.glob(os.path.join(ROOT, "**", "games.parquet"), recursive=True)
for c in cands:
    try:
        d = pd.read_parquet(c)
        p("KPL games file:", c, "cols_has_kpl_role:", "kpl_role" in d.columns,
          "ncols:", len(d.columns), "shape:", d.shape)
        if "kpl_role" in d.columns:
            p("   kpl_role values:", d.kpl_role.value_counts(dropna=False).head(10).to_dict())
    except Exception as e:
        p("ERR", c, e)

with open(os.path.join(str(ROOT / "dapan_bp" / "reports"), "d9_probe2_scratch.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("done", len(out), "lines")
