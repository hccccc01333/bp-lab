"""A: does the official 4-bar hero table agree with our 19-dim capability matrix?

The v31 capability features are built on `data/kb/hero_capabilities_133.csv`, which
is a hand-curated 0/1 matrix.  `data/kb/hero_abilities_official.csv` is an
independent source: pvp.qq.com publishes four 0-100 bars per hero (生存/攻击/技能
效果/上手难度).  If the two agree, the matrix is measuring something real; if they
are uncorrelated, the +3.6pp November gain of v31 is more likely "any extra column"
than a real capability signal.

Expected mapping (a priori):
    生存能力    ~ 前排 + 承伤 + 续航
    攻击伤害    ~ 爆发 + 持续输出
    技能效果    ~ 控制 + 团队增益 + 开团
    上手难度    ~ 机动 + 切入   (harder heroes tend to be mobility/assassin types)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.stdout.reconfigure(encoding="utf-8")

CAPS = Path("data/kb/hero_capabilities_133.csv")
OFF = Path("data/kb/hero_abilities_official.csv")
OUT = Path("reports/capability_vs_official.json")

cap = pd.read_csv(CAPS)
off = pd.read_csv(OFF)
cap["hero_id"] = cap["hero_id"].astype(int)
off["hero_id"] = off["hero_id"].astype(int)

cap_cols = [c for c in cap.columns if c not in
            ("hero_id", "hero_name", "默认分路", "default_role", "默认主分类",
             "default_style", "<2", "<3")]
cap_cols = [c for c in cap_cols if pd.api.types.is_numeric_dtype(cap[c])]
print("capability dims:", cap_cols)

bars = ["生存能力", "攻击伤害", "技能效果", "上手难度"]
missing = [b for b in bars if b not in off.columns]
if missing:
    raise SystemExit(f"missing official bars: {missing}")

m = cap[["hero_id"] + cap_cols].merge(off[["hero_id"] + bars], on="hero_id", how="inner")
print(f"joined heroes: {len(m)}")

report = {"n_heroes": len(m), "capability_dims": cap_cols, "pairs": {}, "composites": {}}
rho_grid = np.zeros((len(cap_cols), len(bars)))
p_grid = np.zeros_like(rho_grid)
for i, c in enumerate(cap_cols):
    for j, b in enumerate(bars):
        rho, p = spearmanr(m[c], m[b], nan_policy="omit")
        rho_grid[i, j], p_grid[i, j] = rho, p
        report["pairs"][f"{c}~{b}"] = {"spearman": float(rho), "p": float(p)}
for j, b in enumerate(bars):
    print(f"\n== {b}")
    for i, c in enumerate(cap_cols):
        print(f"   {c:8s} rho={rho_grid[i, j]:+.3f} p={p_grid[i, j]:.2e}")

# a-priori composite expectations
composites = {
    "生存能力": ["前排", "承伤", "续航"],
    "攻击伤害": ["爆发", "持续输出"],
    "技能效果": ["控制", "团队增益", "开团"],
    "上手难度": ["机动", "切入"],
}
print("\n== a-priori composites (mean of the named capability bits) ==")
for bar, names in composites.items():
    names = [n for n in names if n in cap_cols]
    if not names:
        continue
    score = m[names].mean(axis=1)
    rho, p = spearmanr(score, m[bar], nan_policy="omit")
    report["composites"][bar] = {"dims": names, "spearman": float(rho), "p": float(p)}
    print(f"  {bar:6s} ~ mean({'/'.join(names)})  rho={rho:+.3f} p={p:.2e}")

# how many heroes have all-zero capability rows (a matrix-quality check)
zero_rows = int((m[cap_cols].sum(axis=1) == 0).sum())
report["all_zero_capability_heroes"] = zero_rows
print(f"\nheroes with an all-zero capability row: {zero_rows}")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[out] {OUT}")
