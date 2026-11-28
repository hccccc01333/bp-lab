# -*- coding: utf-8 -*-
"""D15 helper: probe 2026 KPL game structure and KB encoding (read-only)."""
from __future__ import annotations
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd
from collections import Counter

BASE = ROOT / "dapan_bp" / "data" / "processed"
g = pd.read_parquet(BASE + r"\games.parquet")
g26 = g[g.year == 2026].copy().sort_values("date").reset_index(drop=True)
print("year counts:", g.year.value_counts().sort_index().to_dict())
print("2026 games:", len(g26), "date", g26.date.min(), "->", g26.date.max())
print("stages:", g26.stage.value_counts().to_dict())
print("ban_count values:", g26.ban_count.value_counts().to_dict())
print("len bans_blue:", Counter(len(x) for x in g26.bans_blue))
print("len bans_red:", Counter(len(x) for x in g26.bans_red))
print("len picks_blue:", Counter(len(x) for x in g26.picks_blue))
print("len picks_red:", Counter(len(x) for x in g26.picks_red))
print("sample bans:", list(g26.bans_blue.iloc[0]), list(g26.bans_red.iloc[0]))
print("sample picks:", list(g26.picks_blue.iloc[0]), list(g26.picks_red.iloc[0]))
print("sample names:", list(g26.picks_blue_names.iloc[0]), list(g26.bans_blue_names.iloc[0]))

sys.path.insert(0, str(ROOT / "dapan_bp" / "scripts"))
from d3_common import load_hero_kb
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
kb = load_hero_kb()
print("KB sample names:", [(h, kb['name_by_id'].get(h)) for h in [105, 106, 107, 108, 525, 509]])
print("counters edges:", len(kb['counters']), "partner edges:", len(kb['partner']))
pr = pd.read_parquet(BASE + r"\dapan_prior.parquet")
print("prior peak_ban_rate describe:", pr.peak_ban_rate.describe().to_dict())
print("prior peak_t_rank counts:", pr.peak_t_rank.value_counts().to_dict())
print("prior api times:", pr.peak_api_update_time.unique())
pr2 = pd.read_parquet(BASE + r"\dapan_prior_20261105.parquet")
print("prior2 api times:", pr2.peak_api_update_time.unique())
m = pr.merge(pr2, on='hero_id', suffixes=('_a','_b'))
print("ban rate rho two snapshots:", m.peak_ban_rate_a.corr(m.peak_ban_rate_b, method='spearman'))
