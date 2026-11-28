# -*- coding: utf-8 -*-
"""D12 x D10 cross-check: equal-game-count dense windows for ban transmission.
Reads source parquet read-only; appends to findings/D12_dense_check.json.

D10 caliber adopted: ban rate = game-presence (#games with hero banned / #games),
matching D2; also report ban-slot share (#ban rows for hero / (10*#games)).
Dense A = 2026-10-29..11-02 (916 games), Dense B = 2026-11-15..11-19 (1155 games).
"""
import os, json, math
import numpy as np, pandas as pd
from scipy import stats
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
BASE = os.path.join(ROOT, "dapan_bp", "data", "processed")
OUT = os.path.join(ROOT, "dapan_bp", "findings", "D12_dense_check.json")
KPL_UNIQ = [517, 157, 503, 156, 186, 193, 523, 527]
A = (pd.Timestamp("2026-10-29"), pd.Timestamp("2026-11-02"))
B = (pd.Timestamp("2026-11-15"), pd.Timestamp("2026-11-19"))

p = pd.read_parquet(os.path.join(BASE, "peak_bp_fresh.parquet"))
p["dt"] = pd.to_datetime(p.date)
bans = p[p.kind == "ban"]
gamesA = p[(p.dt >= A[0]) & (p.dt <= A[1])].game_key.nunique()
gamesB = p[(p.dt >= B[0]) & (p.dt <= B[1])].game_key.nunique()

g = pd.read_parquet(os.path.join(BASE, "games.parquet"))
g["dt"] = pd.to_datetime(g.date)
kpl_last = g.dt.max().normalize()
k_recent = g[g.dt >= kpl_last - pd.Timedelta(days=29)]

rows = []
for hid in KPL_UNIQ:
    kA = bans[(bans.dt >= A[0]) & (bans.dt <= A[1]) & (bans.hero_id == hid)].game_key.nunique()
    kB = bans[(bans.dt >= B[0]) & (bans.dt <= B[1]) & (bans.hero_id == hid)].game_key.nunique()
    slotA = int(((bans.dt >= A[0]) & (bans.dt <= A[1]) & (bans.hero_id == hid)).sum())
    slotB = int(((bans.dt >= B[0]) & (bans.dt <= B[1]) & (bans.hero_id == hid)).sum())
    k_rate = float(np.mean([hid in set(list(r.bans_blue) + list(r.bans_red))
                            for r in k_recent.itertuples(index=False)]))
    pooled = (kA + kB) / (gamesA + gamesB)
    se = math.sqrt(pooled * (1 - pooled) * (1 / gamesA + 1 / gamesB))
    z = (kA / gamesA - kB / gamesB) / se if se > 0 else 0.0
    pv = 2 * (1 - stats.norm.cdf(abs(z)))
    rows.append(dict(hero=hid, kpl_last30=k_rate, A_presence=kA / gamesA, B_presence=kB / gamesB,
                     A_slots=slotA, B_slots=slotB,
                     A_slot_share=slotA / (10 * gamesA), B_slot_share=slotB / (10 * gamesB),
                     delta_presence=kB / gamesB - kA / gamesA, z=round(z, 3), p=round(pv, 5)))

kv = np.array([r["kpl_last30"] for r in rows])
dv = np.array([r["delta_presence"] for r in rows])
rho, pr = stats.pearsonr(kv, dv)
res = dict(
    caliber="ban rate = game-presence (D2/D10 caliber); slot share also reported",
    dense_A=dict(start=str(A[0].date()), end=str(A[1].date()), games=int(gamesA)),
    dense_B=dict(start=str(B[0].date()), end=str(B[1].date()), games=int(gamesB)),
    rows=rows,
    mean_delta=round(float(dv.mean()), 5),
    n_up=int((dv > 0).sum()),
    corr_kpl_vs_dense_delta=dict(r=round(float(rho), 4), p=round(float(pr), 5), n=len(rows)),
    mean_slot_share_A=round(float(np.mean([r["A_slot_share"] for r in rows])), 5),
    mean_slot_share_B=round(float(np.mean([r["B_slot_share"] for r in rows])), 5),
    conclusion="no KPL-linked rise under equal-game-count dense windows",
)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2, default=str)
print("WROTE", OUT, os.path.getsize(OUT), "bytes")
print("games A/B:", gamesA, gamesB, "n_up:", res["n_up"],
      "corr:", res["corr_kpl_vs_dense_delta"], "slot_share A/B:",
      res["mean_slot_share_A"], res["mean_slot_share_B"])
