# -*- coding: utf-8 -*-
"""D12 final supplementary stats: level-test p-values, W2->W3 combo DiD."""
import os, json
import numpy as np
from scipy import stats
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
B = json.load(open(os.path.join(ROOT, "dapan_bp", "findings", "D12_ban_lag.json"), encoding="utf-8"))
C = json.load(open(os.path.join(ROOT, "dapan_bp", "findings", "D12_combo_counter.json"), encoding="utf-8"))
OUT = os.path.join(ROOT, "dapan_bp", "findings", "D12_final_stats.json")
out = {}

h = B["task1"]["heroes"]
kv = np.array([h[k]["kpl_last30_rate"] for k in h], float)
de = np.array([h[k]["dapan_banrate_early_reliable"] for k in h], float)
dl = np.array([h[k]["dapan_banrate_late_reliable"] for k in h], float)
out["ban_level_test"] = {}
for label, x, y in [("kpl_vs_dapan_early", kv, de), ("kpl_vs_dapan_late", kv, dl),
                    ("kpl_vs_dapan_delta", kv, dl - de)]:
    r, p = stats.pearsonr(x, y)
    out["ban_level_test"][label] = dict(r=round(float(r), 4), p=round(float(p), 5), n=len(x))

rows, seen = [], set()
for r in C["task2"]["rows"]:
    if r["label"] not in seen:
        seen.add(r["label"]); rows.append(r)
w2, w3 = "W2_1029_1110", "W3_1111_1119"
vals = [(r, r["windows"][w3]["lift"] - r["windows"][w2]["lift"])
        for r in rows if r["windows"][w2]["lift"] is not None and r["windows"][w3]["lift"] is not None]
rec = np.array([v for r, v in vals if r["kpl_recent"]])
old = np.array([v for r, v in vals if not r["kpl_recent"]])
tt = stats.ttest_ind(rec, old, equal_var=False)
mw = stats.mannwhitneyu(rec, old, alternative="two-sided")
out["combo_did_W2_to_W3"] = dict(
    n_recent=len(rec), n_old=len(old),
    mean_recent=round(float(rec.mean()), 4), mean_old=round(float(old.mean()), 4),
    diff=round(float(rec.mean() - old.mean()), 4),
    welch_p=round(float(tt.pvalue), 5), mannwhitney_p=round(float(mw.pvalue), 5),
    share_recent_up=round(float(np.mean(rec > 0)), 4),
    share_old_up=round(float(np.mean(old > 0)), 4))

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2, default=str)
print("WROTE", OUT, os.path.getsize(OUT), "bytes")
print(json.dumps(out, ensure_ascii=False, indent=2))
