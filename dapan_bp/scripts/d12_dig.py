# -*- coding: utf-8 -*-
"""D12 deeper audit: robust combo DiD + counter window limitation.
Reads findings/D12_combo_counter.json, writes findings/D12_dig.json."""
import os, json
import numpy as np
from scipy import stats
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
IN = os.path.join(ROOT, "dapan_bp", "findings", "D12_combo_counter.json")
OUT = os.path.join(ROOT, "dapan_bp", "findings", "D12_dig.json")

d = json.load(open(IN, encoding="utf-8"))
rows = d["task2"]["rows"]
rng = np.random.default_rng(20261123)
out = {}

# de-duplicate by label (featured copy vs rows copy are identical objects)
seen, uniq = set(), []
for r in rows:
    if r["label"] not in seen:
        seen.add(r["label"]); uniq.append(r)
out["n_unique_combos"] = len(uniq)
out["kpl_peak_month_counts"] = dict(sorted(
    __import__("collections").Counter(r["kpl_peak_month"] for r in uniq).items()))

def did(test, keep):
    rs = [r for r in uniq if keep(r)]
    y = np.array([r["lift_W3_minus_W1"] for r in rs if r["lift_W3_minus_W1"] is not None], float)
    x = np.array([1.0 if r["kpl_recent"] else 0.0 for r in rs
                  if r["lift_W3_minus_W1"] is not None], float)
    if len(y) < 6 or x.sum() < 3 or (1 - x).sum() < 3:
        return dict(n=len(y), note="too few")
    a, b = y[x == 1], y[x == 0]
    obs = a.mean() - b.mean()
    tt = stats.ttest_ind(a, b, equal_var=False)
    mw = stats.mannwhitneyu(a, b, alternative="two-sided")
    # permutation: shuffle group labels among these combos
    cnt = 0; B = 5000
    for _ in range(B):
        xp = rng.permutation(x)
        diff = y[xp == 1].mean() - y[xp == 0].mean()
        cnt += abs(diff) >= abs(obs)
    return dict(n=len(y), n_recent=int(x.sum()), n_old=int((1 - x).sum()),
                mean_recent=round(float(a.mean()), 4), mean_old=round(float(b.mean()), 4),
                diff=round(float(obs), 4), welch_p=round(float(tt.pvalue), 5),
                mannwhitney_p=round(float(mw.pvalue), 5),
                permutation_p=round((cnt + 1) / (B + 1), 5))

keep_any = lambda r: True
keep_obs20 = lambda r: sum(r["windows"][w]["obs"] for w in r["windows"]) >= 20
keep_obs50 = lambda r: sum(r["windows"][w]["obs"] for w in r["windows"]) >= 50
out["did_all"] = did(keep_any, keep_any)
out["did_obs_ge20"] = did(keep_any, keep_obs20)
out["did_obs_ge50"] = did(keep_any, keep_obs50)

# continuous alternative: KPL last-2-month activity vs dapan lift change (Spearman)
yrs = [r for r in uniq if r["lift_W3_minus_W1"] is not None]
rho, pv = stats.spearmanr([r["kpl_last2m_n"] for r in yrs],
                          [r["lift_W3_minus_W1"] for r in yrs])
out["spearman_kpl_recent_activity_vs_lift_change"] = dict(rho=round(float(rho), 4),
                                                          p=round(float(pv), 5), n=len(yrs))
# raw rate change instead of lift
rho2, pv2 = stats.spearmanr([r["kpl_last2m_n"] for r in yrs],
                            [r["windows"]["W3_1111_1119"]["rate"] - r["windows"]["W1_1018_1028"]["rate"]
                             for r in yrs])
out["spearman_kpl_recent_activity_vs_raw_rate_change"] = dict(rho=round(float(rho2), 4),
                                                               p=round(float(pv2), 5), n=len(yrs))

# counter windows: W3 has no labelled games (fresh labels only recoverable to 11-10)
c = d["task3"]
out["counter_window_note"] = dict(
    labelled_games=int(c["n_labelled_games"]),
    w1=c["agreement_by_window"]["W1_1018_1028"],
    w2=c["agreement_by_window"]["W2_1029_1110"],
    w3=c["agreement_by_window"]["W3_1111_1119"],
    reason="load_fresh_labeled() joins peak_bp_fresh to player_bp_peak (winCamp); "
           "player_bp_peak ends 2026-11-10, so 11-11..11-19 has NO true team-win label. "
           "Using fresh.target_won would be the target_won trap (account win, not team win).",
)
# paired W1->W2 change on pairs usable in both
pairs = {}
for r in c["rows"]:
    k = (r["a"], r["b"])
    pairs.setdefault(k, {"w1": r["windows"]["W1_1018_1028"]["agrees_kpl"],
                         "w2": r["windows"]["W2_1029_1110"]["agrees_kpl"],
                         "n1": r["windows"]["W1_1018_1028"]["n"],
                         "n2": r["windows"]["W2_1029_1110"]["n"]})
both = [v for v in pairs.values() if v["w1"] is not None and v["w2"] is not None]
up = sum(1 for v in both if v["w2"] and not v["w1"])
down = sum(1 for v in both if v["w1"] and not v["w2"])
out["counter_paired_W1_W2"] = dict(n=len(both), improved=up, degraded=down,
                                   unchanged=len(both) - up - down,
                                   mcnemar_p=round(float(stats.binomtest(up, up + down, 0.5).pvalue), 5)
                                   if up + down else None)

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2, default=str)
print("WROTE", OUT, os.path.getsize(OUT), "bytes")
for k in ["did_all", "did_obs_ge20", "did_obs_ge50",
          "spearman_kpl_recent_activity_vs_lift_change",
          "spearman_kpl_recent_activity_vs_raw_rate_change",
          "counter_paired_W1_W2"]:
    print(k, ":", out[k])
