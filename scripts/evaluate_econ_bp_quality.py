"""Pre-registered evaluation: early gold curve as proxy label for BP quality.

See docs/prereg_econ_bp_quality.md. Run after prereg was written.
H1: hit3 (coach pick in agent top-3) positively correlates with gd_0_4.
H2: corr(hit3, gd_0_4) > corr(hit3, gd_7_10) (noise increases over time).
Descriptive: AUC of gd windows for is_winner.
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RNG = np.random.default_rng(2026)
B = 5000
ALPHA = 0.05
BONF = 2  # H1, H2


def load():
    ec = pd.read_parquet("data/processed/econ_curves.parquet")
    d = json.load(open("docs/demo/demo_data.json", encoding="utf-8"))
    rows = []
    for s in d["series"]:
        mid = s["match_id"]
        for g in s["games"]:
            gn = g["game"]
            byside = {"blue": [], "red": []}
            for r in g["rows"]:
                if r["type"] == "pick" and r.get("top"):
                    hit3 = int(r["actual"] in r["top"][:3])
                    hit5 = int(r["actual"] in r["top"][:5])
                    byside[r["side"]].append((hit3, hit5))
            for side, camp in [("blue", 1), ("red", 2)]:
                v = byside[side]
                if not v:
                    continue
                hit3 = np.mean([x[0] for x in v])
                hit5 = np.mean([x[1] for x in v])
                # econ row for this battle + perspective camp
                em = ec[(ec.match_id == mid) & (ec.seq == gn) & (ec.perspective_camp == camp)]
                if em.empty:
                    continue
                e = em.iloc[0]
                rows.append({
                    "series": mid, "match_id": mid, "game": gn, "side": side,
                    "n_picks": len(v), "hit3": hit3, "hit5": hit5,
                    "gd_0_4": e.gd_0_4, "gd_4_7": e.gd_4_7, "gd_7_10": e.gd_7_10,
                    "is_winner": e.is_winner,
                })
    return pd.DataFrame(rows)


def cluster_boot_ci(df, stat_fn, clusters, alpha=ALPHA):
    cs = df[clusters].unique()
    vals = []
    for _ in range(B):
        pick = RNG.choice(cs, size=len(cs), replace=True)
        samp = pd.concat([df[df[clusters] == c] for c in pick])
        if len(samp) < 10:
            continue
        try:
            vals.append(stat_fn(samp))
        except Exception:
            pass
    vals = np.array(vals)
    lo = np.percentile(vals, 100 * alpha / 2)
    hi = np.percentile(vals, 100 * (1 - alpha / 2))
    return lo, hi


def auc_binary(score, label):
    # Mann-Whitney AUC
    from scipy.stats import rankdata
    n1, n0 = label.sum(), (1 - label).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return (r[label == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    df = load()
    print(f"rows: {len(df)} / series {df.series.nunique()} / games {df[['match_id','game']].drop_duplicates().shape[0]}")
    out = {"n_rows": len(df), "n_series": df.series.nunique(),
           "n_games": int(df[['match_id','game']].drop_duplicates().shape[0])}

    # H1: corr(hit3, gd_0_4)
    r1 = spearmanr(df.hit3, df.gd_0_4).statistic
    ci1 = cluster_boot_ci(df, lambda x: spearmanr(x.hit3, x.gd_0_4).statistic, "series")
    # H2: diff corr(gd_0_4) - corr(gd_7_10)
    def statdiff(x):
        return spearmanr(x.hit3, x.gd_0_4).statistic - spearmanr(x.hit3, x.gd_7_10).statistic
    d2 = statdiff(df)
    ci2 = cluster_boot_ci(df, statdiff, "series")

    crit = 1 - ALPHA / BONF / 2  # Bonferroni 97.5% CI
    ci1b = cluster_boot_ci(df, lambda x: spearmanr(x.hit3, x.gd_0_4).statistic, "series", alpha=ALPHA / BONF)
    ci2b = cluster_boot_ci(df, statdiff, "series", alpha=ALPHA / BONF)

    print(f"\nH1 corr(hit3,gd0-4)={r1:+.4f}  CI95[{ci1[0]:+.4f},{ci1[1]:+.4f}]  BonfCI[{ci1b[0]:+.4f},{ci1b[1]:+.4f}]")
    print(f"H2 diff corr(0-4)-corr(7-10)={d2:+.4f}  CI95[{ci2[0]:+.4f},{ci2[1]:+.4f}]  BonfCI[{ci2b[0]:+.4f},{ci2b[1]:+.4f}]")
    out["H1"] = {"rho": r1, "ci95": ci1, "ci_bonf": ci1b,
                 "pass": bool(ci1b[0] > 0)}
    out["H2"] = {"diff": d2, "ci95": ci2, "ci_bonf": ci2b,
                 "pass": bool(ci2b[0] > 0)}

    # descriptive: AUC for winner
    aucs = {}
    for w in ["gd_0_4", "gd_4_7", "gd_7_10"]:
        aucs[w] = auc_binary(df[w].values, df.is_winner.values)
    print("\nDescriptive AUC(gd -> winner):", {k: round(v, 4) for k, v in aucs.items()})
    out["auc_winner"] = aucs

    # robustness: hit5
    r5 = spearmanr(df.hit5, df.gd_0_4).statistic
    print(f"Robustness corr(hit5,gd0-4)={r5:+.4f}")
    out["robust_hit5_rho"] = r5

    # raw correlations of all windows with hit3
    print("corr(hit3, windows):", {w: round(spearmanr(df.hit3, df[w]).statistic, 4)
                                    for w in ["gd_0_4", "gd_4_7", "gd_7_10"]})
    out["hit3_window_rhos"] = {w: spearmanr(df.hit3, df[w]).statistic
                               for w in ["gd_0_4", "gd_4_7", "gd_7_10"]}

    json.dump(out, open("reports/econ_bp_quality.json", "w"), indent=2)

    verdict = "命题成立（进入训练路线）" if (out["H1"]["pass"] and out["H2"]["pass"]) else \
              "命题不成立（当前度量下），如实记录"
    print(f"\nVERDICT: {verdict}")


if __name__ == "__main__":
    main()
