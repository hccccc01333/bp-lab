# -*- coding: utf-8 -*-
"""D10 Task 1: per-day ban stability vs pick; separate sampling noise from real drift.

Design:
- fresh 32 days. Fixed hero universe (heroes with >=5 total bans across window).
- v_day = ban share over universe; rho = Spearman(v_t, v_{t+k}) for k=1,7.
- Parametric bootstrap NULL: pooled ban prob p; simulate two independent multinomial
  draws at the two days' observed ban-slot totals -> rho under "same true distribution,
  pure sampling noise". Observed vs null tells noise vs real drift.
- Split-half within-day reliability (Spearman-Brown) as a second angle.
- Compare ban vs pick (D4 pick adjacent-day rho median 0.819).
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(__file__))
import d10_common as C

OUT = C.OUT
B = 600
SEED = 20261123


def build_daily(f, kind, universe, min_games=20):
    """date -> (rate vector np.array over universe, ban/pick slot total, game count)."""
    sub = f[f.kind == kind]
    days = {}
    for day, g in sub.groupby("date"):
        ngames = g.game_key.nunique()
        if ngames < min_games:
            continue
        c = g.hero_id.value_counts()
        total = len(g)
        v = np.array([c.get(h, 0) / total for h in universe], float)
        days[day] = (v, total, ngames)
    return days


def sim_rho(p, n1, n2, universe_size, rng):
    x = rng.multinomial(n1, p)
    y = rng.multinomial(n2, p)
    # rank data (average ties) then pearson == spearman
    rx = stats.rankdata(x); ry = stats.rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def run():
    f = C.load_fresh()
    print(f"[fresh] rows={len(f)} games={f.game_key.nunique()} "
          f"dates={f.date.nunique()} {f.date.min()}..{f.date.max()}")

    results = {}
    for kind in ["ban", "pick"]:
        uni = C.hero_universe(f, kind=kind, min_total=5)
        print(f"\n=== {kind} : universe size {len(uni)} ===")
        daily = build_daily(f, kind, uni, min_games=20)
        days = sorted(daily)
        print(f"days with >=20 games: {len(days)}  "
              f"game counts: {[daily[d][2] for d in days]}")

        # pooled probabilities (over the SAME >=20-game days)
        tot = np.zeros(len(uni))
        for d in days:
            tot += daily[d][0] * daily[d][1]
        p = tot / tot.sum()
        p = np.clip(p, 1e-12, 1); p /= p.sum()

        per_k = {}
        for k in [1, 7]:
            obs = []
            null = []
            rng = np.random.default_rng(SEED + k)
            pairs = []
            for i in range(len(days) - k):
                d1, d2 = days[i], days[i + k]
                v1, n1, _ = daily[d1]; v2, n2, _ = daily[d2]
                r = C.spearman(v1, v2)
                if np.isfinite(r):
                    obs.append(r); pairs.append((d1, d2, n1, n2))
                    null.append(sim_rho(p, int(n1), int(n2), len(uni), rng))
                    for _ in range(B - 1):
                        null.append(sim_rho(p, int(n1), int(n2), len(uni), rng))
            obs = np.array(obs); null = np.array(null)
            # null summarised per-pair mean then across pairs
            null_mean = null.reshape(-1, B).mean(axis=1)
            null_lo, null_hi = np.nanpercentile(null_mean, [2.5, 97.5])
            obs_med = float(np.median(obs))
            # where does observed median sit in the null-of-medians distribution?
            rng2 = np.random.default_rng(SEED + 100 + k)
            med_null = np.array([np.median(null.reshape(-1, B)[rng2.integers(0, len(pairs), len(pairs)), j])
                                 for j in range(B)])
            pct = float((med_null <= obs_med).mean())
            per_k[str(k)] = dict(
                n_pairs=len(pairs),
                observed_median=obs_med,
                observed_IQR=[float(x) for x in np.percentile(obs, [25, 75])],
                observed_min=float(obs.min()), observed_max=float(obs.max()),
                null_median_perpair_mean=float(np.median(null_mean)),
                null_95band_perpair_mean=[float(null_lo), float(null_hi)],
                observed_vs_null_percentile=pct,
                verdict=("noise-only (obs within null band)" if null_lo <= obs_med <= null_hi
                         else ("REAL drift (obs below null band)" if obs_med < null_lo
                               else "obs above null band")),
            )
            print(f"  k={k}: n_pairs={len(pairs)} obs_median={obs_med:.4f} "
                  f"IQR={np.percentile(obs,[25,75]).round(3).tolist()} "
                  f"null_med={np.median(null_mean):.4f} "
                  f"null95=[{null_lo:.4f},{null_hi:.4f}] pct={pct:.3f} "
                  f"-> {per_k[str(k)]['verdict']}")

        # split-half reliability within day (days with >=100 games)
        rel = []
        rng = np.random.default_rng(SEED + 7)
        for d in days:
            v, tot_slots, ng = daily[d]
            if ng < 100:
                continue
            g = f[(f.date == d) & (f.kind == kind)]
            keys = np.array(sorted(g.game_key.unique()))
            rng.shuffle(keys)
            h = len(keys) // 2
            rs = []
            for part in [keys[:h], keys[h:]]:
                gg = g[g.game_key.isin(part)]
                c = gg.hero_id.value_counts()
                rs.append(np.array([c.get(hh, 0) / len(gg) for hh in uni], float))
            rho = C.spearman(rs[0], rs[1])
            sb = 2 * rho / (1 + rho) if np.isfinite(rho) else np.nan
            rel.append((d, ng, rho, sb))
        rel_df = pd.DataFrame(rel, columns=["date", "ngames", "split_half_rho", "spearman_brown_full"])
        if len(rel_df):
            print(f"  split-half within-day: n_days={len(rel_df)} "
                  f"rho median={rel_df.split_half_rho.median():.4f} "
                  f"full-day reliability(SB) median={rel_df.spearman_brown_full.median():.4f}")

        results[kind] = dict(
            universe_size=len(uni),
            n_days_ge20=len(days),
            per_k=per_k,
            split_half=rel_df.to_dict("records") if len(rel_df) else [],
            split_half_median=float(rel_df.split_half_rho.median()) if len(rel_df) else None,
            full_day_reliability_median=float(rel_df.spearman_brown_full.median()) if len(rel_df) else None,
        )

    # direct ban-vs-pick comparison on adjacent days, same days
    uni_b = C.hero_universe(f, "ban", 5); uni_p = C.hero_universe(f, "pick", 5)
    db = build_daily(f, "ban", uni_b, 20); dp = build_daily(f, "pick", uni_p, 20)
    common = sorted(set(db) & set(dp))
    adj_b = [C.spearman(db[common[i]][0], db[common[i+1]][0]) for i in range(len(common)-1)]
    adj_p = [C.spearman(dp[common[i]][0], dp[common[i+1]][0]) for i in range(len(common)-1)]
    comp = dict(n_adjacent=len(adj_b),
                ban_median=float(np.median(adj_b)), pick_median=float(np.median(adj_p)),
                ban_min=float(np.min(adj_b)), pick_min=float(np.min(adj_p)),
                ban_IQR=[float(x) for x in np.percentile(adj_b, [25, 75])],
                pick_IQR=[float(x) for x in np.percentile(adj_p, [25, 75])])
    print(f"\n[BAN vs PICK adjacent-day] n={comp['n_adjacent']} "
          f"ban_med={comp['ban_median']:.4f} pick_med={comp['pick_median']:.4f} "
          f"(D4 pick ref 0.8194)")
    results["ban_vs_pick"] = comp

    # per-hero linear trend of ban share over the 32 days (all days, min_games>=20)
    uni = uni_b
    trend_rows = []
    for h_idx, h in enumerate(uni):
        xs, ys = [], []
        for d in sorted(db):
            xs.append(int(pd.Timestamp(d).timestamp()) // 86400)
            ys.append(db[d][0][h_idx])
        if len(xs) < 10:
            continue
        xs = np.array(xs, float); ys = np.array(ys, float)
        # xs are already integer calendar days (timestamp//86400); just center them
        xs = xs - xs.mean()
        sl, ic, r, p, se = stats.linregress(xs, ys)
        trend_rows.append(dict(hero=int(h), slope_per_day=float(sl), p=float(p), r=float(r)))
    tr = pd.DataFrame(trend_rows)
    if len(tr):
        # BH FDR on naive OLS p
        from scipy.stats import false_discovery_control
        try:
            q = false_discovery_control(tr.p.values, method="bh")
        except Exception:
            q = np.asarray(tr.p.values)
        tr["q_ols"] = q
        print(f"[trend OLS] heroes tested={len(tr)} raw p<0.05={(tr.p<0.05).sum()} "
              f"BH-FDR q<0.05={(tr.q_ols<0.05).sum()} "
              f"median |slope|={np.median(np.abs(tr.slope_per_day)):.2e}")

    # Robust permutation: circular-shift (phase randomisation) of each hero's daily
    # series. Preserves autocorrelation/compositional structure, destroys any monotonic
    # trend. Valid p for the slope even with serially-correlated errors.
    perm_rows = []
    rngp = np.random.default_rng(SEED + 999)
    nperm = 500
    for h_idx, h in enumerate(uni):
        ys = []
        for d in sorted(db):
            ys.append(db[d][0][h_idx])
        ys = np.array(ys, float)
        if len(ys) < 15:
            continue
        n = len(ys); xs = np.arange(n) - (n - 1) / 2.0
        obs_slope = stats.linregress(xs, ys).slope
        cnt = 0
        for _ in range(nperm):
            sh = rngp.integers(1, n)
            yp = np.roll(ys, sh)
            if abs(stats.linregress(xs, yp).slope) >= abs(obs_slope):
                cnt += 1
        pp = (cnt + 1) / (nperm + 1)
        perm_rows.append(dict(hero=int(h), slope_per_day=float(obs_slope), p_perm=float(pp)))
    pr = pd.DataFrame(perm_rows)
    if len(pr):
        try:
            pq = false_discovery_control(pr.p_perm.values, method="bh")
        except Exception:
            pq = np.asarray(pr.p_perm.values)
        pr["q_perm"] = pq
        print(f"[trend PERM circular-shift] tested={len(pr)} raw p<0.05={(pr.p_perm<0.05).sum()} "
              f"BH-FDR q<0.05={(pr.q_perm<0.05).sum()} "
              f"min p={pr.p_perm.min():.4f}")
    results["per_hero_trend"] = dict(
        n_heroes=len(tr),
        n_raw_p05=int((tr.p < 0.05).sum()),
        n_fdr_q05_ols=int((tr.q_ols < 0.05).sum()) if len(tr) else 0,
        n_fdr_q05_perm=int((pr.q_perm < 0.05).sum()) if len(pr) else 0,
        median_abs_slope=float(np.median(np.abs(tr.slope_per_day))) if len(tr) else None,
        top_up=tr.nlargest(8, "slope_per_day").to_dict("records") if len(tr) else [],
        top_down=tr.nsmallest(8, "slope_per_day").to_dict("records") if len(tr) else [],
        perm_significant=pr[pr.q_perm < 0.05].to_dict("records") if len(pr) else [],
    )

    path = os.path.join(OUT, "findings", "D10_task1_daily_stability.json")
    C.write_json(results, path)
    return results


if __name__ == "__main__":
    run()
