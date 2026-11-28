# -*- coding: utf-8 -*-
"""D12 task 1/4/5: KPL->dapan ban transmission lag, reverse test, confound audit.

READ-ONLY on all source data (KPL side games.parquet / hero_version_changes.parquet are
opened read-only). All outputs go to dapan_bp/findings/D12_ban_lag.json.

Caliber notes (2026-11-23):
- dapan ban series: peak_bp_fresh.parquet, 4688 games, 2026-10-18..11-19. Daily ban rate
  = (#games where hero banned)/(#games that day). Early days have 1-9 games -> use
  7-day trailing shrinkage (prior = hero overall rate, k=20 games) for lag analysis;
  also report raw rates restricted to days with n_games>=30.
- KPL ban series: games.parquet (9857 games, 2020-03-18..2026-10-27), read-only.
  Same 7-day trailing shrinkage; KPL has only 19 playing days in its last 45 calendar days.
- phase alignment: KPL final 32 calendar days (09-26..10-27) vs dapan 32 days (10-18..11-19),
  aligned by relative day index. Calendar alignment is also reported but has only ~10 shared days.
- target_won is NOT used (account-perspective label); no win labels needed here.
"""
from __future__ import annotations
import os, sys, json, math
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
BASE = os.path.join(ROOT, "dapan_bp", "data", "processed")
OUT = os.path.join(ROOT, "dapan_bp", "findings", "D12_ban_lag.json")
sys.path.insert(0, os.path.join(ROOT, "dapan_bp", "scripts"))
from d3_common import load_hero_kb, nm
from pathlib import Path

KPL_UNIQ = [517, 157, 503, 156, 186, 193, 523, 527]
DAPAN_UNIQ = [107, 515, 584, 585]
LAGS = list(range(0, 22))
N_PERM = 2000
SEED = 12345


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def two_prop_z(k1, n1, k2, n2):
    if min(n1, n2) == 0:
        return (float("nan"), float("nan"))
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return (0.0, 1.0)
    z = (k1 / n1 - k2 / n2) / se
    return (z, 2 * (1 - stats.norm.cdf(abs(z))))


def rolling_shrunk(counts, games, prior, window=7, k=20.0):
    c = counts.rolling(window, min_periods=1).sum()
    n = games.rolling(window, min_periods=1).sum()
    return (c + prior * k) / (n + k)


def corr_at_lags(k_series, d_series, lags=LAGS):
    """r(lag) = corr(K[t], D[t+lag]); positive lag => KPL leads."""
    k = np.asarray(k_series, float)
    d = np.asarray(d_series, float)
    out = {}
    for L in lags:
        a, b = k[:len(k) - L], d[L:]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 8 or np.std(a[ok]) < 1e-12 or np.std(b[ok]) < 1e-12:
            out[L] = dict(r=None, n=int(ok.sum()))
        else:
            out[L] = dict(r=float(np.corrcoef(a[ok], b[ok])[0, 1]), n=int(ok.sum()))
    return out


def max_stat(prof):
    vals = [v["r"] for v in prof.values() if v["r"] is not None]
    return max(abs(v) for v in vals) if vals else 0.0


def main():
    kb = load_hero_kb()
    rng = np.random.default_rng(SEED)
    result = {"meta": {}, "task1": {}, "task4": {}, "task5": {}}

    # ------------------------------------------------------------------ #
    # Load dapan daily ban counts (fresh, full window)
    # ------------------------------------------------------------------ #
    p = pd.read_parquet(os.path.join(BASE, "peak_bp_fresh.parquet"))
    p["dt"] = pd.to_datetime(p.date)
    dapan_dates = pd.DatetimeIndex(sorted(p.dt.unique()))
    games_by_day = p.groupby("dt").game_key.nunique().reindex(dapan_dates, fill_value=0)
    bans = p[p.kind == "ban"]
    ban_count = {hid: bans[bans.hero_id == hid].groupby("dt").size()
                     .reindex(dapan_dates, fill_value=0) for hid in set(bans.hero_id)}
    total_games = int(games_by_day.sum())
    total_ban_rows = int(len(bans))

    # ------------------------------------------------------------------ #
    # Load KPL daily ban counts (read-only)
    # ------------------------------------------------------------------ #
    g = pd.read_parquet(os.path.join(BASE, "games.parquet"))
    g["dt"] = pd.to_datetime(g.date)
    g["dt_norm"] = g.dt.dt.normalize()
    kpl_last = g.dt.max().normalize()
    kpl_dates_full = pd.date_range(kpl_last - pd.Timedelta(days=31), kpl_last, freq="D")
    kpl_recent90 = g[g.dt_norm >= kpl_last - pd.Timedelta(days=89)]
    kpl_games_by_day = (g.groupby("dt_norm").size().reindex(kpl_dates_full, fill_value=0))
    # all KPL ban events in the final 32 calendar days
    kpl_ban_day = defaultdict(lambda: pd.Series(0, index=kpl_dates_full, dtype=int))
    for r in kpl_recent90[kpl_recent90.dt_norm >= kpl_dates_full[0]].itertuples(index=False):
        for hid in set(list(r.bans_blue) + list(r.bans_red)):
            kpl_ban_day[int(hid)][pd.Timestamp(r.dt).normalize()] += 1
    # full-history ban counts for first/last dates (all heroes), read-only
    kpl_first_last = defaultdict(lambda: [None, None, 0])
    for r in g.itertuples(index=False):
        d = pd.Timestamp(r.dt).date()
        for hid in set(list(r.bans_blue) + list(r.bans_red)):
            rec = kpl_first_last[int(hid)]
            if rec[0] is None or d < rec[0]:
                rec[0] = d
            if rec[1] is None or d > rec[1]:
                rec[1] = d
            rec[2] += 1

    result["meta"] = dict(
        dapan_games=total_games, dapan_days=len(dapan_dates),
        dapan_window=[str(dapan_dates.min().date()), str(dapan_dates.max().date())],
        dapan_games_per_day_min=int(games_by_day.min()),
        dapan_games_per_day_median=float(games_by_day.median()),
        dapan_games_per_day_max=int(games_by_day.max()),
        dapan_ban_rows=total_ban_rows,
        kpl_games=int(len(g)), kpl_window=[str(g.dt.min().date()), str(kpl_last.date())],
        kpl_phase_window=[str(kpl_dates_full.min().date()), str(kpl_dates_full.max().date())],
        kpl_phase_games=int(kpl_games_by_day.sum()),
        kpl_phase_playing_days=int((kpl_games_by_day > 0).sum()),
        lag_definition="r(L)=corr(KPL_daily_banrate[t], dapan_daily_banrate[t+L]); L>0 means KPL leads",
        smoothing="7-day trailing (bans+prior*20)/(games+20) on both series; "
                  "prior=hero overall ban rate in own recent window",
        permutation="2000 circular shifts of the dapan series (common shift across heroes), "
                    "two-sided max|r| over L=0..21, seed=12345",
    )

    # ------------------------------------------------------------------ #
    # Build shrunk daily series for every hero seen in both datasets
    # ------------------------------------------------------------------ #
    heroes = sorted(set(ban_count) & set(kpl_ban_day))
    series = {}
    for hid in heroes:
        dc = ban_count[hid]
        kc = kpl_ban_day[hid]
        d_prior = float(dc.sum() / total_games) if total_games else 0.0
        k_prior = float(kc.sum() / max(int(kpl_games_by_day.sum()), 1))
        d_rel = rolling_shrunk(dc, games_by_day, d_prior)
        k_rel = rolling_shrunk(kc, kpl_games_by_day, k_prior)
        series[hid] = dict(d=d_rel.to_numpy(), k=k_rel.to_numpy(),
                           d_prior=d_prior, k_prior=k_prior,
                           d_raw=(dc / games_by_day.replace(0, np.nan)),
                           d_total=int(dc.sum()), k_total=int(kc.sum()))

    # ------------------------------------------------------------------ #
    # TASK 1: lag profiles for the 8 KPL-unique ban heroes
    # ------------------------------------------------------------------ #
    t1 = {"heroes": {}, "aggregate": {}, "calendar_overlap": {}}
    profiles = {}
    for hid in KPL_UNIQ:
        s = series[hid]
        prof = corr_at_lags(s["k"], s["d"])
        profiles[hid] = prof
        peak = max((L for L in LAGS if prof[L]["r"] is not None),
                   key=lambda L: prof[L]["r"], default=None)
        # dapan early-vs-late on reliable days (n_games>=30)
        reliable = games_by_day >= 30
        d_early = s["d_raw"][reliable & (dapan_dates <= pd.Timestamp("2026-11-03"))].dropna()
        d_late = s["d_raw"][reliable & (dapan_dates >= pd.Timestamp("2026-11-04"))].dropna()
        # raw counts for two-proportion test
        e_dates = dapan_dates[reliable & (dapan_dates <= pd.Timestamp("2026-11-03"))]
        l_dates = dapan_dates[reliable & (dapan_dates >= pd.Timestamp("2026-11-04"))]
        ke = int(ban_count[hid].reindex(e_dates).sum()); ne = int(games_by_day.reindex(e_dates).sum())
        kl = int(ban_count[hid].reindex(l_dates).sum()); nl = int(games_by_day.reindex(l_dates).sum())
        z, pv = two_prop_z(ke, ne, kl, nl)
        # KPL recent trend: last 30d vs previous 30d (game-level ban rate)
        kg = g[g.dt >= kpl_last - pd.Timedelta(days=59)]
        k_recent = kg[kg.dt >= kpl_last - pd.Timedelta(days=29)]
        k_prev = kg[kg.dt < kpl_last - pd.Timedelta(days=29)]
        kr = sum(hid in set(list(r.bans_blue) + list(r.bans_red)) for r in k_recent.itertuples(index=False))
        kp = sum(hid in set(list(r.bans_blue) + list(r.bans_red)) for r in k_prev.itertuples(index=False))
        zk, pvk = two_prop_z(kr, len(k_recent), kp, len(k_prev))
        t1["heroes"][str(hid)] = dict(
            name=nm(hid, kb), kpl_first_ban=str(kpl_first_last[hid][0]),
            kpl_last_ban=str(kpl_first_last[hid][1]), kpl_total_bans=int(kpl_first_last[hid][2]),
            kpl_phase_ban_rate=round(s["k_prior"], 4),
            dapan_total_bans=int(s["d_total"]), dapan_overall_rate=round(s["d_prior"], 4),
            dapan_banrate_early_reliable=round(float(d_early.mean()), 4) if len(d_early) else None,
            dapan_banrate_late_reliable=round(float(d_late.mean()), 4) if len(d_late) else None,
            dapan_early_k=ke, dapan_early_n=ne, dapan_late_k=kl, dapan_late_n=nl,
            dapan_trend_z=round(z, 3) if np.isfinite(z) else None,
            dapan_trend_p=round(pv, 5) if np.isfinite(pv) else None,
            kpl_last30_rate=round(kr / max(len(k_recent), 1), 4),
            kpl_prev30_rate=round(kp / max(len(k_prev), 1), 4),
            kpl_trend_z=round(zk, 3) if np.isfinite(zk) else None,
            kpl_trend_p=round(pvk, 5) if np.isfinite(pvk) else None,
            peak_lead_lag=peak, peak_r=round(prof[peak]["r"], 4) if peak is not None else None,
            r_lag0=round(prof[0]["r"], 4) if prof[0]["r"] is not None else None,
            profile={str(L): (round(prof[L]["r"], 4) if prof[L]["r"] is not None else None)
                     for L in LAGS},
        )

    # level-based diffusion test: heroes heavily banned in KPL's final month should have
    # LOW dapan ban rate early and HIGH dapan ban rate late IF knowledge diffuses.
    kv = np.array([t1["heroes"][str(h)]["kpl_last30_rate"] for h in KPL_UNIQ], float)
    de = np.array([t1["heroes"][str(h)]["dapan_banrate_early_reliable"] for h in KPL_UNIQ], float)
    dl = np.array([t1["heroes"][str(h)]["dapan_banrate_late_reliable"] for h in KPL_UNIQ], float)
    def _r(x, y):
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 4 or np.std(x[ok]) < 1e-12 or np.std(y[ok]) < 1e-12:
            return None
        return round(float(np.corrcoef(x[ok], y[ok])[0, 1]), 4)
    t1["level_test"] = dict(
        corr_kpl_last30_vs_dapan_early=_r(kv, de),
        corr_kpl_last30_vs_dapan_late=_r(kv, dl),
        corr_kpl_last30_vs_dapan_delta=_r(kv, dl - de),
        n_heroes=int(np.isfinite(kv).sum()),
        mean_dapan_delta=round(float(np.nanmean(dl - de)), 4),
        n_dapan_delta_positive=int(np.nansum(dl > de)),
        interpretation="diffusion predicts corr(KPL level, dapan early) LOW and "
                       "corr(KPL level, dapan delta) HIGH POSITIVE",
    )

    # aggregate: Fisher-z mean r(L) across 8 target heroes
    agg = {}
    for L in LAGS:
        rs = [profiles[h][L]["r"] for h in KPL_UNIQ if profiles[h][L]["r"] is not None]
        if not rs:
            agg[str(L)] = dict(r_mean=None, n_heroes=0)
            continue
        zs = np.arctanh(np.clip(rs, -0.999, 0.999))
        rz = float(np.tanh(zs.mean()))
        agg[str(L)] = dict(r_mean=round(rz, 4), n_heroes=len(rs),
                           r_min=round(min(rs), 4), r_max=round(max(rs), 4))
    peak_agg = max((L for L in LAGS if agg[str(L)]["r_mean"] is not None),
                   key=lambda L: agg[str(L)]["r_mean"])
    obs_max = max_stat({L: dict(r=agg[str(L)]["r_mean"]) for L in LAGS
                        if agg[str(L)]["r_mean"] is not None})

    # negative control: all heroes with enough counts; rank target heroes by max|r|
    allmax = {}
    for hid, s in series.items():
        if s["d_total"] < 10 or s["k_total"] < 5:
            continue
        prof = corr_at_lags(s["k"], s["d"])
        allmax[hid] = max_stat(prof)
    ranked = sorted(allmax.items(), key=lambda kv: -kv[1])
    target_ranks = {str(h): dict(rank=ranked.index((h, allmax[h])) + 1 if h in allmax else None,
                                 n_controls=len(ranked),
                                 max_abs_r=round(allmax[h], 4) if h in allmax else None)
                    for h in KPL_UNIQ}

    # permutation on the common-shift aggregate
    null_max = []
    dmat = np.vstack([series[h]["d"] for h in KPL_UNIQ])
    kmat = np.vstack([series[h]["k"] for h in KPL_UNIQ])
    T = dmat.shape[1]
    for _ in range(N_PERM):
        sft = int(rng.integers(1, T))
        ds = np.roll(dmat, sft, axis=1)
        prof_p = corr_at_lags(kmat[0], ds[0])  # shape only
        rs = []
        for L in LAGS:
            a, b = kmat[:, :T - L].ravel(), ds[:, L:].ravel()
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() >= 30 and np.std(a[ok]) > 1e-12 and np.std(b[ok]) > 1e-12:
                rs.append(float(np.corrcoef(a[ok], b[ok])[0, 1]))
        if rs:
            null_max.append(max(abs(v) for v in rs))
    p_perm = (sum(v >= obs_max for v in null_max) + 1) / (len(null_max) + 1)
    t1["aggregate"] = dict(
        mean_r_profile=agg, peak_lag=peak_agg, peak_mean_r=agg[str(peak_agg)]["r_mean"],
        observed_max_abs_r=round(obs_max, 4), permutation_p=round(p_perm, 5),
        n_permutations=len(null_max),
        share_lags_positive=round(sum(1 for L in LAGS if agg[str(L)]["r_mean"] and agg[str(L)]["r_mean"] > 0) / 22, 3),
        target_hero_ranks_among_controls=target_ranks,
        n_control_heroes=len(ranked),
        interpretation="peak_lag>0 with permutation_p<0.05 would support KPL-leads-dapan; "
                       "otherwise no evidence of time transmission",
    )

    # calendar-overlap raw correlation (weak by design)
    shared = pd.DatetimeIndex(sorted(set(dapan_dates) & set(kpl_dates_full)))
    overlap_rows = []
    for hid in KPL_UNIQ:
        bc = ban_count[hid].reindex(shared, fill_value=0)
        kc = kpl_ban_day[hid].reindex(shared, fill_value=0)
        ng = games_by_day.reindex(shared, fill_value=0)
        kg = kpl_games_by_day.reindex(shared, fill_value=0)
        ok = (ng >= 5) & (kg >= 3)
        ok2 = (ng >= 1) & (kg >= 1)
        r = None; r2 = None
        if ok.sum() >= 3:
            a = (kc[ok] / kg[ok]).to_numpy(); b = (bc[ok] / ng[ok]).to_numpy()
            r = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-12 and np.std(b) > 1e-12 else None
        if ok2.sum() >= 3:
            a2 = (kc[ok2] / kg[ok2]).to_numpy(); b2 = (bc[ok2] / ng[ok2]).to_numpy()
            r2 = float(np.corrcoef(a2, b2)[0, 1]) if np.std(a2) > 1e-12 and np.std(b2) > 1e-12 else None
        overlap_rows.append(dict(hero=str(hid), name=nm(hid, kb),
                                 n_shared_days=int(ok.sum()), r=r,
                                 n_shared_days_relaxed=int(ok2.sum()), r_relaxed=r2))
    t1["calendar_overlap"] = dict(
        shared_calendar_days=[str(d.date()) for d in shared], rows=overlap_rows,
        note="only ~10 calendar days overlap; KPL ends 2026-10-27 while dapan runs to 11-19; "
             "lags beyond 3 weeks are unobservable",
    )

    # ------------------------------------------------------------------ #
    # TASK 4: reverse test for dapan-unique bans
    # ------------------------------------------------------------------ #
    t4 = {"heroes": {}, "verdict": {}}
    for hid in DAPAN_UNIQ:
        s = series[hid]
        first_last = kpl_first_last[hid]
        # first KPL 30-day window with ban rate >= 5% (game-level), computed on monthly grid
        months = g.groupby(g.dt.dt.to_period("M"))
        k_rate_month = {}
        for ym, sub in months:
            if ym < pd.Period("2025-01", "M"):
                continue
            n = sum(hid in set(list(r.bans_blue) + list(r.bans_red)) for r in sub.itertuples(index=False))
            k_rate_month[str(ym)] = round(n / len(sub), 4)
        first_5 = next((ym for ym, v in k_rate_month.items() if v >= 0.05), None)
        # dapan first reliable day with ban rate >= 5%
        ok = games_by_day >= 30
        dr = (ban_count[hid] / games_by_day.replace(0, np.nan))[ok]
        first_d = dr[dr >= 0.05].index.min()
        t4["heroes"][str(hid)] = dict(
            name=nm(hid, kb), kpl_first_ban=str(first_last[0]), kpl_last_ban=str(first_last[1]),
            kpl_total_bans=int(first_last[2]),
            kpl_ban_rate_last30=round(float(np.mean([hid in set(list(r.bans_blue) + list(r.bans_red))
                                                      for r in k_recent.itertuples(index=False)])), 4)
            if len(k_recent) else None,
            kpl_monthly_rate_2025_plus=k_rate_month,
            kpl_first_month_rate_ge_5pct=first_5,
            dapan_first_day_rate_ge_5pct_reliable=str(first_d.date()) if pd.notna(first_d) else None,
            dapan_ban_rate_early=round(float(s["d_raw"][games_by_day >= 30][:8].mean()), 4),
            dapan_ban_rate_late=round(float(s["d_raw"][games_by_day >= 30][-8:].mean()), 4),
            dapan_total_bans=int(s["d_total"]),
        )
    t4["verdict"] = dict(
        statement="D2's 'dapan-unique' label was a 5% KPL-threshold artifact: all 4 heroes "
                  "were banned in KPL before/during the dapan window; 107 and 585 had KPL "
                  "ban-rate surges in 2026-07..10, i.e. KPL led or co-moved, not dapan->KPL.",
        kpl_ban_slots_per_game=round(float((g.bans_blue.apply(len) + g.bans_red.apply(len)).mean()), 2),
        dapan_ban_slots_per_game=10,
        caveat="KPL data ends 2026-10-27; any post-10-27 KPL adoption is unobservable.",
    )

    # ------------------------------------------------------------------ #
    # TASK 5: confound audit
    # ------------------------------------------------------------------ #
    vc = pd.read_parquet(os.path.join(ROOT, "data", "processed", "hero_version_changes.parquet"))
    vc["dt"] = pd.to_datetime(vc.date)
    win = vc[(vc.dt >= pd.Timestamp("2026-09-01")) & (vc.dt <= pd.Timestamp("2026-11-19"))]
    tgt = win[win.hero_id.isin(KPL_UNIQ + DAPAN_UNIQ)]
    overlap_games = int(games_by_day.reindex(shared, fill_value=0).sum())
    kpl_overlap_playing = int((kpl_games_by_day.reindex(shared, fill_value=0) > 0).sum())
    t5 = dict(
        schedule_overlap=dict(
            kpl_last_date=str(kpl_last.date()), dapan_first_date=str(dapan_dates.min().date()),
            shared_calendar_days=len(shared), kpl_playing_days_in_overlap=kpl_overlap_playing,
            dapan_games_in_overlap=overlap_games,
            kpl_games_in_overlap=int(kpl_games_by_day.reindex(shared, fill_value=0).sum()),
            implication="KPL series cannot be observed after 10-27; the diffusion lag test "
                        "is bounded to <=23 days, and cross-correlation at L>14 uses <18 day-pairs.",
        ),
        version_changes_targets=[
            dict(hero=str(r.hero_id), name=nm(int(r.hero_id), kb), date=str(r.dt.date()),
                 version=str(r.version), direction=int(r.direction), changes=int(r.changes))
            for r in tgt.sort_values("dt").itertuples(index=False)
        ],
        version_changes_none_for_kpl_unique=bool(not win[win.hero_id.isin(KPL_UNIQ)].shape[0]),
        note="no hero_version_changes rows in 2026-09-01..11-19 for the 8 KPL-unique "
             "heroes -> their dapan ban-rate trends are not directly driven by in-window "
             "patch changes; 107 (10-15 neutral) and 585 (09-09 nerf, 10-21 neutral) are confounded.",
    )
    # sensitivity: drop patch days 10-29 and 11-05 from dapan series and redo aggregate peak
    keep = ~dapan_dates.isin([pd.Timestamp("2026-10-29"), pd.Timestamp("2026-11-05")])
    agg2 = {}
    for L in LAGS:
        rs = []
        for hid in KPL_UNIQ:
            kk_all = np.asarray(series[hid]["k"])[keep]
            dd_all = np.asarray(series[hid]["d"])[keep]
            kk, dd = kk_all[:len(kk_all) - L], dd_all[L:]
            ok = np.isfinite(kk) & np.isfinite(dd)
            if ok.sum() >= 8 and np.std(kk[ok]) > 1e-12 and np.std(dd[ok]) > 1e-12:
                rs.append(float(np.corrcoef(kk[ok], dd[ok])[0, 1]))
        agg2[str(L)] = round(float(np.tanh(np.mean(np.arctanh(np.clip(rs, -0.999, 0.999))))), 4) if rs else None
    peak2 = max((L for L in LAGS if agg2[str(L)] is not None), key=lambda L: agg2[str(L)])
    t5["sensitivity_drop_patch_days"] = dict(
        dropped=["2026-10-29", "2026-11-05"], peak_lag=peak2,
        peak_mean_r=agg2[str(peak2)], profile=agg2,
    )

    result["task1"], result["task4"], result["task5"] = t1, t4, t5
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    print("WROTE", OUT, os.path.getsize(OUT), "bytes")
    print("aggregate peak lag:", peak_agg, "mean r:", agg[str(peak_agg)]["r_mean"],
          "perm p:", round(p_perm, 4))
    print("target ranks:", target_ranks)


if __name__ == "__main__":
    main()
