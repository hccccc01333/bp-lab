# -*- coding: utf-8 -*-
"""D12 task 2/3: KPL strong-combo frequency diffusion & strong-counter direction drift.

READ-ONLY on source data. Outputs dapan_bp/findings/D12_combo_counter.json.

Caliber:
- dapan frequency: peak_bp_fresh.parquet 4688 games / 2026-10-18..11-19, all picks
  (no win label needed for task 2). Combo rate = teams-with-both / n_teams.
  'Relative to same-hero baseline' = lift = obs / expected, expected = nA*nB/n_teams
  where nA/n_teams and nB/n_teams are SAME-DAY marginal pick rates (controls version heat
  and ban squeeze). Pooled per window with +0.5 smoothing.
- dapan counter direction: d3_common.load_fresh_labeled() (2976 games, winCamp-derived
  true team win; target_won NOT used). Head-to-head = games where A and B on opposing teams.
- windows: W1 10-18..10-28, W2 10-29..11-10, W3 11-11..11-19 (task-specified split).
"""
from __future__ import annotations
import os, sys, json, math
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
BASE = os.path.join(ROOT, "dapan_bp", "data", "processed")
OUT = os.path.join(ROOT, "dapan_bp", "findings", "D12_combo_counter.json")
sys.path.insert(0, os.path.join(ROOT, "dapan_bp", "scripts"))
from d3_common import load_hero_kb, nm, load_fresh_labeled
from pathlib import Path

W1 = (pd.Timestamp("2026-10-18"), pd.Timestamp("2026-10-28"))
W2 = (pd.Timestamp("2026-10-29"), pd.Timestamp("2026-11-10"))
W3 = (pd.Timestamp("2026-11-11"), pd.Timestamp("2026-11-19"))
WINDOWS = {"W1_1018_1028": W1, "W2_1029_1110": W2, "W3_1111_1119": W3}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def main():
    kb = load_hero_kb()
    d3 = json.load(open(os.path.join(ROOT, "dapan_bp", "findings", "D3_transfer.json"),
                        encoding="utf-8"))
    result = {"meta": {}, "task2": {}, "task3": {}}

    # ------------------------------------------------------------------ #
    # dapan daily team-pick counts (fresh, all games)
    # ------------------------------------------------------------------ #
    p = pd.read_parquet(os.path.join(BASE, "peak_bp_fresh.parquet"))
    p["dt"] = pd.to_datetime(p.date)
    picks = p[p.kind == "pick"].copy()
    teams = []
    for (gk, tm), sub in picks.groupby(["game_key", "team"]):
        ids = tuple(int(x) for x in sub.hero_id.tolist())
        if len(ids) != 5:
            continue
        teams.append((sub.dt.iloc[0], ids))
    n_games = p.game_key.nunique()
    result["meta"] = dict(
        dapan_games=int(n_games), dapan_teams=len(teams),
        dapan_window=[str(p.dt.min().date()), str(p.dt.max().date())],
        windows={k: dict(start=str(v[0].date()), end=str(v[1].date())) for k, v in WINDOWS.items()},
        combo_lift="obs(teams with both) / (nA*nB/n_teams), nA/nB = same-day marginal pick counts; "
                   "+0.5 smoothing on both obs and exp when pooling",
        counter_label="winCamp-derived team win via d3_common.load_fresh_labeled(); target_won unused",
        n_kpl_combos=len(d3["combos"]["rows"]), n_kpl_counters=len(d3["counters"]["rows"]),
    )

    # daily marginal counts
    daily = defaultdict(lambda: dict(n_teams=0, hero=defaultdict(int), combo=defaultdict(int)))
    combo_ids = {}
    for row in d3["combos"]["rows"]:
        ids = []
        ok = True
        for part in row["label"].split("+"):
            hid = kb["id_by_name"].get(part.strip())
            if hid is None:
                ok = False
                break
            ids.append(int(hid))
        if ok and len(ids) == 2:
            combo_ids[row["label"]] = tuple(sorted(ids))
    for dt, ids in teams:
        d = daily[dt]
        d["n_teams"] += 1
        for h in set(ids):
            d["hero"][h] += 1
        for lbl, pair in combo_ids.items():
            if pair[0] in ids and pair[1] in ids:
                d["combo"][lbl] += 1

    # window aggregates
    def window_stats(lbl):
        out = {}
        for wname, (s, e) in WINDOWS.items():
            obs = exp = nteams = 0
            for dt, d in daily.items():
                if not (s <= dt <= e):
                    continue
                nt = d["n_teams"]
                nteams += nt
                obs += d["combo"].get(lbl, 0)
                pair = combo_ids[lbl]
                exp += d["hero"].get(pair[0], 0) * d["hero"].get(pair[1], 0) / max(nt, 1)
            rate = obs / max(nteams, 1)
            lift = (obs + 0.5) / (exp + 0.5) if exp > 0 else None
            out[wname] = dict(obs=obs, n_teams=nteams, rate=round(rate, 5),
                              expected=round(exp, 2), lift=round(lift, 4) if lift else None)
        return out

    # KPL combo peak month from games.parquet (read-only), cached per unique pair
    g = pd.read_parquet(os.path.join(BASE, "games.parquet"))
    g["ym"] = pd.to_datetime(g.date).dt.to_period("M")
    recent = g[g.ym >= pd.Period("2025-01", "M")].copy()
    monthly_cache = {}
    for pair in set(combo_ids.values()):
        mm = {}
        for ym, sub in recent.groupby("ym"):
            n_pair = sum((pair[0] in r.picks_blue and pair[1] in r.picks_blue) or
                         (pair[0] in r.picks_red and pair[1] in r.picks_red)
                         for r in sub.itertuples(index=False))
            mm[str(ym)] = n_pair
        monthly_cache[pair] = mm

    rows2 = []
    for row in d3["combos"]["rows"]:
        lbl = row["label"]
        if lbl not in combo_ids:
            continue
        pair = combo_ids[lbl]
        mm = monthly_cache[pair]
        peak = max(mm, key=lambda k: mm[k])
        recent_kpl = sum(mm.get(m, 0) for m in ["2026-09", "2026-10"])
        ws = window_stats(lbl)
        l1 = ws["W1_1018_1028"]["lift"]; l3 = ws["W3_1111_1119"]["lift"]
        rows2.append(dict(
            label=lbl, ids=list(pair), kpl_n=row["kpl_n"], kpl_wr=row["kpl_wr"],
            kpl_lift=row["kpl_lift"], kpl_fdr=row["kpl_fdr"],
            kpl_peak_month=peak, kpl_peak_n=mm[peak],
            kpl_last2m_n=int(recent_kpl),
            kpl_recent=bool(peak >= "2026-07" or recent_kpl >= 5),
            windows=ws, lift_W3_minus_W1=round(l3 - l1, 4) if (l1 and l3) else None,
            transfer_static=row["transfer"],
        ))
    # DiD: KPL-recent vs KPL-old combos, lift change W1->W3
    rec = [r["lift_W3_minus_W1"] for r in rows2 if r["kpl_recent"] and r["lift_W3_minus_W1"] is not None]
    old = [r["lift_W3_minus_W1"] for r in rows2 if not r["kpl_recent"] and r["lift_W3_minus_W1"] is not None]
    def _desc(x):
        if len(x) < 2:
            return dict(n=len(x), mean=None)
        return dict(n=len(x), mean=round(float(np.mean(x)), 4),
                    median=round(float(np.median(x)), 4),
                    share_positive=round(float(np.mean(np.array(x) > 0)), 4))
    tt = stats.ttest_ind(rec, old, equal_var=False) if len(rec) > 2 and len(old) > 2 else None
    result["task2"] = dict(
        n_combos_evaluated=len(rows2),
        n_kpl_recent=sum(r["kpl_recent"] for r in rows2),
        did_lift_change=dict(kpl_recent=_desc(rec), kpl_old=_desc(old),
                             diff_of_means=round(float(np.mean(rec) - np.mean(old)), 4)
                             if rec and old else None,
                             welch_p=round(float(tt.pvalue), 5) if tt else None),
        share_all_combos_lift_up_W3=int(sum(1 for r in rows2 if r["lift_W3_minus_W1"] and
                                            r["lift_W3_minus_W1"] > 0)),
        featured=[r for r in rows2 if r["label"] in
                  ["孙尚香+太乙真人", "鲁班七号+鲁班大师", "赵云+狂铁", "曹操+女娲", "赵云+张良"]],
        rows=rows2,
        interpretation="diffusion predicts KPL-recent combos' dapan relative lift rises "
                       "from W1 to W3 more than KPL-old combos (positive DiD)",
    )

    # ------------------------------------------------------------------ #
    # TASK 3: counter direction by window
    # ------------------------------------------------------------------ #
    ft = load_fresh_labeled()
    ft["dt"] = pd.to_datetime(ft.date)
    name2id = kb["id_by_name"]
    rows3 = []
    for row in d3["counters"]["rows"]:
        a, b = name2id.get(row["a"]), name2id.get(row["b"])
        if a is None or b is None:
            continue
        rec = dict(a=row["a"], b=row["b"], ids=[int(a), int(b)], lane=row.get("lane_a"),
                   kpl_n=row["kpl_n"], kpl_wr=row["kpl_wr"],
                   d91_dir=row.get("d91"), n91=row.get("n91"),
                   transfer_static=row["transfer"], windows={})
        for wname, (s, e) in WINDOWS.items():
            sub = ft[(ft.dt >= s) & (ft.dt <= e)]
            w = nwin = 0
            for r in sub.itertuples(index=False):
                pk = set(r.picks)
                if a in pk and b not in pk:
                    w += int(r.win); nwin += 1
                elif b in pk and a not in pk:
                    w += 1 - int(r.win); nwin += 1
            if nwin >= 3 and w not in (nwin / 2,):
                lo, hi = wilson(w, nwin)
                rec["windows"][wname] = dict(n=nwin, wins=w, wr=round(w / nwin, 4),
                                             ci=[round(lo, 4), round(hi, 4)],
                                             agrees_kpl=bool(w / nwin > 0.5))
            else:
                rec["windows"][wname] = dict(n=nwin, wins=w,
                                             wr=round(w / nwin, 4) if nwin else None,
                                             ci=None, agrees_kpl=None)
        rows3.append(rec)
    # aggregate agreement rate per window on pairs with a usable direction
    agg3 = {}
    for wname in WINDOWS:
        usable = [r for r in rows3 if r["windows"][wname]["agrees_kpl"] is not None]
        k = sum(1 for r in usable if r["windows"][wname]["agrees_kpl"])
        n = len(usable)
        lo, hi = wilson(k, n) if n else (float("nan"), float("nan"))
        agg3[wname] = dict(n_pairs=n, agrees=k, rate=round(k / n, 4) if n else None,
                           ci=[round(lo, 4), round(hi, 4)] if n else None,
                           n_headtohead=sum(r["windows"][wname]["n"] for r in usable))
    result["task3"] = dict(
        n_labelled_games=int(len(ft)),
        n_counters_evaluated=len(rows3),
        agreement_by_window=agg3,
        rows=rows3,
        interpretation="diffusion predicts agreement with KPL counter direction rises "
                       "W1->W3; chance level 0.5 (ties excluded), D9 notes small-n null=0.4253",
    )

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    print("WROTE", OUT, os.path.getsize(OUT), "bytes")
    print("Task2 DiD:", result["task2"]["did_lift_change"])
    print("Task3 agreement:", agg3)


if __name__ == "__main__":
    a = b = None
    main()
