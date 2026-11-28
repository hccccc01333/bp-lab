# -*- coding: utf-8 -*-
"""D13 supplementary: (1) fix UB2 feature-stat mismatch, (2) all-peak memory ceiling,
(3) role-oracle ceiling. Updates findings/D13_bounds.json in place.

UB2 first run used train features built with all-peak stats but test features built with
frozen 624-game stats -> distribution mismatch. Here BOTH sides use the same all-peak stats.
"""
import gc
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from d8_common import (FEATURES, ROLES, load_games, split_games, load_roles, load_external,
                       build_train_stats, build_matrix, evaluate_rankings, save_json, FIND)
from d13_common import (load_fresh_games, ranks_from_scores, fit_predict)

t0 = time.time()
CUT = pd.Timestamp("2026-11-11").date()
peak_games, allh = load_games()
tr, te, _ = split_games(peak_games, "strict")
trg = [g for g in peak_games if g["game_key"] in tr]
fresh_games = load_fresh_games(min_date=CUT)
allh_fresh = sorted(set(allh) | {646})
roles = load_roles(); defmap = roles[0]; ext = load_external()
IDX = {f: i for i, f in enumerate(FEATURES)}

# ---------- (1) corrected UB2: expanded train, identical stats on both sides ----------
def add_new_hero_stats(ts):
    den = ts["n_train"] + 0.5 * len(allh)
    for h in allh_fresh:
        if h not in ts["pop_pick"]:
            ts["pop_pick"][h] = 0.5 / den
            ts["pop_ban"][h] = 0.5 / den
            ts["squeeze"][h] = ts["pop_pick"][h] / (1 - min(ts["pop_ban"][h], .95) + 1e-6)
            ts["repeat"][h] = 0.0
    return ts

ts_all = add_new_hero_stats(build_train_stats(peak_games, allh, ext))
Xtr_all, ytr_all, _, mtr_all = build_matrix(
    peak_games, allh, ts_all, ext, roles, use_external=False, phases=["pick1", "pick2"])
gtr_all = np.array([m[1] for m in mtr_all])
Xfr, yfr, _, mfr = build_matrix(fresh_games, allh_fresh, ts_all, ext, roles,
                                use_external=False, phases=["pick1", "pick2"],
                                keep_keys={g["game_key"] for g in fresh_games})
ge = np.array([m[1] for m in mfr])
sc = np.empty(len(mfr), dtype=float)
for mt, me, model in [(gtr_all < 12, ge < 12, "lgbm"), (gtr_all >= 12, ge >= 12, "logit")]:
    sc[me] = fit_predict(Xtr_all[mt], ytr_all[mt], Xfr[me], FEATURES, model, IDX)
rk, tg = ranks_from_scores(mfr, yfr, sc)
r_exp = evaluate_rankings(rk, tg)
rk0, tg0 = ranks_from_scores(mfr, yfr, np.array([ts_all["pop_pick"][m[4]] for m in mfr]))
r0 = evaluate_rankings(rk0, tg0)
print(f"[UB2 fixed] expanded-train(2978) fresh Top1={r_exp['top1']:.4f} Top3={r_exp['top3']:.4f} "
      f"base={r0['top1']:.4f} n={r_exp['n']}", flush=True)
del Xtr_all, ytr_all, mtr_all, Xfr, yfr, mfr, sc
gc.collect()

# ---------- (2) all-peak memory pool: full-prefix modal on fresh out ----------
ts_frozen = add_new_hero_stats(build_train_stats(trg, allh, ext))
def sig_full_from_acts(g, ai, go, actor):
    acts = g["actions"][:ai]
    return (go, actor,
            tuple(sorted(a["hero_id"] for a in acts if a["team"] == actor and a["kind"] == "pick")),
            tuple(sorted(a["hero_id"] for a in acts if a["team"] != actor and a["kind"] == "pick")),
            tuple(sorted(a["hero_id"] for a in acts if a["team"] == actor and a["kind"] == "ban")),
            tuple(sorted(a["hero_id"] for a in acts if a["team"] != actor and a["kind"] == "ban")))

mem_tab = defaultdict(Counter)
for g in peak_games:
    for ai, a in enumerate(g["actions"]):
        if a["kind"] != "pick":
            continue
        s = sig_full_from_acts(g, ai, a["global_order"], a["team"])
        # signature includes go/actor; target is a["hero_id"]
        mem_tab[s][a["hero_id"]] += 1
modal = {s: max(c.items(), key=lambda kv: (kv[1], -kv[0]))[0] for s, c in mem_tab.items()}
hit = seen = n = 0
for g in fresh_games:
    for ai, a in enumerate(g["actions"]):
        if a["kind"] != "pick":
            continue
        n += 1
        s = sig_full_from_acts(g, ai, a["global_order"], a["team"])
        p = modal.get(s)
        if p is not None:
            seen += 1
        else:
            # fallback: most popular legal hero by frozen train popularity
            used = {x["hero_id"] for x in g["actions"][:ai]}
            p = max((h for h in allh_fresh if h not in used),
                    key=lambda h: (ts_frozen["pop_pick"][h], -h))
        hit += (p == a["hero_id"])
print(f"[UB3 all-peak memory] fresh full-sig accuracy={hit/n:.4f} seen={seen/n:.4f} n={n}", flush=True)

# ---------- (3) role-oracle ceiling: restrict to next hero's default role ----------
def role_oracle(games, pool, score, tag):
    hit = n = 0
    for g in games:
        acts = g["actions"]
        for ai, a in enumerate(acts):
            if a["kind"] != "pick":
                continue
            n += 1
            r = defmap.get(a["hero_id"])
            used = {x["hero_id"] for x in acts[:ai]}
            cand = [h for h in pool if h not in used and defmap.get(h) == r]
            if not cand:
                continue
            p = max(cand, key=lambda h: (score.get(h, 0.0), -h))
            hit += (p == a["hero_id"])
    return dict(top1=hit / n, n=n, kind=tag)

peg = [g for g in peak_games if g["game_key"] in te]
role_pe = role_oracle(peg, allh, ts_frozen["pop_pick"], "train_popularity")
role_fr = role_oracle(fresh_games, allh_fresh, ts_frozen["pop_pick"], "train_popularity")
print(f"[UB role-oracle] peak={role_pe['top1']:.4f} fresh={role_fr['top1']:.4f}", flush=True)

# ---------- update JSON ----------
path = os.path.join(FIND, "D13_bounds.json")
d = __import__("json").load(open(path, encoding="utf-8"))
d["UB2_expanded_train_fresh"] = dict(
    model={k: v for k, v in r_exp.items() if k != "per"},
    baseline={k: v for k, v in r0.items() if k != "per"},
    train="all 2,978 peak games (<11-11), legitimate extra data vs frozen 624",
    note="corrected: train and test feature matrices both built with the SAME all-peak stats "
         "(first run mixed stats and understated performance)",
)
d["UB3_all_peak_memory_fresh"] = dict(accuracy=hit / n, sig_seen_rate=seen / n, n=n,
                                       note="modal full-prefix next hero from all 2,978 peak games, "
                                            "evaluated leave-window-out on fresh >=11-11")
d["UB_role_oracle"] = dict(peak_inwin=role_pe, fresh_out=role_fr,
                           note="candidates = legal heroes sharing the TRUE next hero's default role "
                                "(leaks the role but not the hero)")
d["meta"]["elapsed_s"] = round(time.time() - t0, 1)
save_json(d, path)
print("UPDATED D13_bounds.json", flush=True)
