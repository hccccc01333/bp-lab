# -*- coding: utf-8 -*-
"""D13 Tasks 2 & 3: information upper bounds + unpredictability decomposition.

Upper-bound ladder (all evaluated on PICK hands only, D8口径):
  UB0 random                : 1/|legal|
  UB1 full-sample popularity: rank by pick frequency computed on ALL data (peak+fresh)
                              including the eval window -> meta-prior leak ceiling
  UB2 full-data model       : model trained on all peak games (2,978) vs frozen 624,
                              evaluated on the fresh out window -> value of more same-type data
  UB3 prefix-template memory: modal next hero among TRAIN games sharing a prefix signature
                              (coarse / full). Legitimate; lower bound on prefix-only ceiling.
  UB4 player-pool oracle    : restrict candidates to the SAME game/team's actual 5 picks
                              (leak of future team composition), rank by train popularity
                              and by frozen D8 model score -> ceiling with perfect hero-pool
                              knowledge (the D5/D7 missing player-attribution information)
  UB5 perfect oracle        : 100% (trivial)

Unpredictability decomposition:
  H(Y), H(Y|S_coarse), I(Y;S), modal/LOO accuracy, per-group hero diversity.
  player_hash diversity per game (why no player attribution is possible).

Outputs: findings/D13_bounds.json
"""
import gc
import math
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from d8_common import (FEATURES, ROLES, load_games, split_games, load_roles, load_external,
                       build_train_stats, build_matrix, evaluate_rankings, decision_keys,
                       save_json, FIND)
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
from d13_common import (load_fresh_games, ranks_from_scores, fit_predict,
                        bootstrap_metric, entropy, modal_accuracy)

t0 = time.time()
CUT = pd.Timestamp("2026-11-11").date()

# --------------------------------------------------------------------------- #
# Data / frozen train
# --------------------------------------------------------------------------- #
peak_games, allh = load_games()
tr, te, _ = split_games(peak_games, "strict")
trg = [g for g in peak_games if g["game_key"] in tr]
peg = [g for g in peak_games if g["game_key"] in te]
fresh_games = load_fresh_games(min_date=CUT)
allh_fresh = sorted(set(allh) | {646})
roles = load_roles()
defmap = roles[0]
ext = load_external()
ts = build_train_stats(trg, allh, ext)
_den = ts["n_train"] + 0.5 * len(allh)
for h in [x for x in allh_fresh if x not in ts["pop_pick"]]:
    ts["pop_pick"][h] = 0.5 / _den
    ts["pop_ban"][h] = 0.5 / _den
    ts["squeeze"][h] = ts["pop_pick"][h] / (1.0 - min(ts["pop_ban"][h], .95) + 1e-6)
    ts["repeat"][h] = 0.0
IDX = {f: i for i, f in enumerate(FEATURES)}

# full-sample popularity (UB1): counts over ALL games incl. eval windows
allcnt = Counter()
for g in peak_games + load_fresh_games():
    for a in g["actions"]:
        if a["kind"] == "pick":
            allcnt[a["hero_id"]] += 1
n_all = len(peak_games) + len(load_fresh_games())
pop_all = {h: (allcnt[h] + 0.5) / (n_all + 0.5 * len(allh_fresh)) for h in allh_fresh}
print(f"[data] train={len(trg)} peak_eval={len(peg)} fresh_eval={len(fresh_games)} "
      f"all_games={n_all}", flush=True)

# frozen train matrix + phase masks
Xtr, ytr, _, mtr = build_matrix(trg, allh, ts, ext, roles, use_external=False, phases=["pick1", "pick2"])
gtr = np.array([m[1] for m in mtr])
print(f"[matrix/train] rows={Xtr.shape[0]}", flush=True)

# actions lookup for prefix reconstruction
acts_map = {}
for g in peak_games + fresh_games:
    acts_map[g["game_key"]] = g["actions"]


def sig_coarse(r):
    return (r["go"], r["actor"], r["kind"], r["missing"])


def sig_full(r):
    return (r["go"], r["actor"], r["kind"], r["our_picks"], r["opp_picks"],
            r["our_bans"], r["opp_bans"])


def make_records(meta, y):
    """One compact record per decision (no full candidate matrix)."""
    recs = []
    keys = decision_keys(meta)   # (game_key, global_order) — one decision per hand
    s = 0
    for e in range(1, len(keys) + 1):
        if e < len(keys) and keys[e] == keys[s]:
            continue
        gk, go, kind, actor, _ = meta[s]
        hs = np.array([m[4] for m in meta[s:e]], dtype=np.int64)
        yy = np.asarray(y[s:e])
        tgt = int(hs[np.where(yy == 1)[0][0]])
        acts = acts_map[gk][:go]
        op = tuple(sorted(a["hero_id"] for a in acts if a["team"] == actor and a["kind"] == "pick"))
        xp = tuple(sorted(a["hero_id"] for a in acts if a["team"] != actor and a["kind"] == "pick"))
        ob = tuple(sorted(a["hero_id"] for a in acts if a["team"] == actor and a["kind"] == "ban"))
        xb = tuple(sorted(a["hero_id"] for a in acts if a["team"] != actor and a["kind"] == "ban"))
        missing = tuple(sorted(set(ROLES) - {defmap.get(h) for h in op})) if kind == "pick" else ()
        gall = acts_map[gk]
        team_picks = tuple(sorted(a["hero_id"] for a in gall if a["team"] == actor and a["kind"] == "pick"))
        team_bans = tuple(sorted(a["hero_id"] for a in gall if a["team"] == actor and a["kind"] == "ban"))
        recs.append(dict(gk=gk, go=go, kind=kind, actor=actor, target=tgt,
                         legal=tuple(int(h) for h in hs), n_legal=len(hs),
                         our_picks=op, opp_picks=xp, our_bans=ob, opp_bans=xb,
                         missing=missing, team_picks=team_picks, team_bans=team_bans))
        s = e
    return recs


train_recs = make_records(mtr, ytr)
print(f"[debug] train decisions={len(train_recs)} distinct coarse sigs="
      f"{len(set(sig_coarse(r) for r in train_recs))}", flush=True)
# train signature tables (modal next hero)
def modal_table(recs, sigfn):
    tab = defaultdict(Counter)
    for r in recs:
        tab[sigfn(r)][r["target"]] += 1
    return {s: max(c.items(), key=lambda kv: (kv[1], -kv[0]))[0] for s, c in tab.items()}

tab_coarse = modal_table(train_recs, sig_coarse)
tab_full = modal_table(train_recs, sig_full)
print(f"[memory] train coarse sig={len(tab_coarse)} full sig={len(tab_full)}", flush=True)


def pop_argmax(rec, score):
    return max(rec["legal"], key=lambda h: (score.get(h, 0.0), -h))


def memory_eval(recs, table, score, tag):
    hit = seen = 0
    for r in recs:
        p = table.get(sig_coarse(r) if tag == "coarse" else sig_full(r))
        if p is None:
            p = pop_argmax(r, score)
        else:
            seen += 1
        hit += (p == r["target"])
    return dict(accuracy=hit / len(recs), n=len(recs), sig_seen_rate=seen / len(recs))


def loo_modal_eval(recs, sigfn, score):
    groups = defaultdict(list)
    for i, r in enumerate(recs):
        groups[sigfn(r)].append(i)
    hit = 0
    for i, r in enumerate(recs):
        g = groups[sigfn(r)]
        cnt = Counter(recs[j]["target"] for j in g if j != i)
        p = max(cnt.items(), key=lambda kv: (kv[1], -kv[0]))[0] if cnt else pop_argmax(r, score)
        hit += (p == r["target"])
    return dict(accuracy=hit / len(recs), n=len(recs), n_groups=len(groups))


def decompose(recs, sigfn, tag):
    groups = defaultdict(list)
    for r in recs:
        groups[sigfn(r)].append(r["target"])
    N = len(recs)
    hy = entropy(list(Counter(r["target"] for r in recs).values()))
    hcond = 0.0
    plug = 0.0
    sizes, divs, ents = [], [], []
    for s, ys in groups.items():
        w = len(ys) / N
        c = Counter(ys)
        hcond += w * entropy(list(c.values()))
        plug += w * modal_accuracy(list(c.values()))
        if len(ys) >= 10:
            sizes.append(len(ys)); divs.append(len(c)); ents.append(entropy(list(c.values())))
    return dict(tag=tag, n=N, n_groups=len(groups), H_Y=hy, H_Y_given_S=hcond,
                I_Y_S=hy - hcond, I_fraction=(hy - hcond) / hy if hy else 0.0,
                plug_in_max_acc=plug,
                median_group_n=float(np.median(sizes)) if sizes else None,
                median_distinct_heroes=float(np.median(divs)) if divs else None,
                median_group_entropy=float(np.median(ents)) if ents else None,
                n_groups_ge10=len(sizes))


def pool_oracle(recs, score, tag):
    """Restrict candidates to the game/team's actual 5 picks; rank by a global `score` dict."""
    hit = 0
    for r in recs:
        pool = [h for h in r["team_picks"] if h in r["legal"]]
        if not pool:
            continue
        pred = max(pool, key=lambda h: (score.get(h, 0.0), -h))
        hit += (pred == r["target"])
    return dict(top1=hit / len(recs), n=len(recs), kind=tag)


def pool_oracle_perdecision(recs, comps):
    """Rank the team's actual 5 picks by the model score WITHIN each decision."""
    hit = 0
    for r, c in zip(recs, comps):
        pool = [h for h in r["team_picks"] if h in c]
        if not pool:
            continue
        pred = max(pool, key=lambda h: (c[h], -h))
        hit += (pred == r["target"])
    return dict(top1=hit / len(recs), n=len(recs), kind="frozen_D8_model_score")


# --------------------------------------------------------------------------- #
# Per-window model scores (frozen D8), then free the big matrix
# --------------------------------------------------------------------------- #
def window_scores(games, keys, pool, tag):
    X, y, _, meta = build_matrix(games, pool, ts, ext, roles, use_external=False,
                                 phases=["pick1", "pick2"], keep_keys=keys)
    ge = np.array([m[1] for m in meta])
    sc = np.empty(len(meta), dtype=float)
    for mask_tr, mask_te, model in [(gtr < 12, ge < 12, "lgbm"), (gtr >= 12, ge >= 12, "logit")]:
        sc[mask_te] = fit_predict(Xtr[mask_tr], ytr[mask_tr], X[mask_te], FEATURES, model, IDX)
    recs = make_records(meta, y)
    # compress scores into per-decision dicts: legal heroes' scores, top1, plus pool
    comps = []
    s = 0
    keys2 = decision_keys(meta)
    for e in range(1, len(keys2) + 1):
        if e < len(keys2) and keys2[e] == keys2[s]:
            continue
        hs = [m[4] for m in meta[s:e]]
        scs = sc[s:e]
        d = {h: float(v) for h, v in zip(hs, scs)}
        comps.append(d)
        s = e
    assert len(comps) == len(recs)
    print(f"[window/{tag}] rows={X.shape[0]} decisions={len(recs)}", flush=True)
    del X, y, meta, sc
    gc.collect()
    return recs, comps


recs_pe, comp_pe = window_scores(peak_games, te, allh, "peak_inwin")
recs_fr, comp_fr = window_scores(fresh_games, {g["game_key"] for g in fresh_games}, allh_fresh, "fresh_out")

# --------------------------------------------------------------------------- #
# UB2: expanded-train model on fresh (train on ALL peak games before fresh >=11-11)
# --------------------------------------------------------------------------- #
Xall_peak, yall_peak, _, mall_peak = build_matrix(
    peak_games, allh, build_train_stats(peak_games, allh, ext), ext, roles,
    use_external=False, phases=["pick1", "pick2"])
gall = np.array([m[1] for m in mall_peak])
print(f"[matrix/all-peak-train] rows={Xall_peak.shape[0]}", flush=True)
# rebuild fresh eval matrix (freed above)
Xfr2, yfr2, _, mfr2 = build_matrix(fresh_games, allh_fresh, ts, ext, roles, use_external=False,
                                   phases=["pick1", "pick2"],
                                   keep_keys={g["game_key"] for g in fresh_games})
ge2 = np.array([m[1] for m in mfr2])
sc_exp = np.empty(len(mfr2), dtype=float)
for mask_tr, mask_te, model in [(gall < 12, ge2 < 12, "lgbm"), (gall >= 12, ge2 >= 12, "logit")]:
    sc_exp[mask_te] = fit_predict(Xall_peak[mask_tr], yall_peak[mask_tr], Xfr2[mask_te], FEATURES, model, IDX)
rk_exp, tg_exp = ranks_from_scores(mfr2, yfr2, sc_exp)
r_exp = evaluate_rankings(rk_exp, tg_exp)
rk_exp_pop, _ = ranks_from_scores(mfr2, yfr2, np.array([ts["pop_pick"][m[4]] for m in mfr2]))
r_exp_pop = evaluate_rankings(rk_exp_pop, tg_exp)
print(f"[UB2 expanded-train] fresh Top1={r_exp['top1']:.4f} Top3={r_exp['top3']:.4f} "
      f"base={r_exp_pop['top1']:.4f} n={r_exp['n']}", flush=True)
del Xall_peak, yall_peak, mall_peak, Xfr2, yfr2, mfr2, sc_exp
gc.collect()

# --------------------------------------------------------------------------- #
# Assemble bounds per window
# --------------------------------------------------------------------------- #
def rank_by_score(recs, score):
    out = []
    for r in recs:
        rk = sorted(r["legal"], key=lambda h: (-score.get(h, 0.0), h))
        out.append(rk)
    return out


def eval_recs(recs, rk):
    c1 = c3 = 0
    for r, rr in zip(recs, rk):
        p = rr.index(r["target"]) + 1
        c1 += p <= 1; c3 += p <= 3
    return dict(top1=c1 / len(recs), top3=c3 / len(recs), n=len(recs))


out = {"meta": dict(
    task="D13 Task2 information upper bounds + Task3 unpredictability decomposition",
    unit="pick hands only (go 6-11, 16-19); 10 per game",
    frozen_train="peak < 2026-11-01 (624 games), same as D8",
    windows=dict(peak_inwin=dict(n_games=len(peg), window=[str(min(g["date"] for g in peg)),
                                                          str(max(g["date"] for g in peg))]),
                 fresh_out=dict(n_games=len(fresh_games),
                                window=[str(min(g["date"] for g in fresh_games)),
                                        str(max(g["date"] for g in fresh_games))])),
    definitions=dict(
        UB0="random among legal heroes (~1/124)",
        UB1="popularity from ALL games incl. eval window (meta-prior leak)",
        UB2="model trained on ALL 2,978 peak games (vs 624) evaluated on fresh out; legitimate extra data",
        UB3="modal next hero among TRAIN games sharing prefix signature (coarse=go/actor/missing-roles; "
            "full=exact visible ban/pick sets); fallback to train popularity when unseen",
        UB4="candidates restricted to the SAME game/team's actual 5 picks (leaks future team composition); "
            "rank by train popularity / frozen D8 model score",
        UB5="perfect oracle = 100%",
    ),
    elapsed_s=round(time.time() - t0, 1),
)}

for tag, recs, comps in [("peak_inwin", recs_pe, comp_pe), ("fresh_out", recs_fr, comp_fr)]:
    # random baseline
    ub0 = float(np.mean([1.0 / r["n_legal"] for r in recs]))
    # UB1 full-sample popularity
    r_ub1 = eval_recs(recs, rank_by_score(recs, pop_all))
    # prefix memory
    mem_coarse = memory_eval(recs, tab_coarse, ts["pop_pick"], "coarse")
    mem_full = memory_eval(recs, tab_full, ts["pop_pick"], "full")
    loo_coarse = loo_modal_eval(recs, sig_coarse, ts["pop_pick"])
    dec_c = decompose(recs, sig_coarse, "coarse(go,actor,missing-roles)")
    dec_f = decompose(recs, sig_full, "full(visible ban/pick sets)")
    # player-pool oracle
    pool_pop = pool_oracle(recs, ts["pop_pick"], "train_popularity")
    pool_model = pool_oracle_perdecision(recs, comps)
    # model top1 in pool rate
    top1_in_pool = sum(1 for r, c in zip(recs, comps)
                       if max(c, key=lambda h: (c[h], -h)) in r["team_picks"]) / len(recs)
    out[tag] = dict(
        n_decisions=len(recs), UB0_random=ub0,
        UB1_full_sample_popularity=r_ub1,
        UB3_prefix_memory=dict(coarse=mem_coarse, full=mem_full, loo_coarse=loo_coarse),
        UB4_player_pool_oracle=dict(popularity=pool_pop, model=pool_model,
                                    model_global_top1_in_pool_rate=top1_in_pool),
        decomposition=dict(coarse=dec_c, full=dec_f),
    )
    print(f"[{tag}] UB0={ub0:.4f} UB1pop={r_ub1['top1']:.4f} "
          f"mem_coarse={mem_coarse['accuracy']:.4f} mem_full={mem_full['accuracy']:.4f} "
          f"loo_coarse={loo_coarse['accuracy']:.4f} "
          f"pool_pop={pool_pop['top1']:.4f} pool_model={pool_model['top1']:.4f} "
          f"H(Y)={dec_c['H_Y']:.3f} I/H={dec_c['I_fraction']:.3f}", flush=True)

out["UB2_expanded_train_fresh"] = dict(
    model={k: v for k, v in r_exp.items() if k != "per"},
    baseline={k: v for k, v in r_exp_pop.items() if k != "per"},
    train="all 2,978 peak games (<11-11), legitimate extra data vs frozen 624",
)

# player_hash diversity (why player attribution is impossible)
q = pd.read_parquet(os.path.join(
    str(ROOT / "dapan_bp" / "data" / "processed"), "player_bp_peak.parquet"))
hdiv = q.groupby("gameSeq").player_hash.nunique()
out["player_attribution"] = dict(
    peak_games=int(hdiv.shape[0]),
    median_distinct_hash_per_game=float(hdiv.median()),
    share_games_single_hash=float((hdiv == 1).mean()),
    note="D5/D7: player_hash is the capture logger, not the pick executor; "
         "95% games share one hash -> no per-player hero pool can be built.",
)

save_json(out, os.path.join(FIND, "D13_bounds.json"))
print("WROTE D13_bounds.json", round(time.time() - t0, 1), "s", flush=True)
