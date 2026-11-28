# -*- coding: utf-8 -*-
"""D8 common utilities: leakage-safe next-hand prediction features and metrics.

Design rules (from CONSTITUTION / LEDGER / D2 report):
  * Source data read-only; only writes under dapan_bp.
  * NEVER use target_won as team win; not needed for next-hand prediction, but kept out on purpose.
  * All popularity / partner / repeat stats built from TRAIN games only.
  * KPL combo library (D3_combos.json) and 91m matchup table are EXTERNAL knowledge bases
    (KPL games end 2026-10-27, before D8 strict test >=11-01); D3's fresh combo library is
    built from 10-18 -> 11-19 games INCLUDING the test window -> MUST NOT be used as feature.
  * Evaluation: candidate = hero not yet banned/picked in visible prefix; rank all legal heroes.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

HERE = os.path.dirname(__file__)
BASE = ROOT / "dapan_bp" / "data" / "processed"
FIND = ROOT / "dapan_bp" / "findings"
OUT = ROOT / "dapan_bp" / "reports"
KB = ROOT / "dapan_bp" / "data" / "kb"
ROLES = ["对抗路", "中路", "打野", "游走", "发育路"]
PHASES = {**{i: "ban1" for i in range(0, 6)},
          **{i: "pick1" for i in range(6, 12)},
          **{i: "ban2" for i in range(12, 16)},
          **{i: "pick2" for i in range(16, 20)}}


def norm_name(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.strip().replace(" ", "")
    if s.startswith("元流之子_"):
        s = "元流之子(" + s.split("_", 1)[1] + ")"
    return s


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_games():
    """One dict per game: key, date, ts, ordered 20 actions."""
    d = pd.read_parquet(os.path.join(BASE, "player_bp_peak.parquet"))
    d["game_key"] = d.gameSvr.astype(str) + "_" + d.gameSeq.astype(str)
    d = d.drop_duplicates(["game_key", "global_order"], keep="first").copy()
    d["hero_id"] = d.hero_id.astype(int)
    d["date"] = pd.to_datetime(d.battle_time, errors="coerce", utc=True).dt.date
    games = []
    for gk, sub in d.groupby("game_key", sort=False):
        sub = sub.sort_values("global_order")
        actions = sub[["global_order", "team", "kind", "hero_id", "order", "phase"]].to_dict("records")
        games.append(dict(game_key=gk, date=sub.date.iloc[0], ts=float(sub.battle_ts.iloc[0]),
                          actions=actions, master=float(sub.masterScore.iloc[0])))
    games.sort(key=lambda g: g["ts"])
    allh = sorted(set(d.hero_id))
    return games, allh


def split_games(games, mode="strict"):
    """Return (train_keys, test_keys). 'd2' reproduces D2 70/10/20 chronological split;
    'strict' = train date < 2026-11-01, test date >= 2026-11-01."""
    if mode == "d2":
        n = len(games); ntr = int(n * .7); nva = int(n * .8)
        return ({g["game_key"] for g in games[:ntr]},
                {g["game_key"] for g in games[nva:]},
                {g["game_key"] for g in games[ntr:nva]})
    tr = {g["game_key"] for g in games if g["date"] < pd.Timestamp("2026-11-01").date()}
    te = {g["game_key"] for g in games if g["date"] >= pd.Timestamp("2026-11-01").date()}
    return tr, te, set()


# --------------------------------------------------------------------------- #
# Knowledge bases (built from TRAIN only or external, never from full dapan data)
# --------------------------------------------------------------------------- #
def load_roles():
    r = pd.read_csv(os.path.join(KB, "hero_roles_133.csv"))
    defmap = r.set_index("hero_id")["default_role"].to_dict()
    alt = {}
    for _, row in r.iterrows():
        a = set()
        v = row.get("alt_roles")
        if isinstance(v, str):
            a |= {x for x in re.split(r"[|;,/]", v) if x in ROLES}
        alt[int(row.hero_id)] = a | ({defmap[int(row.hero_id)]} if int(row.hero_id) in defmap else set())
    kpl = r.set_index("hero_id")["kpl_role"].to_dict()
    return defmap, alt, kpl


def load_external():
    """KPL combo library, KPL matchups, 91m table, official counters, prior snapshot.
    All are external static KBs (not derived from strict test-window dapan games).
    """
    combos = json.load(open(os.path.join(FIND, "D3_combos.json"), encoding="utf-8"))
    cnt = json.load(open(os.path.join(FIND, "D3_counters.json"), encoding="utf-8"))
    kpl_partner = defaultdict(float)
    for key, v in combos["libraries"]["kpl_recent"]["combos"].items():
        if v["size"] == 2 and v["n"] >= 30:
            a, b = v["ids"]
            kpl_partner[(a, b)] = float(v["n"]); kpl_partner[(b, a)] = float(v["n"])
    kpl_counter = defaultdict(float)   # (a,b): a beats b
    for v in cnt["kpl_matchups"]["all_n30"]:
        kpl_counter[(int(v["a"]), int(v["b"]))] = float(v["wr"]) - .5
    pr = pd.read_parquet(os.path.join(BASE, "dapan_prior.parquet")).set_index("hero_id")
    prior_pick = pr["peak_pick_rate"].replace(0, np.nan).to_dict()
    prior_ban = pr["peak_ban_rate"].replace(0, np.nan).to_dict()
    prior_win = pr["peak_win_rate"].replace(0, np.nan).to_dict()

    # 91m table: same-lane good/hard. "subject good vs opp" => subject counters opp.
    txt = open(os.path.join(OUT, "91m_matchups.md"), encoding="utf-8").read()
    kb = json.load(open(os.path.join(FIND, "D3_combos.json"), encoding="utf-8"))
    roles = pd.read_csv(os.path.join(KB, "hero_roles_133.csv"))
    id_by_name = {}
    for _, row in roles.iterrows():
        if pd.notna(row.hero_id):
            id_by_name[norm_name(row.get("hero_name"))] = int(row.hero_id)
    # also names from abilities/lanes tables are in load_hero_kb; use d3_common for full mapping
    sys.path.insert(0, HERE)
    from d3_common import load_hero_kb
    hk = load_hero_kb()
    id_by_name.update(hk["id_by_name"])
    official = hk["counters"]  # (a,b): a counters b
    c91 = defaultdict(float)
    subject = None
    for line in txt.splitlines():
        m = re.match(r"### ([^（]+)（([^，]+)，", line)
        if m:
            subject = norm_name(m.group(1)); continue
        if not line.startswith("|") or subject is None:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 6 or cells[0] in {"好打"} or set(cells[0]) <= set("- "):
            continue
        sid = id_by_name.get(subject)
        for nm_i, n_i, wr_i, direction in [(0, 1, 2, "good"), (3, 4, 5, "hard")]:
            oid = id_by_name.get(norm_name(cells[nm_i]))
            if sid is None or oid is None:
                continue
            # good: subject beats opp; hard: opp beats subject
            if direction == "good":
                c91[(sid, oid)] += 1.0
            else:
                c91[(oid, sid)] += 1.0
    return dict(kpl_partner=kpl_partner, kpl_counter=kpl_counter, c91=c91,
                official=official, prior_pick=prior_pick, prior_ban=prior_ban,
                prior_win=prior_win, id_by_name=id_by_name)


def build_train_stats(train_games, allh, ext):
    """All statistics derived ONLY from train games (no test rows)."""
    A = set(allh)
    cnt_pick = defaultdict(float); cnt_ban = defaultdict(float)
    pair_after = defaultdict(float)      # (a,b): a picked before b in same team
    pair_team = defaultdict(float)       # unordered team co-pick
    hero_pick_rows = defaultdict(float)  # hero pick count
    hero_repeat = defaultdict(float)     # hero picked again by same player-hash (proxy)
    ph = defaultdict(lambda: defaultdict(int))
    n_train = len(train_games)
    for g in train_games:
        acts = g["actions"]
        picks = [a for a in acts if a["kind"] == "pick"]
        bans = [a for a in acts if a["kind"] == "ban"]
        for a in picks:
            cnt_pick[a["hero_id"]] += 1; hero_pick_rows[a["hero_id"]] += 1
        for a in bans:
            cnt_ban[a["hero_id"]] += 1
        for side in ("blue", "red"):
            team_picks = [(a["global_order"], a["hero_id"]) for a in picks if a["team"] == side]
            team_picks.sort()
            ids = [h for _, h in team_picks]
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    pair_after[(ids[i], ids[j])] += 1
                    pair_team[tuple(sorted((ids[i], ids[j])))] += 1
    # smoothed rates with uniform prior
    alpha = 0.5
    den = n_train + alpha * len(A)
    pop_pick = {h: (cnt_pick[h] + alpha) / den for h in A}
    pop_ban = {h: (cnt_ban[h] + alpha) / den for h in A}
    squeeze = {h: pop_pick[h] / (1.0 - min(pop_ban[h], .95) + 1e-6) for h in A}
    # partner conditional probability: P(h is a later team pick | a already picked)
    partner = defaultdict(float)
    for (a, b), n in pair_after.items():
        partner[(a, b)] = (n + 0.5) / (cnt_pick[a] + 0.5 * len(A))
    # repeat proxy: among picks of hero h in train, share whose (player_hash,hero) appeared before.
    # player_hash unavailable per-decision -> hero-level repeat propensity only (weak proxy).
    return dict(n_train=n_train, pop_pick=pop_pick, pop_ban=pop_ban, squeeze=squeeze,
                partner=partner, pair_team=pair_team, cnt_pick=cnt_pick, cnt_ban=cnt_ban,
                repeat={h: 0.0 for h in A})


# --------------------------------------------------------------------------- #
# Feature matrix
# --------------------------------------------------------------------------- #
FEATURES = ["pop_pick", "pop_ban", "squeeze", "prior_pick", "prior_ban", "prior_win",
            "role_fit", "role_fit_alt", "n_missing", "partner_tr", "partner_kpl",
            "counter_off", "counter_91", "counter_kpl", "counter_total",
            "n_legal", "our_picks", "opp_picks", "our_bans", "opp_bans", "repeat",
            "is_pick", "go_norm", "is_blue", "is_first_round"]


def build_matrix(games, allh, trstats, ext, roles, use_external=True, phases=None, keep_keys=None):
    """Return X (n_rows, n_features), y, groups (game index), meta list.
    One row per (decision, legal candidate). y=1 for the actual next hero.
    keep_keys: optional set of game_key to restrict the rows (used for test split)."""
    defmap, altmap, _ = roles
    A = set(allh)
    Xs, ys, gs, meta = [], [], [], []
    for gi, g in enumerate(games):
        if keep_keys is not None and g["game_key"] not in keep_keys:
            continue
        acts = g["actions"]
        for ai, a in enumerate(acts):
            go = a["global_order"]
            if phases and PHASES[go] not in phases:
                continue
            actor = a["team"]; kind = a["kind"]; target = a["hero_id"]
            prefix = acts[:ai]
            used = {x["hero_id"] for x in prefix}
            legal = [h for h in allh if h not in used]
            team_picks = [x["hero_id"] for x in prefix if x["team"] == actor and x["kind"] == "pick"]
            opp_picks = [x["hero_id"] for x in prefix if x["team"] != actor and x["kind"] == "pick"]
            team_bans = [x["hero_id"] for x in prefix if x["team"] == actor and x["kind"] == "ban"]
            opp_bans = [x["hero_id"] for x in prefix if x["team"] != actor and x["kind"] == "ban"]
            if kind == "pick":
                have = {defmap.get(h) for h in team_picks}
                have_alt = set()
                for h in team_picks:
                    have_alt |= altmap.get(h, set())
                missing = set(ROLES) - have
                missing_alt = set(ROLES) - have_alt
            else:
                missing = missing_alt = set()
            # opponent counters aggregated per candidate
            feat_cache = {}
            for h in legal:
                pop = trstats["pop_pick"][h]; pb = trstats["pop_ban"][h]
                sq = trstats["squeeze"][h]
                rp = ext["prior_pick"].get(h, np.nan) if use_external else np.nan
                rb = ext["prior_ban"].get(h, np.nan) if use_external else np.nan
                rw = ext["prior_win"].get(h, np.nan) if use_external else np.nan
                rf = 1.0 if (missing and defmap.get(h) in missing) else 0.0
                rfa = 1.0 if (missing_alt and (altmap.get(h, set()) & missing_alt)) else 0.0
                ptr = sum(trstats["partner"].get((p, h), 0.0) for p in team_picks) / max(len(team_picks), 1)
                pkpl = sum(ext["kpl_partner"].get((p, h), 0.0) for p in team_picks) / max(len(team_picks), 1)
                pkpl = math.log1p(pkpl) / 6.0
                c_off = sum(1.0 for x in opp_picks if (h, x) in ext["official"]) / max(len(opp_picks), 1)
                c91 = sum(ext["c91"].get((h, x), 0.0) for x in opp_picks) / max(len(opp_picks), 1)
                ckpl = sum(max(ext["kpl_counter"].get((h, x), 0.0), 0.0) for x in opp_picks) / max(len(opp_picks), 1)
                row = [pop, pb, sq,
                       rp if np.isfinite(rp) else 0.0, rb if np.isfinite(rb) else 0.0,
                       rw if np.isfinite(rw) else 0.0,
                       rf, rfa, len(missing) / 5.0, ptr, pkpl,
                       c_off, min(c91, 1.0), ckpl, c_off + min(c91, 1.0) + ckpl,
                       len(legal) / 133.0, len(team_picks) / 5.0, len(opp_picks) / 5.0,
                       len(team_bans) / 5.0, len(opp_bans) / 5.0, trstats["repeat"][h],
                       1.0 if kind == "pick" else 0.0, go / 19.0,
                       1.0 if actor == "blue" else 0.0, 1.0 if go < 12 else 0.0]
                Xs.append(row); ys.append(1 if h == target else 0); gs.append(gi)
                meta.append((g["game_key"], go, kind, actor, h))
    X = np.asarray(Xs, dtype=np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, np.asarray(ys, dtype=np.int8), np.asarray(gs), meta


# --------------------------------------------------------------------------- #
# Baseline ranking + metrics
# --------------------------------------------------------------------------- #
def pop_rank(games, targets, pop, key="go"):
    """Rank by a hero->score dict; return list of ranked hero arrays per decision."""
    out = []
    for g in targets:
        for a in g["actions"]:
            pass
    return out


def decision_keys(meta):
    """Contiguous decision ids: (game_key, global_order) per row."""
    return [(m[0], m[1]) for m in meta]


def evaluate_rankings(ranklists, targets, by_step=True):
    """ranklists: list of np arrays (ranked legal heroes); targets: list of (game_key, go, kind, actor, target)."""
    assert len(ranklists) == len(targets)
    c1 = c3 = n = 0; rr = 0.0; ndcg = 0.0
    byk = defaultdict(lambda: [0, 0, 0, 0.0])
    bykind = defaultdict(lambda: [0, 0, 0])
    per = []
    for ranked, (gk, go, kind, actor, tgt) in zip(ranklists, targets):
        pos = np.where(ranked == tgt)[0]
        r = int(pos[0]) + 1 if len(pos) else len(ranked) + 1
        c1 += r <= 1; c3 += r <= 3; n += 1
        rr += 1.0 / r
        ndcg += 1.0 / math.log2(r + 1) if r <= 10 else 0.0
        byk[go][0] += r <= 1; byk[go][1] += r <= 3; byk[go][2] += 1; byk[go][3] += r
        bykind[kind][0] += r <= 1; bykind[kind][1] += r <= 3; bykind[kind][2] += 1
        per.append((gk, int(r <= 1), int(r <= 3), r))
    return dict(top1=c1 / n, top3=c3 / n, mrr=rr / n, ndcg10=ndcg / n, n=n,
                by_step={str(k): dict(top1=round(v[0] / v[2], 4), top3=round(v[1] / v[2], 4),
                                      mrr=round(v[3] / v[2], 4), n=v[2]) for k, v in sorted(byk.items())},
                by_kind={k: dict(top1=round(v[0] / v[2], 4), top3=round(v[1] / v[2], 4), n=v[2])
                         for k, v in sorted(bykind.items())},
                per=per)


def baseline_ranklists(games, keyset, score, kinds=("pick",)):
    ranklists, targets = [], []
    for g in games:
        if g["game_key"] not in keyset:
            continue
        acts = g["actions"]
        for ai, a in enumerate(acts):
            if a["kind"] not in kinds:
                continue
            used = {x["hero_id"] for x in acts[:ai]}
            legal = np.array([h for h in score if h not in used], dtype=np.int64)
            s = np.array([score[h] for h in legal], dtype=np.float64)
            order = np.lexsort((legal, -s))
            ranklists.append(legal[order])
            targets.append((g["game_key"], a["global_order"], a["kind"], a["team"], a["hero_id"]))
    return ranklists, targets


def paired_bootstrap(per_a, per_b, nboot=2000, seed=7):
    """paired bootstrap over games of metric difference. per_* = list of (game, top1, top3, rank)."""
    ga = {}
    for (gk, a1, a3, ar), (_, b1, b3, br) in zip(per_a, per_b):
        ga.setdefault(gk, []).append((a1 - b1, a3 - b3))
    keys = list(ga); arr = np.array([np.mean(ga[k], axis=0) for k in keys])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(nboot, len(arr)))
    diffs = arr[idx].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5], axis=0)
    pt = arr.mean(axis=0)
    return dict(point=[float(pt[0]), float(pt[1])], ci_top1=[float(lo[0]), float(hi[0])],
                ci_top3=[float(lo[1]), float(hi[1])], n_games=len(arr))


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
    assert os.path.getsize(path) > 0
