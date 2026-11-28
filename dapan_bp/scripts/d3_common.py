# -*- coding: utf-8 -*-
"""D3 common helpers: data loading, hero KB, combo mining, statistics.

Read-only on all source data (KPL side only read). All outputs go to dapan_bp.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = os.path.join(ROOT, "dapan_bp", "data", "processed")
KB = os.path.join(ROOT, "dapan_bp", "data", "kb")
OUT = os.path.join(ROOT, "dapan_bp")
LANES = ["对抗路", "打野", "中路", "发育路", "游走"]


# --------------------------------------------------------------------------- #
# Hero knowledge base
# --------------------------------------------------------------------------- #
def _norm_name(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.strip().replace(" ", "")
    # 91m table uses 元流之子_射手 ; KB uses 元流之子(射手)
    if s.startswith("元流之子_"):
        s = "元流之子(" + s.split("_", 1)[1] + ")"
    return s


def load_hero_kb() -> dict:
    roles = pd.read_csv(os.path.join(KB, "hero_roles_133.csv"))
    abil = pd.read_csv(os.path.join(KB, "hero_abilities_official.csv"))
    rel = pd.read_csv(os.path.join(KB, "hero_relations_official.csv"))
    lanes = pd.read_csv(os.path.join(KB, "hero_lanes_143.csv"))

    abil.columns = [c.strip() for c in abil.columns]
    diff_col = [c for c in abil.columns if "难度" in c][0]
    diff = dict(zip(abil.hero_id, pd.to_numeric(abil[diff_col], errors="coerce")))
    name_by_id: dict[int, str] = {}
    id_by_name: dict[str, int] = {}
    for df, ncols in [(roles, ["hero_name"]), (abil, ["hero_name"]),
                      (rel, ["hero_name", "other_name"]), (lanes, ["name"])]:
        for _, r in df.iterrows():
            hid = r.get("hero_id")
            if pd.isna(hid):
                continue
            hid = int(hid)
            for c in ncols:
                nm = _norm_name(r.get(c))
                if nm:
                    name_by_id.setdefault(hid, nm)
                    id_by_name.setdefault(nm, hid)
    lane_by_id = {}
    for _, r in roles.iterrows():
        if pd.notna(r.hero_id):
            lane_by_id[int(r.hero_id)] = _norm_name(r.kpl_role)
    lane_by_id.update({int(r.hero_id): {"T": "对抗路", "J": "打野", "M": "中路",
                                        "S": "发育路", "A": "游走"}.get(r.lanes, None)
                       for _, r in lanes.iterrows() if pd.notna(r.hero_id) and r.lanes in
                       {"T", "J", "M", "S", "A"}})
    # official relations: partner / counters / countered_by
    partner = set()
    counters = set()   # (a,b): a counters b
    for _, r in rel.iterrows():
        if pd.isna(r.hero_id) or pd.isna(r.other_id):
            continue
        a, b = int(r.hero_id), int(r.other_id)
        if r.relation == "partner":
            partner.add(frozenset((a, b)))
        elif r.relation == "counters":
            counters.add((a, b))
        elif r.relation == "countered_by":
            counters.add((b, a))
    return dict(name_by_id=name_by_id, id_by_name=id_by_name, lane_by_id=lane_by_id,
                difficulty=diff, partner=partner, counters=counters,
                roles=roles, abilities=abil, relations=rel)


def nm(hero_id, kb) -> str:
    return kb["name_by_id"].get(int(hero_id), str(hero_id))


def combo_label(ids, kb, sep="+"):
    return sep.join(nm(i, kb) for i in sorted(ids))


# --------------------------------------------------------------------------- #
# Team-game loaders: one row per team per game
# --------------------------------------------------------------------------- #
def load_kpl_teams() -> pd.DataFrame:
    g = pd.read_parquet(os.path.join(BASE, "games.parquet"))
    rows = []
    for _, r in g.iterrows():
        for side in ("blue", "red"):
            picks = tuple(int(x) for x in r[f"picks_{side}"])
            win = int(r.blue_win) if side == "blue" else 1 - int(r.blue_win)
            rows.append(dict(game_id=r.battle_id + "_" + side, year=int(r.year),
                             date=r.date, side=side, picks=picks, win=win,
                             elo_diff=float(r.elo_diff_blue) * (1 if side == "blue" else -1),
                             source="KPL"))
    return pd.DataFrame(rows)


def load_fresh_teams() -> pd.DataFrame:
    p = pd.read_parquet(os.path.join(BASE, "peak_bp_fresh.parquet"))
    picks = p[p.kind == "pick"]
    rows = []
    for (gk, team), sub in picks.groupby(["game_key", "team"]):
        ps = tuple(int(x) for x in sub.hero_id.tolist())
        if len(ps) != 5:
            continue
        rows.append(dict(game_id=gk + "_" + team, date=sub.date.iloc[0], side=team,
                         picks=ps, win=int(sub.target_won.iloc[0]),
                         master_score=float(sub.master_score.iloc[0]), source="fresh"))
    return pd.DataFrame(rows)


def load_fresh_labeled() -> pd.DataFrame:
    """peak_bp_fresh with TRUE team win labels recovered from player_bp_peak.

    IMPORTANT: peak_bp_fresh.target_won is GAME-level (source player's win), identical
    on both blue and red rows -> it is NOT a team-win label. We join on
    (gameSeq, gameSvr, relaySvr) to player_bp_peak and use winCamp (1=blue) for team win.
    Only overlapping games are usable; non-overlapping games have no team-win label.
    """
    p = pd.read_parquet(os.path.join(BASE, "peak_bp_fresh.parquet"))
    parts = p.game_key.str.split("-", n=2, expand=True)
    p["gameSeq"] = parts[0]
    p["gameSvr"] = parts[1].astype(float).astype("int64")
    p["relaySvr"] = pd.to_numeric(parts[2], errors="coerce")
    picks = p[p.kind == "pick"]
    rows = []
    for (gk, team), sub in picks.groupby(["game_key", "team"]):
        ps = tuple(int(x) for x in sub.hero_id.tolist())
        if len(ps) != 5:
            continue
        rows.append(dict(game_id=gk + "_" + team, gameSeq=sub.gameSeq.iloc[0],
                         gameSvr=sub.gameSvr.iloc[0], relaySvr=sub.relaySvr.iloc[0],
                         date=sub.date.iloc[0], side=team, picks=ps,
                         source_won=int(sub.target_won.iloc[0]),
                         master_score=float(sub.master_score.iloc[0]), source="fresh"))
    ft = pd.DataFrame(rows)
    q = pd.read_parquet(os.path.join(BASE, "player_bp_peak.parquet"))
    q = q[q.kind == "pick"].copy()
    q["gameSeq"] = q.gameSeq.astype(str)
    q["gameSvr"] = pd.to_numeric(q.gameSvr, errors="coerce")
    q["relaySvr"] = pd.to_numeric(q.relaySvr, errors="coerce")
    q["winCamp"] = pd.to_numeric(q.winCamp, errors="coerce")
    labs = (q.dropna(subset=["winCamp", "gameSvr", "relaySvr"])
             .groupby(["gameSeq", "gameSvr", "relaySvr"])
             .agg(winCamp=("winCamp", "first"), acntCamp=("acntCamp", "first"))
             .reset_index())
    labs["blue_win"] = (labs.winCamp == 1).astype(int)
    m = ft.merge(labs, on=["gameSeq", "gameSvr", "relaySvr"], how="inner")
    m["win"] = np.where(m.side == "blue", m.blue_win, 1 - m.blue_win)
    # cross-check source_won against peak target_won relation
    m["expected_source_won"] = np.where(m.acntCamp == 1, m.blue_win, 1 - m.blue_win)
    return m.reset_index(drop=True)


def load_peak_teams() -> pd.DataFrame:
    """player_bp_peak: game key (battle_index, gameSeq); target_won is source-account win,
    winCamp 1=blue, 2=red (standard camp encoding)."""
    q = pd.read_parquet(os.path.join(BASE, "player_bp_peak.parquet"))
    q = q[q.kind == "pick"].copy()
    q["game_key"] = q.battle_index.astype(str) + "_" + q.gameSeq.astype(str)
    rows = []
    for (gk, team), sub in q.groupby(["game_key", "team"]):
        ps = tuple(int(x) for x in sub.hero_id.tolist() if pd.notna(x))
        if len(ps) != 5:
            continue
        wc = pd.to_numeric(sub.winCamp.iloc[0], errors="coerce")
        if pd.isna(wc):
            continue
        blue_win = 1 if int(wc) == 1 else 0
        win = blue_win if team == "blue" else 1 - blue_win
        rows.append(dict(game_id=gk + "_" + team, date=sub.battle_time.iloc[0], side=team,
                         picks=ps, win=win, master_score=float(sub.masterScore.iloc[0]),
                         source="peak"))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Combo mining
# --------------------------------------------------------------------------- #
def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def beta_shrink(k: int, n: int, prior: float = 0.5, k0: float = 30.0):
    return (k + prior * k0) / (n + k0)


def mine_combos(teams: pd.DataFrame, sizes=(2, 3), min_n: int = 20,
                marginal: dict | None = None) -> dict:
    """Aggregate all same-team combos. Returns dict key=(size, tuple(ids))."""
    if marginal is None:
        marginal = hero_marginals(teams)
    agg: dict[tuple, list] = defaultdict(lambda: [0, 0])
    for r in teams.itertuples(index=False):
        picks = list(r.picks)
        for sz in sizes:
            for c in itertools.combinations(sorted(picks), sz):
                key = (sz, tuple(c))
                agg[key][0] += 1
                agg[key][1] += int(r.win)
    out = {}
    base = float(teams.win.mean())
    for (sz, ids), (n, w) in agg.items():
        if n < min_n:
            continue
        wr = w / n
        mm = np.mean([marginal.get(i, base) for i in ids])
        lo, hi = wilson(w, n)
        out[(sz, ids)] = dict(size=sz, ids=list(ids), n=n, wins=w, wr=wr,
                              wr_shrink=beta_shrink(w, n), ci_lo=lo, ci_hi=hi,
                              support=n / len(teams), lift_base=wr / base if base else np.nan,
                              lift_member=wr - mm, member_mean=mm)
    return out


def hero_marginals(teams: pd.DataFrame) -> dict:
    agg: dict[int, list] = defaultdict(lambda: [0, 0])
    for r in teams.itertuples(index=False):
        for h in set(r.picks):
            agg[h][0] += 1
            agg[h][1] += int(r.win)
    return {h: w / n for h, (n, w) in agg.items() if n >= 10}


def bh_fdr(pvals: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    p = np.asarray(pvals)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank, idx in enumerate(reversed(order), start=1):
        i = n - rank
        val = p[idx] * n / (rank)
        prev = min(prev, val)
        q[idx] = prev
    return q <= alpha


def binom_test_two_sided(k: int, n: int, p: float = 0.5) -> float:
    return float(stats.binomtest(k, n, p).pvalue)


def json_dump(obj, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def save_csv(df: pd.DataFrame, path: str):
    df.to_csv(path, index=False, encoding="utf-8-sig")
