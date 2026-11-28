# -*- coding: utf-8 -*-
"""D14 feature builder for KPL coach behavior cloning.

RULES
-----
* All *statistical* features (popularity, pairs, combos, trends) are derived from
  the split's TRAIN games only. Test games are never read for feature mining.
* dapan_prior is a 2026-11-05 snapshot (AFTER the KPL 7-10月 test window). Its
  columns are therefore flagged as LEAK-SENSITIVE and isolated in their own
  feature group so they can be ablated.
* Hero KB attributes (difficulty / abilities / lane / counters / partner) are
  static pre-recorded knowledge, not game outcomes -> no outcome leakage.
* D11 visibility convention: at my i-th pick, my earlier picks + ALL opponent
  picks + ALL bans are visible. Kept as primary for comparability.
  An optional strict snake-order visibility mode is provided as a sensitivity
  diagnostic (it removes information D11 gave the model for free).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from collections import defaultdict

BASE = 'D:/Projects/KPLBPagentRL/dapan_bp/data/processed/'
KB = 'D:/Projects/KPLBPagentRL/dapan_bp/data/kb/'

# --------------------------------------------------------------------------- #
# Global static assets
# --------------------------------------------------------------------------- #
_G = pd.read_parquet(BASE + 'games.parquet')
G26 = _G[_G.year == 2026].copy().sort_values('date').reset_index(drop=True)

HEROES = sorted({int(x) for _, r in G26.iterrows()
                 for x in list(r.picks_blue) + list(r.picks_red)
                 + list(r.bans_blue) + list(r.bans_red)})
H2I = {h: i for i, h in enumerate(HEROES)}
NH = len(HEROES)

# ---- hero knowledge base ---------------------------------------------------- #
_ab = pd.read_csv(KB + 'hero_abilities_official.csv')
_ab.columns = [c.strip() for c in _ab.columns]
ABIL_COLS = [c for c in ['生存能力', '攻击伤害', '技能效果', '上手难度'] if c in _ab.columns]
ABIL = {int(r.hero_id): np.array([pd.to_numeric(r[c], errors='coerce') for c in ABIL_COLS],
                                 dtype=float) for _, r in _ab.iterrows()}
for v in ABIL.values():
    v[~np.isfinite(v)] = np.nan

_ro = pd.read_csv(KB + 'hero_roles_133.csv')
LANE_RAW = {int(r.hero_id): str(r.kpl_role) for _, r in _ro.iterrows() if pd.notna(r.hero_id)}
_ln = pd.read_csv(KB + 'hero_lanes_143.csv')
MAP_L = {'T': '对抗路', 'J': '打野', 'M': '中路', 'S': '发育路', 'A': '游走'}
for _, r in _ln.iterrows():
    if pd.notna(r.hero_id) and r.lanes in MAP_L:
        LANE_RAW[int(r.hero_id)] = MAP_L[r.lanes]

_rel = pd.read_csv(KB + 'hero_relations_official.csv')
COUNTER_PAIRS = set()
PARTNER_PAIRS = set()
for _, r in _rel.iterrows():
    if pd.isna(r.hero_id) or pd.isna(r.other_id):
        continue
    a, b = int(r.hero_id), int(r.other_id)
    if a not in H2I or b not in H2I:
        continue
    if r.relation == 'partner':
        PARTNER_PAIRS.add((min(a, b), max(a, b)))
    elif r.relation == 'counters':
        COUNTER_PAIRS.add((a, b))
    elif r.relation == 'countered_by':
        COUNTER_PAIRS.add((b, a))

# counters matrix C[i,j] = 1 iff hero i counters hero j
C = np.zeros((NH, NH), dtype=np.float32)
for a, b in COUNTER_PAIRS:
    C[H2I[a], H2I[b]] = 1.0

# ---- dapan_prior (LEAK-SENSITIVE: 11-05 snapshot) -------------------------- #
_pr = pd.read_parquet(BASE + 'dapan_prior.parquet')
TIER_MAP = {'T0': 4, 'T1': 3, 'T2': 2, 'T3': 1}
TIER = np.full(NH, 1.0, dtype=np.float32)
DP_PEAK_BAN = np.full(NH, np.nan, dtype=np.float32)
DP_ALL_BAN = np.full(NH, np.nan, dtype=np.float32)
DP_PEAK_PICK = np.full(NH, np.nan, dtype=np.float32)
DP_COVER = np.zeros(NH, dtype=np.float32)
for _, r in _pr.iterrows():
    h = int(r.hero_id)
    if h not in H2I:
        continue
    i = H2I[h]
    DP_COVER[i] = 1.0
    TIER[i] = TIER_MAP.get(str(r.peak_t_rank)[:2], 1)
    for arr, col in ((DP_PEAK_BAN, 'peak_ban_rate'), (DP_ALL_BAN, 'all_ban_rate'),
                     (DP_PEAK_PICK, 'peak_pick_rate')):
        v = pd.to_numeric(r[col], errors='coerce')
        if np.isfinite(v):
            arr[i] = float(v)
for arr in (DP_PEAK_BAN, DP_ALL_BAN, DP_PEAK_PICK):
    med = float(np.nanmedian(arr))
    arr[np.isnan(arr)] = med

# ---- static hero arrays ----------------------------------------------------- #
DIFF = np.full(NH, np.nan, dtype=np.float32)
ABMAT = np.full((NH, len(ABIL_COLS)), np.nan, dtype=np.float32)
LANE = np.full(NH, -1, dtype=np.int16)
LANE_NAMES = ['对抗路', '打野', '中路', '发育路', '游走']
for h, i in H2I.items():
    if h in ABIL:
        ABMAT[i] = ABIL[h]
        DIFF[i] = ABIL[h][-1] if len(ABIL_COLS) else np.nan
    ln = LANE_RAW.get(h)
    if ln in LANE_NAMES:
        LANE[i] = LANE_NAMES.index(ln)
for j in range(ABMAT.shape[1]):
    col = ABMAT[:, j]
    med = float(np.nanmedian(col))
    col[np.isnan(col)] = med
DIFF[np.isnan(DIFF)] = float(np.nanmedian(DIFF))
DIFF_N = (DIFF - DIFF.mean()) / (DIFF.std() + 1e-9)
ABN = (ABMAT - ABMAT.mean(0)) / (ABMAT.std(0) + 1e-9)

# partner binary matrix (static KB, train counts added separately)
PARTNER_K = np.zeros((NH, NH), dtype=np.float32)
for a, b in PARTNER_PAIRS:
    PARTNER_K[H2I[a], H2I[b]] = 1.0
    PARTNER_K[H2I[b], H2I[a]] = 1.0

STAGES_REG = {'cgs1', 'cgs2', 'cgs3'}

# strict snake-order visibility: number of opponent picks visible at my i-th pick
SNAKE = [('B', 0), ('R', 0), ('R', 1), ('B', 1), ('B', 2),
         ('R', 2), ('R', 3), ('B', 3), ('B', 4), ('R', 4)]
def strict_opp_visible(side: str, i: int) -> int:
    tag = 'B' if side == 'blue' else 'R'
    pos = [k for k, (s, _) in enumerate(SNAKE) if s == tag][i]
    return sum(1 for s, _ in SNAKE[:pos] if s != tag)


# --------------------------------------------------------------------------- #
# Train-only statistics
# --------------------------------------------------------------------------- #
class TrainStats:
    def __init__(self, train_games: pd.DataFrame, min_combo_n: int = 30,
                 combo_lift: float = 0.1):
        self.train = train_games
        ng = len(train_games)
        self.ng = ng
        pick_cnt = np.zeros(NH, dtype=np.float64)
        ban_cnt = np.zeros(NH, dtype=np.float64)
        pair_cnt = np.zeros((NH, NH), dtype=np.float64)
        combo_n = np.zeros((NH, NH), dtype=np.float64)
        combo_w = np.zeros((NH, NH), dtype=np.float64)
        hero_win_n = np.zeros(NH, dtype=np.float64)
        hero_win_w = np.zeros(NH, dtype=np.float64)
        for _, r in train_games.iterrows():
            for side in ('blue', 'red'):
                ps = [int(x) for x in r[f'picks_{side}']]
                bs = [int(x) for x in r[f'bans_{side}']]
                win = int(r.blue_win) if side == 'blue' else 1 - int(r.blue_win)
                for p in ps:
                    if p in H2I:
                        pick_cnt[H2I[p]] += 1
                        hero_win_n[H2I[p]] += 1
                        hero_win_w[H2I[p]] += win
                for b in bs:
                    if b in H2I:
                        ban_cnt[H2I[b]] += 1
                ids = [H2I[p] for p in ps if p in H2I]
                for a in range(len(ids)):
                    for b in range(a + 1, len(ids)):
                        x, y = ids[a], ids[b]
                        pair_cnt[x, y] += 1
                        pair_cnt[y, x] += 1
                        combo_n[x, y] += 1; combo_w[x, y] += win
                        combo_n[y, x] += 1; combo_w[y, x] += win
        self.pop_pick = (pick_cnt + 0.5) / (ng * 10 + 0.5 * NH)
        self.pop_ban = (ban_cnt + 0.5) / (ng * 10 + 0.5 * NH)
        self.pair = pair_cnt.astype(np.float32)
        self.pair_n = pair_cnt.copy()
        self.pmax = pair_cnt.max() if ng else 0.0
        # train-only high-win combos (lift_member = wr - mean(member marginal win))
        marg = np.full(NH, 0.5, dtype=np.float64)
        ok = hero_win_n >= 10
        marg[ok] = hero_win_w[ok] / hero_win_n[ok]
        wr = np.full((NH, NH), np.nan, dtype=np.float64)
        has = combo_n >= min_combo_n
        wr[has] = combo_w[has] / combo_n[has]
        lift = wr - (marg[:, None] + marg[None, :]) / 2.0
        self.combo_lift = np.zeros((NH, NH), dtype=np.float32)
        strong = has & (lift >= combo_lift)
        self.combo_lift[strong] = np.nan_to_num(lift[strong], nan=0.0)
        self.n_strong_pairs = int(np.sum(np.triu(strong.astype(int), 1)))
        self.min_combo_n = min_combo_n
        self.combo_lift_thr = combo_lift
        # train-window version trend: last 30d vs preceding 30d (TRAIN ONLY)
        tmax = train_games.date.max()
        recent_lo, prev_lo = tmax - pd.Timedelta(days=29), tmax - pd.Timedelta(days=59)
        rec = train_games[train_games.date >= recent_lo]
        prv = train_games[(train_games.date >= prev_lo) & (train_games.date < recent_lo)]
        self.trend_meta = dict(tmax=str(tmax.date()), recent_lo=str(recent_lo.date()),
                               n_recent=len(rec), n_prev=len(prv),
                               prev_lo=str(prev_lo.date()))
        def rate_arr(fr, kind):
            out = np.zeros(NH, dtype=np.float64)
            key = 'picks' if kind == 'pick' else 'bans'
            for _, rr in fr.iterrows():
                for side in ('blue', 'red'):
                    for h in rr[f'{key}_{side}']:
                        if int(h) in H2I:
                            out[H2I[int(h)]] += 1
            return out / max(len(fr), 1)
        rp, pp = rate_arr(rec, 'pick'), rate_arr(prv, 'pick')
        rb, pb = rate_arr(rec, 'ban'), rate_arr(prv, 'ban')
        self.trend_pick = (rp - pp).astype(np.float32)
        self.trend_ban = (rb - pb).astype(np.float32)


# --------------------------------------------------------------------------- #
# Decision builder
# --------------------------------------------------------------------------- #
BASE_FEATS = ['pick_idx', 'pop_pick', 'pop_ban', 'tier',
              'n_counter', 'n_countered', 'partner_max', 'partner_mean', 'lane_open']
GROUPS = {
    'base': BASE_FEATS,
    'combo': ['combo_strong_cnt', 'combo_max_lift', 'combo_partner_k'],
    'dapan': ['dp_peak_ban', 'dp_all_ban', 'dp_peak_pick', 'dp_cover'],
    'stage': ['pick_stage', 'stage_playoff', 'game_no', 'bo', 'blue_first', 'ban_count'],
    'ability': ['diff', 'abil_surv', 'abil_atk', 'abil_skill', 'diff_gap_opp'],
    'trend': ['trend_pick', 'trend_ban'],
}
ALL_FEATS = [f for g in GROUPS.values() for f in g]


def build_decisions(frame: pd.DataFrame, ts: TrainStats, strict: bool = False,
                    groups: set | None = None) -> tuple[pd.DataFrame, dict]:
    """Build candidate-level decision rows. Returns (df, meta)."""
    want = set(ALL_FEATS) if groups is None else set(groups)
    cols = {f: [] for f in ALL_FEATS}
    truths, gids, hero_ids, ginfo = [], [], [], []
    gid = 0
    n_real = 0
    for _, r in frame.iterrows():
        stage = str(r.stage)
        playoff = 0.0 if stage in STAGES_REG else 1.0
        for side in ('blue', 'red'):
            opp = 'red' if side == 'blue' else 'blue'
            mypicks = [int(x) for x in r[f'picks_{side}']]
            oppicks = [int(x) for x in r[f'picks_{opp}']]
            bans = [int(x) for x in list(r.bans_blue) + list(r.bans_red)]
            for i in range(5):
                k = strict_opp_visible(side, i) if strict else 5
                vis_opp = oppicks[:k]
                seen = set(bans) | set(vis_opp) | set(mypicks[:i])
                cand = [h for h in HEROES if h not in seen]
                ci = np.array([H2I[h] for h in cand], dtype=int)
                opp_idx = np.array([H2I[o] for o in vis_opp], dtype=int)
                plist = np.array([H2I[p] for p in mypicks[:i]], dtype=int)
                nc = C[np.ix_(ci, opp_idx)].sum(1) if len(opp_idx) else np.zeros(len(ci), np.float32)
                nce = C[np.ix_(opp_idx, ci)].sum(0) if len(opp_idx) else np.zeros(len(ci), np.float32)
                if len(plist):
                    pw = ts.pair[np.ix_(ci, plist)]
                    pmax, pmean = pw.max(1), pw.mean(1)
                    cm = ts.combo_lift[np.ix_(ci, plist)]
                    csc = (cm > 0).sum(1).astype(np.float32)
                    cml = cm.max(1)
                    pk = PARTNER_K[np.ix_(ci, plist)].max(1)
                else:
                    z = np.zeros(len(ci), np.float32)
                    pmax = pmean = csc = cml = pk = z
                opp_diff = float(np.mean(DIFF_N[opp_idx])) if len(opp_idx) else 0.0
                my_lanes = {int(LANE[p]) for p in plist if LANE[p] >= 0}
                hl = LANE[ci]
                lopen = ((hl >= 0) & (~np.isin(hl, list(my_lanes)))).astype(np.float32)
                vals = dict(
                    pick_idx=np.full(len(ci), i, np.float32),
                    pop_pick=ts.pop_pick[ci], pop_ban=ts.pop_ban[ci], tier=TIER[ci],
                    n_counter=nc, n_countered=nce,
                    partner_max=pmax, partner_mean=pmean, lane_open=lopen,
                    combo_strong_cnt=csc, combo_max_lift=cml, combo_partner_k=pk,
                    dp_peak_ban=DP_PEAK_BAN[ci], dp_all_ban=DP_ALL_BAN[ci],
                    dp_peak_pick=DP_PEAK_PICK[ci], dp_cover=DP_COVER[ci],
                    pick_stage=np.full(len(ci), 0.0 if i < 2 else 1.0, np.float32),
                    stage_playoff=np.full(len(ci), playoff, np.float32),
                    game_no=np.full(len(ci), float(r.game_no), np.float32),
                    bo=np.full(len(ci), float(r.bo), np.float32),
                    blue_first=np.full(len(ci), float(r.blue_has_first_pick), np.float32),
                    ban_count=np.full(len(ci), float(r.ban_count), np.float32),
                    diff=DIFF_N[ci], abil_surv=ABN[ci, 0], abil_atk=ABN[ci, 1],
                    abil_skill=ABN[ci, 2],
                    diff_gap_opp=np.full(len(ci), DIFF_N[ci].mean() - opp_diff, np.float32),
                    trend_pick=ts.trend_pick[ci], trend_ban=ts.trend_ban[ci],
                )
                for f, v in vals.items():
                    if f in want:
                        cols[f].append(np.asarray(v, dtype=np.float32))
                true_i = H2I.get(int(mypicks[i]), -1)
                truths.append((ci == true_i).astype(np.int8))
                gids.append(np.full(len(ci), gid, dtype=np.int32))
                hero_ids.append(ci.astype(np.int16))
                ginfo.append((gid, str(r.date.date()), stage, side, i, int(mypicks[i]),
                              strict_opp_visible(side, i)))
                gid += 1
                n_real += 1
    out = {}
    for f in want:
        out[f] = np.concatenate(cols[f])
    out['truth'] = np.concatenate(truths)
    out['gid'] = np.concatenate(gids)
    out['hero_idx'] = np.concatenate(hero_ids)
    df = pd.DataFrame(out)
    return df, dict(n_decisions=n_real, n_rows=len(df), n_games=frame.shape[0],
                    strict=strict, ginfo=ginfo)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def topk(df: pd.DataFrame, score: np.ndarray, k: int = 3) -> dict:
    order = np.lexsort((-score, df.gid.to_numpy()))
    g = df.gid.to_numpy()[order]
    t = df.truth.to_numpy()[order]
    rk = np.concatenate([np.arange(np.sum(g == x)) for x in np.unique(g)]) if False else None
    # rank within gid via cumcount
    s = pd.DataFrame(dict(g=g, t=t))
    s['rk'] = s.groupby('g', sort=False).cumcount() + 1
    w = s[s.t == 1]
    return dict(top1=round(float((w.rk == 1).mean()), 4),
                top3=round(float((w.rk <= 3).mean()), 4),
                n_decisions=int(s.g.nunique()))


def hit_arrays(df: pd.DataFrame, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-decision boolean arrays (hit1, hit3) aligned to sorted unique gids."""
    order = np.lexsort((-score, df.gid.to_numpy()))
    g = df.gid.to_numpy()[order]
    t = df.truth.to_numpy()[order]
    s = pd.DataFrame(dict(g=g, t=t))
    s['rk'] = s.groupby('g', sort=False).cumcount() + 1
    w = s[s.t == 1].sort_values('g')
    return (w.rk.to_numpy() == 1).astype(np.int8), (w.rk.to_numpy() <= 3).astype(np.int8), w.g.to_numpy()


def paired_boot(hit_a: np.ndarray, hit_b: np.ndarray, B: int = 1000,
                seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    n = len(hit_a)
    idx = rng.integers(0, n, size=(B, n))
    d = hit_b[idx].mean(1) - hit_a[idx].mean(1)
    return dict(mean=round(float((hit_b - hit_a).mean()), 5),
                lo=round(float(np.percentile(d, 2.5)), 5),
                hi=round(float(np.percentile(d, 97.5)), 5))
