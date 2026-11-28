"""LOTO: leave-one-tournament-out evaluation of the selector configurations.

Why this experiment
-------------------
v40 showed that growing the training window 11x made every configuration worse and
collapsed all of them into the same 49.3-50.4pp band (n=1650, SE ~1.2pp).  The
honest reading is that our single-window (October) model selection has been
dominated by variance, and the "feature advantages" picked over the last two days
(capabilities, team style, own-opp interactions) are unconfirmed.

This script is the pre-registered way to settle it:

* 8 folds over the 8 five-ban tournaments in 2025+2026 (165-570 games each).
* Each fold trains on 6 tournaments, validates (early stopping) on 1 held-out
  tournament, and tests on the remaining 1.  No month is split across sides.
* Every configuration is retrained inside every fold, so each fold is a paired
  comparison on exactly the same decisions.
* The headline statistic is the paired Top-3 delta v31raw - v29np (capability
  features ON vs OFF), aggregated with a **tournament-cluster bootstrap**: we
  resample the 8 tournament-level deltas, not the individual decisions, so the CI
  is not narrowed by within-tournament correlation.

Pre-registered decision rule (do not change after seeing results)
-----------------------------------------------------------------
Keep the capability features in the deployment ONLY IF
  1. v31raw beats v29np in at least 6 of 8 folds (sign test), AND
  2. the tournament-cluster bootstrap 95% CI of the paired delta has lower
     bound > 0.
Otherwise treat the capability gain as noise and fall back to v29np.
The same rule is applied to v37oo (own_opp) and v35 (team style) as secondary
questions.  The rule is printed verbatim in the report and evaluated in code.

Known limitations (shared with v40, do not affect the paired comparison)
-----------------------------------------------------------------------
* Candidate pools come from base models (v9/v12) trained through 2026-10-27, so
  early-2025 folds have pool leakage.  Absolute Top-3 is optimistic and NOT
  comparable across folds; only paired within-fold deltas are reported.
* The hero table and daily meta features are built once with a fixed as-of date
  (2026-10-01).  Again shared by every configuration in every fold.
* LOTO is symmetric: early folds train on later tournaments.  It answers "is the
  feature real", not "will it help at the next event".  A forward-chain variant
  (--mode forward) is provided for the latter and reuses the same caches.

Usage
-----
    # one-time cache build (only needed once, ~10-20 min)
    python scripts/experiment_loto_selector.py --build-cache

    # screening: 2 seeds, all 5 configs, both phases
    python scripts/experiment_loto_selector.py --seeds 42 43
"""

from __future__ import annotations
import os

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_selector_v25 as v25  # noqa: E402
import evaluate_selector_v27 as v27  # noqa: E402
import evaluate_selector_v35_teamstyle as v35  # noqa: E402
from evaluate_camp_relation_prior import (  # noqa: E402
    ban_relation_prior,
    load_relation_matrices,
    relation_prior,
)
from evaluate_91m_meta_prior import feature_prior, load_daily, rolling_zscores  # noqa: E402
from evaluate_oct_holdout import build_table, load_data  # noqa: E402
from evaluate_selector_v28 import append_composition  # noqa: E402
from evaluate_selector_v31_capabilities import append_capabilities, load_caps  # noqa: E402
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, LEAGUES_PARQUET  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from tune_blend import logits_for as ppo_logits_for  # noqa: E402

PHASES = {"ban": {0, 2}, "pick": {1, 3}}

# (league_id, short name) ordered by start date; must be the 8 five-ban events.
TOURNAMENTS = [
    ("20250001", "25 春季赛"),
    ("20250002", "25 夏季赛"),
    ("20250003", "25 年总"),
    ("20250004", "25 冬季杯"),
    ("20260001", "26 春季赛"),
    ("20260002", "26 挑战者杯"),
    ("20260003", "26 夏季赛"),
    ("20260004", "26 年总"),
]
LOTO_START, LOTO_END = "2025-01-01", "2026-11-01"

# name, pool, comp, player, caps mode, style -- identical to v40
CONFIGS = [
    ("v25", "base", False, True, None, False),
    ("v29np", "wide", True, False, None, False),
    ("v31raw", "wide", True, True, "raw", False),
    ("v35", "wide", True, True, "raw", True),
    ("v37oo", "wide", True, True, "own_opp", False),
    ("v38asof", "wide", True, False, "asof", False),
]

CACHE = Path("runs/selector_loto_cache.pt")
ROWS = Path("runs/selector_loto_rows.pt")
OUT = Path("reports/selector_loto.json")
REPORT = Path("reports/selector_loto.md")

RULE_TEXT = (
    "Keep a feature set only if (1) it beats v29np in >=6/8 folds and "
    "(2) the tournament-cluster bootstrap 95% CI of the paired Top-3 delta "
    "has lower bound > 0. Otherwise treat the gain as noise."
)


# --------------------------------------------------------------------------- #
# data helpers
# --------------------------------------------------------------------------- #
def subset_data(data: dict, idx: np.ndarray) -> dict:
    """Slice a seq.to_data dict to decisions ``idx``; keep global tensors intact."""
    n = len(data["actions"])
    idx_t = torch.as_tensor(idx, dtype=torch.long)
    out = {}
    for k, v in data.items():
        if isinstance(v, torch.Tensor):
            out[k] = v[idx_t] if v.ndim > 0 and v.shape[0] == n else v
        elif isinstance(v, np.ndarray):
            out[k] = v[idx] if v.ndim > 0 and v.shape[0] == n else v
        elif isinstance(v, list) and len(v) == n:
            out[k] = [v[int(i)] for i in idx]
        else:
            out[k] = v
    return out


def make_splits(data, rows, league_of, test_lid, val_lid, train_lids=None):
    """Map global rows to local (rows, data) per split with remapped ``di``."""
    if train_lids is None:
        train_lids = [l for l, _ in TOURNAMENTS if l not in (test_lid, val_lid)]
    out = {}
    for split, lids in (("train", train_lids),
                        ("val", [val_lid]), ("test", [test_lid])):
        mask = np.isin(league_of, lids)
        idx = np.flatnonzero(mask)
        local = {int(g): i for i, g in enumerate(idx)}
        rs = []
        for r in rows:
            g = int(r["di"])
            if g not in local:
                continue
            rr = dict(r)
            rr["di"] = local[g]
            rs.append(rr)
        out[split] = (rs, subset_data(data, idx))
    return out


def fit_steps(model, train_rows, val_rows, args, batch_size=256,
              steps=250, val_every=25):
    """Step-budget trainer: same loss/early-stopping as v27.fit_torch but with
    an explicit optimizer-step budget instead of epoch-based mini-batching.

    v27's epoch formula gives ~250 steps for the old 24k window but ~840 steps
    for a 36k LOTO training fold, which made the full 8-fold run take ~11h.
    A fixed 250-step budget keeps the optimizer step count comparable to v40
    while running ~7x faster (measured on this CPU).
    """
    x, y, pad = v27.pack(train_rows)
    vx, vy, vpad = v27.pack(val_rows) if val_rows else (None, None, None)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    n = x.shape[0]
    gen = torch.Generator().manual_seed(0)
    best = (float("inf"), None)
    stale = 0
    order, cursor, step = None, 0, 0
    model.train()
    while step < steps:
        if order is None or cursor >= n:
            order = torch.randperm(n, generator=gen)
            cursor = 0
        idx = order[cursor:cursor + batch_size]
        xb, yb, pb = x[idx], y[idx], pad[idx]
        opt.zero_grad()
        loss = v27.listwise_loss(model(xb, pb), yb, pb, args.label_smooth)
        loss.backward()
        opt.step()
        step += 1
        cursor += batch_size
        if vx is not None and step % val_every == 0:
            model.eval()
            with torch.no_grad():
                vl = float(v27.listwise_loss(model(vx, vpad), vy, vpad, args.label_smooth))
            model.train()
            if vl < best[0]:
                best, stale = (vl, copy.deepcopy(model.state_dict())), 0
            else:
                stale += val_every
                if stale >= args.patience:
                    break
    if best[1] is not None:
        model.load_state_dict(best[1])
    model.eval()
    return model


def cluster_boot_delta(deltas: np.ndarray, n_boot: int = 5000, seed: int = 0) -> dict:
    """Resample tournament-level paired deltas (clusters), not decisions."""
    d = np.asarray(deltas, dtype=float)
    rng = np.random.default_rng(seed)
    boots = np.asarray([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return {
        "delta": float(d.mean()),
        "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
        "folds": len(d), "sign_positive": int((d > 0).sum()),
    }


def jsonable(report: dict) -> dict:
    """Drop raw hit vectors so incremental JSON writes stay serializable."""
    out = json.loads(json.dumps(report, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    for fold in out.get("folds", {}).values():
        for phase in fold.get("phases", {}).values():
            for entry in phase.values():
                entry.pop("_hits3", None)
    return out


def write_report(report: dict, path: Path) -> None:
    lines = [
        "# LOTO：按赛事留一交叉验证",
        "",
        f"> 协议：{report['protocol']}；seed={report['seeds']}；"
        f"耗时 {report.get('elapsed_sec', '?')}s",
        "",
        f"**预注册决策规则**：{RULE_TEXT}",
        "",
        "## 1. 赛事与决策数",
        "",
        "| 赛事 | 局数 | 决策数 |",
        "|---|---:|---:|",
    ]
    for t in report["tournaments"]:
        lines.append(f"| {t['id']} {t['name']} | {t.get('n_games', '?')} | {t['n_decisions']:,} |")
    lines += ["", "## 2. 各配置 Top-3（跨赛事等权平均）", "",
              "| phase | config | 等权 Top-3 | 按 n 加权 |", "|---|---|---:|---:|"]
    for phase, s in report["summary"].items():
        for name, e in s.items():
            lines.append(f"| {phase} | {name} | {e['mean_top3_unweighted']*100:.2f} | "
                         f"{e['mean_top3_by_n']*100:.2f} |")
    n_folds = len(report.get("folds", {}))
    lines += ["", "## 3. 能力特征的核心检验（相对 v29np 的配对 Top-3 差值）", "",
              f"CI 来自 **{n_folds} 个赛事级差值的 cluster bootstrap**（不是决策级抽样），"
              "sign 是正的折数。", "",
              "| phase | config | Δpp | 95% CI (pp) | sign | 规则 |",
              "|---|---|---:|---|---:|---|"]
    for phase, s in report["summary"].items():
        for name, e in s.items():
            st = e["vs_v29np"]
            if not st:
                continue
            ci = st["ci95"]
            verdict = "PASS（保留）" if st["passes_rule"] else "FAIL（判为噪声）"
            need = st.get("sign_threshold", int(np.ceil(0.75 * st["folds"])))
            lines.append(
                f"| {phase} | {name} | {st['delta']*100:+.2f} | "
                f"[{ci[0]*100:+.2f}, {ci[1]*100:+.2f}] | {st['sign_positive']}/{st['folds']} "
                f"(需≥{need}) | {verdict} |")
    lines += ["", "## 4. 逐折差值（供核查方向一致性）", "",
              "| phase | config | " + " | ".join(t["id"] for t in report["tournaments"]) + " |",
              "|---|---|" + "---:|" * len(report["tournaments"])]
    for phase, s in report["summary"].items():
        for name, e in s.items():
            if not e["deltas_by_fold"]:
                continue
            cells = [f"{e['deltas_by_fold'][t['id']]*100:+.2f}"
                     for t in report["tournaments"] if t["id"] in e["deltas_by_fold"]]
            lines.append(f"| {phase} | {name} | " + " | ".join(cells) + " |")
    lines += ["", "## 5. 已知限制", "",
              "- 候选池来自训练到 2026-10-27 的 v9/v12 base 模型，早期赛事折有泄漏；"
              "**只比较同折内的配对差值，不比绝对 Top-3**。",
              "- 英雄表与 91m 日更特征固定 as-of 2026-10-01，所有配置共享。",
              "- LOTO 是对称切分（早期折会用后面的赛事训练）；回答的是“特征是否真实有效”，"
              "不是“下个赛事会不会涨”。后者用 `--mode forward` 另跑。",
              "- 本次为筛选：2 seed。规则通过的折若接近阈值，应补 4 seed 复核后再改部署。",
              ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #
# one-time cache build over all 8 tournaments
# --------------------------------------------------------------------------- #
def build_cache(args, caps, hist, rate):
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2024-10-01")].copy()
    leagues = pd.read_parquet(LEAGUES_PARQUET)
    if "league_name" in leagues.columns:
        games = games.merge(leagues[["league_id", "league_name"]], on="league_id", how="left")
    games = games.sort_values(["match_id", "game_no"])
    pool_games = games[(games["date"] >= LOTO_START) & (games["date"] < LOTO_END)].copy()
    print(f"[games] pool={len(pool_games)} tournaments={pool_games.league_id.nunique()}", flush=True)

    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(
        Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    name_to_id = dict(zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int)))
    table = build_table(games, "2026-10-01", 42, heroes, hero_ids, args.meta)
    lineups_map, player_vocab, player_pool, form_map = v25.seq.build_player_context(
        args.raw_games, table, "2026-07-01")
    patch_desc = v25.seq.load_patch_descriptors(args.patch_descriptors)
    data, _issues = load_data(pool_games, table, 20, lineups_map, player_vocab,
                              player_pool, form_map, patch_descriptors=patch_desc)
    print(f"[data] decisions={len(data['actions'])}", flush=True)

    # league label per decision, from the series id (exact, no date-range guessing)
    series_to_league = dict(zip(pool_games["match_id"].astype(str), pool_games["league_id"].astype(str)))
    league_of = np.asarray([series_to_league.get(str(s), "unknown")
                            for s in data["series_ids"]], dtype=object)
    unknown = int((league_of == "unknown").sum())
    if unknown:
        raise SystemExit(f"{unknown} decisions have no league label")
    counts = {lid: int((league_of == lid).sum()) for lid, _ in TOURNAMENTS}
    print("[leagues] " + " ".join(f"{lid}:{n}" for lid, n in counts.items()), flush=True)

    # frozen base logits / priors / sampling hits (mirrors evaluate_selector_v25)
    ppo = DraftPolicy.load(args.v12_ppo)

    def v12_logits(d):
        return v25.phase_blend(ppo_logits_for(ppo, d),
                               v25.model_logits([args.v12_dir, args.v12_dir2], d), d)

    t0 = time.time()
    logits12 = v12_logits(data)
    logits9 = v25.model_logits([args.v9_dir, args.v9_dir2], data)
    print(f"[logits] done ({time.time()-t0:.0f}s)", flush=True)
    counter, duo, trio, _ = load_relation_matrices(args.relations, table.hero_ids, name_to_id)
    rel = relation_prior(data, counter, duo, trio, 0.5, 0.0)
    banrel = ban_relation_prior(data, counter, duo, 1.0)
    dates = sorted(set(pd.to_datetime(data["dates"]).normalize()))
    feats = rolling_zscores(load_daily(args.daily), dates, 30, table.hero_ids)
    meta = feature_prior(data, feats, ["evt_win_30d", "evt_pick_30d", "evt_ban_30d"])

    def add_prior(logits, prior, phases_):
        ph = torch.as_tensor(data["phases"], dtype=torch.long)
        m = torch.zeros_like(ph, dtype=torch.bool)
        for p in phases_:
            m |= ph == p
        return logits + 0.16 * torch.where(m.unsqueeze(1), prior, torch.zeros_like(prior))

    logits12 = add_prior(logits12, rel, (1, 3))
    logits12 = add_prior(logits12, banrel, (2,))
    logits12 = add_prior(logits12, meta, (1, 2, 3))
    hits12 = v25.sample_hits(logits12, data["mask"], [1.0, 1.25], 32, 4200)
    hits9 = v25.sample_hits(logits9, data["mask"], [1.0, 1.25], 32, 9200)
    print(f"[hits] done ({time.time()-t0:.0f}s)", flush=True)

    # build_rows_for_pool indexes every cache array by split name; the LOTO
    # cache has a single split ("all") holding every tournament.
    cache = {k: {"all": v} for k, v in {
        "logits12": logits12, "logits9": logits9, "meta": meta,
        "rel": rel, "banrel": banrel, "hits12": hits12, "hits9": hits9,
    }.items()}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, CACHE)
    print(f"[cache] wrote {CACHE}", flush=True)

    camp_ban, camp_pick = v27.camp_vectors(args, table)
    rows_all = {}
    for pool in ("base", "wide"):
        fake = argparse.Namespace(sample_min_hits=args.sample_min_hits)
        rows_all[pool] = v27.build_rows_for_pool(pool, {"all": data}, table,
                                                  cache, camp_ban, camp_pick, fake)["all"]
        print(f"[rows] {pool} n={len(rows_all[pool])}", flush=True)
    rows_blob = {"rows": rows_all, "league_of": league_of,
                 "counts": counts, "tournaments": TOURNAMENTS}
    torch.save(rows_blob, ROWS)
    print(f"[rows] wrote {ROWS}", flush=True)
    return data, table, rows_all, league_of, caps, hist, rate


# --------------------------------------------------------------------------- #
# per-fold feature surgery (identical to v40)
# --------------------------------------------------------------------------- #
def build_rows(rows_all, data, table, caps, hist, rate, cfg, phase, asof=None):
    name, pool, comp, player, caps_mode, style = cfg
    rows = [r for r in rows_all if r["ph"] in PHASES[phase]]
    if comp:
        rows = append_composition(rows, data, table)
    if not player:
        rows = v27.drop_player(rows, 6 if comp else 0)
    if caps_mode == "asof":
        from evaluate_selector_v38_asof import append_asof
        rows = append_asof(rows, data, table, asof)
    elif caps_mode:
        rows = append_capabilities(rows, data, table, caps, caps_mode)
    if style:
        rows = v35.append_team_style(rows, data, table, caps, hist, rate)
    return rows


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build-cache", action="store_true", help="(re)build the all-tournament cache")
    ap.add_argument("--mode", choices=["loto", "forward"], default="loto",
                    help="loto: symmetric 8-fold; forward: train all earlier tournaments -> next")
    ap.add_argument("--configs", nargs="+", default=[c[0] for c in CONFIGS])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ap.add_argument("--epochs", type=int, default=260,
                    help="kept for v27 compatibility; the LOTO run uses --steps")
    ap.add_argument("--steps", type=int, default=250, help="optimizer-step budget per seed")
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--sample-min-hits", type=int, default=2)
    ap.add_argument("--folds", nargs="+", default=[lid for lid, _ in TOURNAMENTS],
                    help="limit test tournaments (for smoke tests)")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--report", type=Path, default=REPORT)
    # artifact paths (defaults identical to evaluate_selector_v25/v40)
    ap.add_argument("--meta", type=Path, default=Path("runs/agent_kpl_v12_patch/hero_meta.npz"))
    ap.add_argument("--patch-descriptors", type=Path,
                    default=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"))
    ap.add_argument("--ranked-meta", type=Path, default=Path("data/processed/camp_ranked_meta.npz"))
    ap.add_argument("--raw-games", type=Path,
                    default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    ap.add_argument("--v12-dir", type=Path, default=Path("runs/bc_seq_v12a42"))
    ap.add_argument("--v12-dir2", type=Path, default=Path("runs/bc_seq_v12a43"))
    ap.add_argument("--v12-ppo", type=Path, default=Path("runs/agent_kpl_v12_patch/policy_ppo.pt"))
    ap.add_argument("--v9-dir", type=Path, default=Path("runs/bc_seq_v9a42"))
    ap.add_argument("--v9-dir2", type=Path, default=Path("runs/bc_seq_v9a43"))
    ap.add_argument("--relations", type=Path, default=Path("data/processed/camp_hero_relations_ui.jsonl"))
    ap.add_argument("--daily", type=Path, default=Path("data/processed/91m/hero_daily.parquet"))
    ap.add_argument("--caps", type=Path, default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--asof", type=Path, default=Path("runs/asof_hero_stats.npz"),
                    help="versioned hero stats for v38asof (build_asof_hero_stats.py)")
    args = ap.parse_args()

    torch.set_num_threads(4)
    caps, _ = load_caps(args.caps)
    from evaluate_selector_v38_asof import load_asof
    asof = load_asof(args.asof)
    games = pd.read_parquet(GAMES_PARQUET)
    hist, rate = v35.build_history(games)

    if args.build_cache or not (CACHE.exists() and ROWS.exists()):
        data, table, rows_all, league_of, caps, hist, rate = build_cache(args, caps, hist, rate)
    else:
        cache = torch.load(CACHE, map_location="cpu", weights_only=False)
        blob = torch.load(ROWS, map_location="cpu", weights_only=False)
        rows_all, league_of = blob["rows"], blob["league_of"]
        print(f"[cache] loaded {CACHE} / {ROWS}", flush=True)
        # rebuild table/data identically for feature surgery
        games_all = pd.read_parquet(GAMES_PARQUET)
        games_all = games_all[(games_all["ban_count"] == 5) &
                              (games_all["date"] >= "2024-10-01")].copy()
        heroes = pd.read_parquet(HEROES_PARQUET)
        hero_ids = sorted(int(h) for h in json.loads(
            Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
        table = build_table(games_all, "2026-10-01", 42, heroes, hero_ids, args.meta)
        lineups_map, player_vocab, player_pool, form_map = v25.seq.build_player_context(
            args.raw_games, table, "2026-07-01")
        patch_desc = v25.seq.load_patch_descriptors(args.patch_descriptors)
        pool_games = games_all[(games_all["date"] >= LOTO_START) &
                               (games_all["date"] < LOTO_END)].copy()
        data, _ = load_data(pool_games, table, 20, lineups_map, player_vocab,
                            player_pool, form_map, patch_descriptors=patch_desc)
        if len(data["actions"]) != len(league_of):
            raise SystemExit("row cache / data length mismatch -- rebuild cache")

    by_name = {c[0]: c for c in CONFIGS}
    configs = [by_name[n] for n in args.configs]
    game_counts = (pd.read_parquet(GAMES_PARQUET).query("ban_count == 5")
                   .groupby("league_id").size().to_dict())
    report = {
        "protocol": ("leave-one-tournament-out" if args.mode == "loto"
                     else "forward-chain (train earlier tournaments -> predict next)"),
        "rule": RULE_TEXT,
        "tournaments": [{"id": lid, "name": name,
                         "n_games": int(game_counts.get(lid, 0)),
                         "n_decisions": int((league_of == lid).sum())}
                        for lid, name in TOURNAMENTS],
        "configs": args.configs, "seeds": args.seeds, "mode": args.mode,
        "folds": {}, "summary": {},
    }

    t_start = time.time()
    for j, (test_lid, test_name) in enumerate(TOURNAMENTS):
        if test_lid not in args.folds:
            continue
        if args.mode == "loto":
            val_lid = (TOURNAMENTS[j - 1] if j > 0 else TOURNAMENTS[j + 1])[0]
            train_lids = [l for l, _ in TOURNAMENTS if l not in (test_lid, val_lid)]
        else:
            if j == 0:
                continue
            val_lid = TOURNAMENTS[j - 1][0]
            train_lids = [l for l, _ in TOURNAMENTS[:j - 1]]
            if not train_lids:
                continue
        print(f"\n=== fold test={test_lid}({test_name}) val={val_lid} "
              f"train={','.join(train_lids)} ===", flush=True)

        fold = {"val": val_lid, "train": train_lids, "phases": {}}
        for phase in ("ban", "pick"):
            entry = {}
            for cfg in configs:
                name = cfg[0]
                splits = make_splits(data, rows_all[cfg[1]], league_of, test_lid,
                                     val_lid, train_lids=train_lids)
                if phase == "ban" and name == configs[0][0]:
                    print(f"  n=(tr {len(splits['train'][0])}, va {len(splits['val'][0])}, "
                          f"te {len(splits['test'][0])})", flush=True)
                rows_by = {}
                for split in ("train", "val", "test"):
                    rs, ds = splits[split]
                    rows_by[split] = build_rows(rs, ds, table, caps, hist, rate,
                                                cfg, phase, asof=asof)
                tr, va, te = rows_by["train"], rows_by["val"], rows_by["test"]
                arch = "attn" if phase == "ban" else "mlp"
                d_in = tr[0]["x"].shape[1]
                seed_scores, per_seed = [], []
                for sd in args.seeds:
                    torch.manual_seed(sd * 100 + v27.PHASE_SEED_OFFSET[phase])
                    np.random.seed(sd)
                    model = v27.SetAttentionRanker(d_in) if arch == "attn" else v27.MaskedMLP(d_in)
                    model = fit_steps(model, tr, va, args, steps=args.steps)
                    _, v3 = v27.rank_metrics(va, v27.score_rows("torch", model, va))
                    sc = v27.score_rows("torch", model, te)
                    h1, h3 = v27.rank_metrics(te, sc)
                    per_seed.append({"seed": sd, "val_top3": float(v3.mean()),
                                     "test_top1": float(h1.mean()), "test_top3": float(h3.mean())})
                    seed_scores.append([np.asarray(a, dtype=np.float64) for a in sc])
                ens = [np.mean([s[i] for s in seed_scores], axis=0) for i in range(len(te))]
                e1, e3 = v27.rank_metrics(te, ens)
                entry[name] = {
                    "arch": arch, "input_dim": d_in, "n_train": len(tr),
                    "n_test": len(te), "per_seed": per_seed,
                    "ens_top1": float(e1.mean()), "ens_top3": float(e3.mean()),
                    "_hits3": e3,
                }
                print(f"  [{phase}/{name}] top3 {e3.mean():.4f} "
                      f"(n_train={len(tr)}, dim={d_in})", flush=True)
            fold["phases"][phase] = entry
        report["folds"][test_lid] = fold
        print(f"  fold done, elapsed {time.time()-t_start:.0f}s", flush=True)
        # write incrementally so a long run can be inspected mid-flight
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(jsonable(report), ensure_ascii=False, indent=2),
                            encoding="utf-8")

    # ------------------------------------------------------------------ #
    # paired summary with tournament-cluster bootstrap
    # ------------------------------------------------------------------ #
    summary = {}
    for phase in ("ban", "pick"):
        s = {}
        for name in args.configs:
            top3 = [report["folds"][lid]["phases"][phase][name]["ens_top3"]
                    for lid in report["folds"]]
            if "v29np" in args.configs and name != "v29np":
                deltas = []
                for lid in report["folds"]:
                    a = report["folds"][lid]["phases"][phase]["v29np"]["_hits3"]
                    b = report["folds"][lid]["phases"][phase][name]["_hits3"]
                    deltas.append(float(np.asarray(b).mean() - np.asarray(a).mean()))
                stat = cluster_boot_delta(np.asarray(deltas))
                # primary rule is >=6/8; keep the same 75% threshold if a
                # partial/fold-limited run (e.g. forward-chain, 6 folds) is used
                need = int(np.ceil(0.75 * stat["folds"]))
                stat["sign_threshold"] = need
                stat["passes_rule"] = bool(
                    stat["sign_positive"] >= need and stat["ci95"][0] > 0)
                deltas_by_fold = dict(zip(report["folds"].keys(),
                                          [round(d, 5) for d in deltas]))
            else:
                stat, deltas_by_fold = None, None
            s[name] = {
                "mean_top3_unweighted": float(np.mean(top3)),
                "mean_top3_by_n": float(np.average(
                    top3, weights=[report["folds"][l]["phases"][phase][name]["n_test"]
                                   for l in report["folds"]])),
                "per_fold_top3": dict(zip(report["folds"].keys(),
                                          [round(float(t), 5) for t in top3])),
                "vs_v29np": stat,
                "deltas_by_fold": deltas_by_fold,
            }
        summary[phase] = s
    report["summary"] = summary
    # strip raw hit vectors from the saved report
    for lid in report["folds"]:
        for phase in report["folds"][lid]["phases"]:
            for name in report["folds"][lid]["phases"][phase]:
                report["folds"][lid]["phases"][phase][name].pop("_hits3", None)
    report["elapsed_sec"] = round(time.time() - t_start, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(report, args.report)
    print(f"\n[out] {args.out} / {args.report}  ({report['elapsed_sec']}s)", flush=True)
    for phase in ("ban", "pick"):
        print(f"\n== {phase} paired vs v29np (cluster bootstrap over 8 tournaments) ==")
        for name, e in summary[phase].items():
            st = e["vs_v29np"]
            if st:
                print(f"  {name:7s} mean {e['mean_top3_unweighted']:.4f} "
                      f"delta {st['delta']*100:+.2f}pp CI[{st['ci95'][0]*100:+.2f},"
                      f"{st['ci95'][1]*100:+.2f}] sign {st['sign_positive']}/{st['folds']} "
                      f"RULE={'PASS' if st['passes_rule'] else 'FAIL'}")
            else:
                print(f"  {name:7s} mean {e['mean_top3_unweighted']:.4f}")


if __name__ == "__main__":
    main()
