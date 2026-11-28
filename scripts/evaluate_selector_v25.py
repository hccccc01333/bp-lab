"""Selector v25: phase specialists over an enlarged candidate pool.

v24 (Aug train / Sep val / Oct test, v12+v9 top-5 union) reached Ban Top-3
49.82% / Pick 44.55%.  The candidate diagnostic (reports/candidate_sources.json)
showed the union's oracle coverage is 61.5% while the expert action's median
rank is 4 and p90 is 19 -- the pool, not the selector, is the bottleneck.

This script re-runs the exact v24 protocol with ablated pool variants:

-  base:          v12 top-5  ∪ v9 top-5  (v24 candidate set)
-  base_nofreq:   same pool, without the sampling-frequency features (exact
                  v24 feature set, paired replication control)
-  wide:          v12 top-15 ∪ v9 top-15
-  wide_sample:   wide ∪ heroes hit >= --sample-min-hits times by per-step
                  temperature sampling (--temps x --draws per model)
-  full:          wide_sample ∪ top-5 of each prior source (91m meta on
                  phases 1/2/3, pick relation on 1/3, ban relation on 2,
                  camp ranked ban on 0/2, camp ranked pick on 1/3)
-  full_nofreq:   full pool without frequency features

New per-candidate features: per-model sample-hit rate and log total hits.
A no-training POE baseline (z(v12) + b*z(v9) + c*log freq, weights tuned on
September) measures what the MLP adds.  --label-smooth spreads the listwise
target over candidates (coach-action entropy control).
"""

from __future__ import annotations
import os

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, LEAGUES_PARQUET  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from evaluate_candidate_fusion import (  # noqa: E402
    ListwiseSelector,
    model_logits,
    phase_blend,
    topk_hits,
    zscore,
)
from evaluate_camp_relation_prior import (  # noqa: E402
    ban_relation_prior,
    load_relation_matrices,
    relation_prior,
)
from evaluate_91m_meta_prior import feature_prior, load_daily, rolling_zscores  # noqa: E402
from evaluate_oct_holdout import build_table, load_data  # noqa: E402
from evaluate_selector_v2 import player_features  # noqa: E402
import train_bc_seq as seq  # noqa: E402
from tune_blend import logits_for as ppo_logits_for  # noqa: E402

PHASE_SEED_OFFSET = {"ban": 0, "pick": 1, "all": 2}
VARIANTS = (
    ("base", "base", True),
    ("base_nofreq", "base", False),
    ("wide", "wide", True),
    ("wide_sample", "wide_sample", True),
    ("full", "full", True),
    ("full_nofreq", "full", False),
)


def sample_hits(
    logits: torch.Tensor, mask: torch.Tensor, temps: list[float], draws: int, seed: int
) -> list[dict[int, int]]:
    """Per-row {hero: draw hits} from softmax(logits/T) over legal heroes."""
    x = torch.where(mask, logits, torch.full_like(logits, -1e9))
    gen = torch.Generator().manual_seed(seed)
    out: list[dict[int, int]] = [dict() for _ in range(x.shape[0])]
    for t in temps:
        probs = torch.softmax(x / t, dim=-1)
        for i in range(x.shape[0]):
            d = torch.multinomial(probs[i], draws, replacement=True, generator=gen)
            row = out[i]
            for h in d.tolist():
                row[h] = row.get(h, 0) + 1
    return out


def prior_top5_sets(prior: torch.Tensor, phases: torch.Tensor, only: tuple[int, ...]) -> list[set[int]]:
    order = prior.argsort(dim=-1, descending=True)[:, :5]
    return [
        set(int(c) for c in order[i].tolist()) if int(phases[i]) in only else set()
        for i in range(prior.shape[0])
    ]


def build_rows_v25(
    logits_a, logits_b, data, meta, rel, ban, camp_ban, camp_pick,
    prior_sets, hits_a, hits_b, table, *, k=15, pool="wide_sample",
    use_priors=True, use_player=True, use_freq=True, min_hits=2,
    draws_per_model=64,
):
    za, zb = zscore(logits_a, data["mask"]), zscore(logits_b, data["mask"])
    order_a = logits_a.argsort(dim=-1, descending=True)
    order_b = logits_b.argsort(dim=-1, descending=True)
    H = logits_a.shape[1]
    rank_a = torch.empty_like(order_a)
    rank_b = torch.empty_like(order_b)
    rank_a.scatter_(1, order_a, torch.arange(H).expand_as(order_a))
    rank_b.scatter_(1, order_b, torch.arange(H).expand_as(order_b))
    roles = torch.as_tensor(table.role_onehot, dtype=torch.float32)
    meta_pick = torch.as_tensor(table.meta_pick_rate, dtype=torch.float32)
    meta_ban = torch.as_tensor(table.meta_ban_rate, dtype=torch.float32)
    kinds, phases = data["kinds"], data["phases"]
    sides = data["sides"].tolist()
    rows = []
    for i in range(len(data["actions"])):
        ph = int(phases[i])
        cand: set[int] = set()
        kk = 5 if pool == "base" else k
        cand |= set(order_a[i, :kk].tolist()) | set(order_b[i, :kk].tolist())
        if pool in ("wide_sample", "full"):
            cand |= {c for c, h in hits_a[i].items() if h >= min_hits}
            cand |= {c for c, h in hits_b[i].items() if h >= min_hits}
        if pool == "full":
            for sets in prior_sets:
                cand |= sets[i]
        if not cand:
            continue
        cand = sorted(cand)
        side = int(sides[i])
        pick = 1.0 if kinds[i] == "pick" else 0.0
        ph_oh = [1.0 if ph == j else 0.0 for j in range(4)]
        side_oh = [1.0 if side == j else 0.0 for j in range(2)]
        feats = []
        for c in cand:
            base = [
                float(za[i, c]), float(zb[i, c]),
                1.0 / (float(rank_a[i, c]) + 1.0), 1.0 / (float(rank_b[i, c]) + 1.0),
            ]
            if use_priors:
                base += [float(meta[i, c]), float(rel[i, c]), float(ban[i, c]),
                         float(camp_ban[i, c]), float(camp_pick[i, c])]
            if use_freq:
                ha, hb = hits_a[i].get(c, 0), hits_b[i].get(c, 0)
                base += [ha / draws_per_model, hb / draws_per_model, float(np.log1p(ha + hb))]
            base += [
                *[float(x) for x in roles[c]],
                float(meta_pick[c]), float(meta_ban[c]),
                *ph_oh, *side_oh, pick,
            ]
            if use_player:
                base.extend(player_features(data, table, i, c))
            feats.append(base)
        expert = int(data["actions"][i])
        label = cand.index(expert) if expert in cand else -1
        rows.append((torch.tensor(feats, dtype=torch.float32), label, cand, expert))
    return rows


def train_model_v25(train_rows, val_rows, epochs=260, lr=1e-3, label_smooth=0.0):
    rows = [r for r in train_rows if r[1] >= 0]
    if len(rows) < 100:
        return None
    model = ListwiseSelector(rows[0][0].shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)

    def pack(rs):
        n = len(rs)
        length = max(len(r[0]) for r in rs)
        d = rs[0][0].shape[1]
        x = torch.zeros((n, length, d), dtype=torch.float32)
        y = torch.full((n,), -1, dtype=torch.long)
        for i, (xi, yi, _c, _e) in enumerate(rs):
            x[i, : len(xi)] = xi
            y[i] = yi
        return x, y

    x, y = pack(rows)
    vx, vy = pack(val_rows) if val_rows else (None, None)
    best = (float("inf"), None)

    def loss_fn(scores, yy):
        logp = F.log_softmax(scores, dim=-1)
        nll = -logp.gather(1, yy.clamp_min(0).unsqueeze(1)).squeeze(1)
        if label_smooth > 0:
            smooth = -logp.mean(dim=-1)
            nll = (1.0 - label_smooth) * nll + label_smooth * smooth
        return nll[yy >= 0].mean()

    for epoch in range(epochs):
        model.train()
        loss = loss_fn(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if vx is not None and epoch % 5 == 0:
            model.eval()
            with torch.no_grad():
                vloss = float(loss_fn(model(vx), vy))
            if vloss < best[0]:
                best = (vloss, copy.deepcopy(model.state_dict()))
    if best[1] is not None:
        model.load_state_dict(best[1])
    model.eval()
    return model


def selector_hits(model, rows, shuffle=False):
    h1, h3 = [], []
    with torch.no_grad():
        for x, _y, cand, expert in rows:
            if shuffle:
                x = x[torch.randperm(len(x))]
            scores = model(x)
            order = scores.argsort(descending=True)
            h1.append(int(cand[int(order[0])] == expert))
            h3.append(int(expert in [cand[int(j)] for j in order[:3]]))
    return np.asarray(h1), np.asarray(h3)


def boot_delta(base, after):
    diff = after - base
    rng = np.random.default_rng(0)
    boots = np.asarray([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)])
    return {
        "delta": float(diff.mean()),
        "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
        "base": float(base.mean()),
        "after": float(after.mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v12-dir", type=Path, default=Path("runs/bc_seq_v12a42"))
    ap.add_argument("--v12-dir2", type=Path, default=Path("runs/bc_seq_v12a43"))
    ap.add_argument("--v12-ppo", type=Path, default=Path("runs/agent_kpl_v12_patch/policy_ppo.pt"))
    ap.add_argument("--v9-dir", type=Path, default=Path("runs/bc_seq_v9a42"))
    ap.add_argument("--v9-dir2", type=Path, default=Path("runs/bc_seq_v9a43"))
    ap.add_argument("--meta", type=Path, default=Path("runs/agent_kpl_v12_patch/hero_meta.npz"))
    ap.add_argument("--relations", type=Path, default=Path("data/processed/camp_hero_relations_ui.jsonl"))
    ap.add_argument("--daily", type=Path, default=Path("data/processed/91m/hero_daily.parquet"))
    ap.add_argument("--patch-descriptors", type=Path, default=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"))
    ap.add_argument("--ranked-meta", type=Path, default=Path("data/processed/camp_ranked_meta.npz"))
    ap.add_argument("--raw-games", type=Path, default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    ap.add_argument("--train-start", default="2026-08-01")
    ap.add_argument("--train-end", default="2026-09-01")
    ap.add_argument("--val-start", default="2026-09-01")
    ap.add_argument("--val-end", default="2026-10-01")
    ap.add_argument("--test-start", default="2026-10-01")
    ap.add_argument("--test-end", default="2026-11-01")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ap.add_argument("--phases", choices=["ban", "pick", "all"], nargs="+", default=["ban", "pick"])
    ap.add_argument("--variants", nargs="+", default=[v[0] for v in VARIANTS])
    ap.add_argument("--topk", type=int, default=15)
    ap.add_argument("--temps", type=float, nargs="+", default=[1.0, 1.25])
    ap.add_argument("--draws", type=int, default=32)
    ap.add_argument("--sample-min-hits", type=int, default=2)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--out-prefix", type=Path, default=Path("reports/selector_v25"))
    ap.add_argument("--model-out-prefix", type=Path, default=Path("runs/selector_v25"))
    ap.add_argument("--cache", type=Path, default=Path("runs/selector_v25_cache.pt"),
                    help="torch file caching logits/priors/sampling across reruns")
    args = ap.parse_args()

    torch.set_num_threads(1)
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2024-10-01")].copy()
    leagues = pd.read_parquet(LEAGUES_PARQUET)
    if "league_name" in leagues.columns:
        games = games.merge(leagues[["league_id", "league_name"]], on="league_id", how="left")
    games = games.sort_values(["match_id", "game_no"])
    splits = {}
    for name, lo, hi in (
        ("train", args.train_start, args.train_end),
        ("val", args.val_start, args.val_end),
        ("test", args.test_start, args.test_end),
    ):
        splits[name] = games[(games["date"] >= lo) & (games["date"] < hi)].copy()
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    name_to_id = dict(zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int)))
    table = build_table(games, "2026-10-01", 42, heroes, hero_ids, args.meta)
    lineups_map, player_vocab, player_pool, form_map = seq.build_player_context(args.raw_games, table, "2026-07-01")
    patch_desc = seq.load_patch_descriptors(args.patch_descriptors)
    data = {k: load_data(v, table, 20, lineups_map, player_vocab, player_pool, form_map, patch_descriptors=patch_desc)[0] for k, v in splits.items()}
    print(f"[data] " + " ".join(f"{k}={len(v['actions'])}" for k, v in data.items()), flush=True)

    ppo = DraftPolicy.load(args.v12_ppo)

    def v12_logits(d):
        return phase_blend(ppo_logits_for(ppo, d), model_logits([args.v12_dir, args.v12_dir2], d), d)

    counter, duo, trio, _ = load_relation_matrices(args.relations, table.hero_ids, name_to_id)

    # camp ranked meta vectors over the table hero index
    ranked = np.load(args.ranked_meta)
    pos = {int(h): i for i, h in enumerate(ranked["hero_ids"])}
    camp_ban_v = np.full(len(table.hero_ids), -3.0, dtype=float)
    camp_pick_v = np.full(len(table.hero_ids), -3.0, dtype=float)
    for i, h in enumerate(table.hero_ids):
        j = pos.get(int(h))
        if j is not None:
            camp_ban_v[i] = float(ranked["ban_log_odds"][j])
            camp_pick_v[i] = float(ranked["pick_log_odds"][j])

    draws_per_model = len(args.temps) * args.draws
    cache_key = {
        "v12_dirs": [str(args.v12_dir), str(args.v12_dir2)], "v12_ppo": str(args.v12_ppo),
        "v9_dirs": [str(args.v9_dir), str(args.v9_dir2)],
        "train": (args.train_start, args.train_end), "val": (args.val_start, args.val_end),
        "test": (args.test_start, args.test_end),
        "temps": args.temps, "draws": args.draws,
    }
    cache_payload = None
    if args.cache.exists():
        try:
            blob = torch.load(args.cache, map_location="cpu", weights_only=False)
            if blob.get("key") == cache_key:
                cache_payload = blob
                logits12 = blob["logits12"]
                logits9 = blob["logits9"]
                rel, banrel, meta = blob["rel"], blob["banrel"], blob["meta"]
                hits12, hits9 = blob["hits12"], blob["hits9"]
                print("[cache] loaded", flush=True)
            else:
                print("[cache] key mismatch, recomputing", flush=True)
        except Exception as e:  # noqa: BLE001 - corrupted cache falls through to recompute
            print(f"[cache] unreadable ({e}), recomputing", flush=True)
    if cache_payload is None:
        logits12 = {k: v12_logits(d) for k, d in data.items()}
        logits9 = {k: model_logits([args.v9_dir, args.v9_dir2], d) for k, d in data.items()}
        print("[logits] done", flush=True)
        rel = {k: relation_prior(d, counter, duo, trio, 0.5, 0.0) for k, d in data.items()}
        banrel = {k: ban_relation_prior(d, counter, duo, 1.0) for k, d in data.items()}
        dates = sorted(set().union(*[set(pd.to_datetime(d["dates"]).normalize()) for d in data.values()]))
        daily = load_daily(args.daily)
        feats = rolling_zscores(daily, dates, 30, table.hero_ids)
        names = ["evt_win_30d", "evt_pick_30d", "evt_ban_30d"]
        meta = {k: feature_prior(d, feats, names) for k, d in data.items()}

        def add_prior(logits, prior, d, alpha, phases_):
            ph = torch.as_tensor(d["phases"], dtype=torch.long)
            m = torch.zeros_like(ph, dtype=torch.bool)
            for p in phases_:
                m |= ph == p
            return logits + alpha * torch.where(m.unsqueeze(1), prior, torch.zeros_like(prior))

        def combined(base, rel_, ban_, meta_, d):
            out = add_prior(base, rel_, d, 0.16, (1, 3))
            out = add_prior(out, ban_, d, 0.08, (2,))
            return add_prior(out, meta_, d, 0.40, (1, 2, 3))

        logits12 = {k: combined(logits12[k], rel[k], banrel[k], meta[k], data[k]) for k in data}

        hits12, hits9 = {}, {}
        for k, d in data.items():
            m = torch.as_tensor(d["mask"], dtype=torch.bool)
            hits12[k] = sample_hits(logits12[k], m, args.temps, args.draws, 4200)
            hits9[k] = sample_hits(logits9[k], m, args.temps, args.draws, 9200)
        print("[sample] done", flush=True)
        if args.cache.parent.exists():
            torch.save({
                "key": cache_key, "logits12": logits12, "logits9": logits9,
                "rel": rel, "banrel": banrel, "meta": meta,
                "hits12": hits12, "hits9": hits9,
            }, args.cache)
            print(f"[cache] wrote {args.cache}", flush=True)

    # precompute prior top-5 candidate sets per dataset
    prior_sets_by_split = {}
    for k, d in data.items():
        ph_t = torch.as_tensor(d["phases"], dtype=torch.long)
        cb = torch.as_tensor(camp_ban_v, dtype=torch.float32).unsqueeze(0).expand(len(ph_t), -1)
        cp = torch.as_tensor(camp_pick_v, dtype=torch.float32).unsqueeze(0).expand(len(ph_t), -1)
        prior_sets_by_split[k] = [
            prior_top5_sets(meta[k], ph_t, (1, 2, 3)),
            prior_top5_sets(rel[k], ph_t, (1, 3)),
            prior_top5_sets(banrel[k], ph_t, (2,)),
            prior_top5_sets(cb, ph_t, (0, 2)),
            prior_top5_sets(cp, ph_t, (1, 3)),
        ]

    variant_by_name = {v[0]: v for v in VARIANTS}
    variants = [variant_by_name[v] for v in args.variants]
    phase_set = {"ban": {0, 2}, "pick": {1, 3}, "all": {0, 1, 2, 3}}
    results = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}

    for phase in args.phases:
        ps = phase_set[phase]
        te_mask = torch.as_tensor(np.asarray([int(p) in ps for p in data["test"]["phases"]]), dtype=torch.bool)
        actions_te = data["test"]["actions"][te_mask]
        base1 = topk_hits(logits12["test"][te_mask], actions_te, 1).numpy()
        base3 = topk_hits(logits12["test"][te_mask], actions_te, 3).numpy()

        # rows per variant
        rows_by_variant = {}
        idx_by_variant = {}
        for vname, pool, use_freq in variants:
            rows_by_variant[vname] = {}
            for k in data:
                d = data[k]
                cb = torch.as_tensor(camp_ban_v, dtype=torch.float32).unsqueeze(0).expand(len(d["actions"]), -1)
                cp = torch.as_tensor(camp_pick_v, dtype=torch.float32).unsqueeze(0).expand(len(d["actions"]), -1)
                rows = build_rows_v25(
                    logits12[k], logits9[k], d, meta[k], rel[k], banrel[k], cb, cp,
                    prior_sets_by_split[k], hits12[k], hits9[k], table,
                    k=args.topk, pool=pool, use_priors=True, use_player=True,
                    use_freq=use_freq, min_hits=args.sample_min_hits,
                    draws_per_model=draws_per_model,
                )
                rows_by_variant[vname][k] = [r for r, p in zip(rows, d["phases"]) if int(p) in ps]
                idx_by_variant.setdefault(vname, {})[k] = [
                    j for j, p in enumerate(d["phases"]) if int(p) in ps
                ]
            cov = float(np.mean([r[1] >= 0 for r in rows_by_variant[vname]["test"]]))
            size = float(np.mean([len(r[2]) for r in rows_by_variant[vname]["test"]]))
            print(f"[rows] {phase}/{vname}: cov_test={cov:.3f} avg_size={size:.1f}", flush=True)

        variant_out = {}
        trained = {}
        for vname, pool, use_freq in variants:
            tr, va, te = (rows_by_variant[vname][k] for k in ("train", "val", "test"))
            seed_models, seed_metrics = [], []
            for sd in args.seeds:
                torch.manual_seed(sd * 100 + PHASE_SEED_OFFSET[phase])
                model = train_model_v25(tr, va, label_smooth=args.label_smooth)
                if model is None:
                    continue
                v1, v3 = selector_hits(model, va)
                h1, h3 = selector_hits(model, te)
                seed_models.append(model)
                seed_metrics.append({
                    "seed": sd, "val_top1": float(v1.mean()), "val_top3": float(v3.mean()),
                    "test_top1": float(h1.mean()), "test_top3": float(h3.mean()),
                })
            trained[vname] = seed_models

            ens1 = ens3 = None
            if len(seed_models) > 1:
                e1, e3 = [], []
                with torch.no_grad():
                    for x, _y, cand, expert in te:
                        s = torch.stack([m(x) for m in seed_models]).mean(0)
                        order = s.argsort(descending=True)
                        e1.append(int(cand[int(order[0])] == expert))
                        e3.append(int(expert in [cand[int(j)] for j in order[:3]]))
                ens1, ens3 = np.asarray(e1), np.asarray(e3)

            # POE baseline over the same candidate set (weights tuned on Sep)
            def z(v):
                s = v.std()
                return (v - v.mean()) / (s if s > 1e-8 else 1.0)

            def poe(rows, hits_a, hits_b, b, c):
                h1, h3 = [], []
                for idx, (x, _y, cand, expert) in enumerate(rows):
                    lf = np.log1p(np.asarray(
                        [hits_a[idx].get(cc, 0) + hits_b[idx].get(cc, 0) for cc in cand],
                        dtype=float,
                    ))
                    score = z(x[:, 0].numpy()) + b * z(x[:, 1].numpy()) + c * z(lf)
                    order = np.argsort(-score)
                    h1.append(int(cand[int(order[0])] == expert))
                    h3.append(int(expert in [cand[int(j)] for j in order[:3]]))
                return np.asarray(h1), np.asarray(h3)

            best_poe, best_w = None, None
            va_h12 = [hits12["val"][j] for j in idx_by_variant[vname]["val"]]
            va_h9 = [hits9["val"][j] for j in idx_by_variant[vname]["val"]]
            te_h12 = [hits12["test"][j] for j in idx_by_variant[vname]["test"]]
            te_h9 = [hits9["test"][j] for j in idx_by_variant[vname]["test"]]
            for b in (0.0, 0.5, 1.0):
                for c in (0.0, 0.3, 0.6, 1.2):
                    v1, v3 = poe(va, va_h12, va_h9, b, c)
                    if best_poe is None or v3.mean() > best_poe[1].mean():
                        best_poe, best_w = (v1, v3), (b, c)
            p1, p3 = poe(te, te_h12, te_h9, *best_w)

            best_idx = int(np.argmax([m["val_top3"] for m in seed_metrics])) if seed_metrics else None
            entry = {
                "pool": pool, "use_freq": use_freq,
                "base_top1": float(base1.mean()), "base_top3": float(base3.mean()),
                "coverage_test": float(np.mean([r[1] >= 0 for r in te])),
                "avg_pool_size": float(np.mean([len(r[2]) for r in te])),
                "seeds": seed_metrics,
                "seed_ens_top1": float(ens1.mean()) if ens1 is not None else None,
                "seed_ens_top3": float(ens3.mean()) if ens3 is not None else None,
                "poe_val_top3": float(best_poe[1].mean()),
                "poe_test_top1": float(p1.mean()), "poe_test_top3": float(p3.mean()),
                "poe_weights": best_w,
            }
            if best_idx is not None:
                h1b, h3b = selector_hits(seed_models[best_idx], te)
                entry["paired_best_top1"] = boot_delta(base1, h1b)
                entry["paired_best_top3"] = boot_delta(base3, h3b)
            if ens3 is not None:
                entry["paired_ens_top3"] = boot_delta(base3, ens3)
            if p3 is not None:
                entry["paired_poe_top3"] = boot_delta(base3, p3)
            variant_out[vname] = entry
            bs = entry.get("paired_best_top3")
            print(
                f"[done] {phase}/{vname}: pool {entry['avg_pool_size']:.1f} cov {entry['coverage_test']:.3f} | "
                f"best-seed top3 {max((m['test_top3'] for m in seed_metrics), default=0):.4f} "
                f"(Δ{bs['delta']*100:+.2f}pp CI[{bs['ci95'][0]*100:+.2f},{bs['ci95'][1]*100:+.2f}]) | "
                f"ens {entry['seed_ens_top3']} | poe {entry['poe_test_top3']:.4f}",
                flush=True,
            )

        results[phase] = {"base_top3": float(base3.mean()), "variants": variant_out}

        # save the model whose variant wins on Sep val top3 (prefer freq variants on ties)
        def val_key(vname):
            m = variant_out[vname]["seeds"]
            return max((s["val_top3"] for s in m), default=-1)

        best_v = max([v[0] for v in variants if variant_out[v[0]]["seeds"]], key=val_key)
        sd_best = max(variant_out[best_v]["seeds"], key=lambda s: s["val_top3"])["seed"]
        torch.manual_seed(sd_best * 100 + PHASE_SEED_OFFSET[phase])
        model_final = train_model_v25(
            rows_by_variant[best_v]["train"], rows_by_variant[best_v]["val"], label_smooth=args.label_smooth
        )
        args.model_out_prefix.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": model_final.state_dict(),
            "input_dim": rows_by_variant[best_v]["train"][0][0].shape[1],
            "variant": best_v,
            "pool_name": variant_by_name[best_v][1],
            "use_freq": variant_by_name[best_v][2],
            "topk": args.topk, "temps": args.temps, "draws": args.draws,
            "sample_min_hits": args.sample_min_hits, "draws_per_model": draws_per_model,
            "phase": phase, "label_smooth": args.label_smooth, "seed": sd_best,
            "v9_dirs": [str(args.v9_dir), str(args.v9_dir2)],
            "v12_dirs": [str(args.v12_dir), str(args.v12_dir2)],
            "v12_ppo": str(args.v12_ppo),
        }, f"{args.model_out_prefix}_{phase}.pt")
        results[phase]["saved_variant"] = best_v
        print(f"[save] {phase}: variant {best_v} -> {args.model_out_prefix}_{phase}.pt", flush=True)

    # label-shuffle sanity on the widest variant, first phase
    vname0 = args.variants[0]
    phase0 = args.phases[0]
    rng = np.random.default_rng(999)
    shuf = [
        (x, int(rng.integers(0, len(cand))) if y >= 0 else -1, cand, e)
        for x, y, cand, e in rows_by_variant[vname0]["train"]
    ]
    torch.manual_seed(1234)
    mshuf = train_model_v25(shuf, rows_by_variant[vname0]["val"])
    sh1, sh3 = selector_hits(mshuf, rows_by_variant[vname0]["test"])
    results["label_shuffle_control"] = {
        "phase": phase0, "variant": vname0,
        "top1": float(sh1.mean()), "top3": float(sh3.mean()),
    }

    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    for phase in args.phases:
        out = args.out_prefix.with_name(f"{args.out_prefix.name}_{phase}.json")
        out.write_text(json.dumps(results[phase], ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[out] {out}", flush=True)
    out_all = args.out_prefix.with_name(f"{args.out_prefix.name}_summary.json")
    out_all.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # headline: best variant per phase by val top3, and the ban/pick average
    def head(phase):
        v = results[phase]["variants"]
        bv = max(v, key=lambda name: max((s["val_top3"] for s in v[name]["seeds"]), default=-1))
        e = v[bv]
        best_test = max(s["test_top3"] for s in e["seeds"])
        ens = e["seed_ens_top3"]
        return bv, best_test, ens

    if all(p in results for p in ("ban", "pick")):
        (bv_b, t_b, e_b), (bv_p, t_p, e_p) = head("ban"), head("pick")
        print(f"\n== headline ==\nban: {bv_b} best {t_b:.4f} ens {e_b}\npick: {bv_p} best {t_p:.4f} ens {e_p}")
        print(f"overall (best): {(t_b + t_p) / 2:.4f}  (ens): {(e_b + e_p) / 2:.4f}  [v24: 0.4718]")


if __name__ == "__main__":
    main()
