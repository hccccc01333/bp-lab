"""Selector v27: rankers designed for wide candidate pools (2026-10 holdout).

v25 closed the candidate-generation line with a controlled ablation: growing the
pool from 6.3 to 27.1 candidates raised oracle coverage 62.8% -> 90.7% but LOWERED
Top-3 (50.4% -> 48.8%).  The ranker was held fixed (a 32-unit pointwise MLP trained
on 2,300 decisions), so that experiment cannot distinguish "the pool is wrong" from
"the ranker cannot exploit a pool that large".

This script holds the protocol fixed and swaps the ranker:

- ``mlp``   : control -- same pointwise MLP, but with a masked listwise loss.  The
              v25 trainer never masked padding, so padded slots silently took
              probability mass out of the softmax (more slots = more dilution).
- ``attn``  : candidate self-attention ranker -- candidates see each other, which
              is what a "pick A or B" decision actually is.
- ``lgbm``  : LightGBM LambdaRank on the identical candidate table.

Protocol is identical to v25 (train Aug / val Sep / test Oct, 5-ban games only) so
every number is directly comparable to the published 47.85% overall Top-3.  The
frozen deployment ensemble (runs/selector_v25_ens_*.pt, pool="base",
use_freq=False) is re-scored on the exact same rows, giving a paired reference
instead of a recalled one.

Usage
-----
    python scripts/evaluate_selector_v27.py --models mlp attn --pools base wide full
    python scripts/evaluate_selector_v27.py --dry-run          # pool diagnostics only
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
from evaluate_candidate_fusion import ListwiseSelector, topk_hits, zscore  # noqa: E402
from evaluate_oct_holdout import build_table, load_data  # noqa: E402
from evaluate_selector_v25 import (  # noqa: E402
    PHASE_SEED_OFFSET,
    build_rows_v25,
    prior_top5_sets,
)
import train_bc_seq as seq  # noqa: E402

PHASE_SET = {"ban": {0, 2}, "pick": {1, 3}}
PHASE_NAMES = {0: "ban1", 1: "pick1", 2: "ban2", 3: "pick2"}
POOL_K = {"base": 5, "wide": 15, "full": 15}


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_splits(args):
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2024-10-01")].copy()
    leagues = pd.read_parquet(LEAGUES_PARQUET)
    if "league_name" in leagues.columns:
        games = games.merge(leagues[["league_id", "league_name"]], on="league_id", how="left")
    games = games.sort_values(["match_id", "game_no"])
    splits = {
        name: games[(games["date"] >= lo) & (games["date"] < hi)].copy()
        for name, lo, hi in (
            ("train", args.train_start, args.train_end),
            ("val", args.val_start, args.val_end),
            ("test", args.test_start, args.test_end),
        )
    }
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(
        int(h)
        for h in json.loads(
            Path("data/models/feature_spec_full.json").read_text(encoding="utf-8")
        )["hero_ids"]
    )
    table = build_table(games, args.test_start, 42, heroes, hero_ids, args.meta)
    lineups_map, player_vocab, player_pool, form_map = seq.build_player_context(
        args.raw_games, table, "2026-07-01"
    )
    patch_desc = seq.load_patch_descriptors(args.patch_descriptors)
    data = {
        k: load_data(
            v, table, 20, lineups_map, player_vocab, player_pool, form_map,
            patch_descriptors=patch_desc,
        )[0]
        for k, v in splits.items()
    }
    print("[data] " + " ".join(f"{k}={len(v['actions'])}" for k, v in data.items()), flush=True)
    return data, table


def camp_vectors(args, table):
    ranked = np.load(args.ranked_meta)
    pos = {int(h): i for i, h in enumerate(ranked["hero_ids"])}
    ban = np.full(len(table.hero_ids), -3.0, dtype=float)
    pick = np.full(len(table.hero_ids), -3.0, dtype=float)
    for i, h in enumerate(table.hero_ids):
        j = pos.get(int(h))
        if j is not None:
            ban[i] = float(ranked["ban_log_odds"][j])
            pick[i] = float(ranked["pick_log_odds"][j])
    return ban, pick


def build_rows_for_pool(pool, data, table, cache, camp_ban, camp_pick, args):
    """Rows per split for one candidate pool, restricted to ban+pick phases."""
    logits12, logits9 = cache["logits12"], cache["logits9"]
    meta, rel, banrel = cache["meta"], cache["rel"], cache["banrel"]
    hits12, hits9 = cache["hits12"], cache["hits9"]
    out = {}
    for k, d in data.items():
        n = len(d["actions"])
        cb = torch.as_tensor(camp_ban, dtype=torch.float32).unsqueeze(0).expand(n, -1)
        cp = torch.as_tensor(camp_pick, dtype=torch.float32).unsqueeze(0).expand(n, -1)
        ph_t = torch.as_tensor(d["phases"], dtype=torch.long)
        prior_sets = [
            prior_top5_sets(meta[k], ph_t, (1, 2, 3)),
            prior_top5_sets(rel[k], ph_t, (1, 3)),
            prior_top5_sets(banrel[k], ph_t, (2,)),
            prior_top5_sets(cb, ph_t, (0, 2)),
            prior_top5_sets(cp, ph_t, (1, 3)),
        ]
        rows = build_rows_v25(
            logits12[k], logits9[k], d, meta[k], rel[k], banrel[k], cb, cp,
            prior_sets, hits12[k], hits9[k], table,
            k=POOL_K[pool], pool=pool, use_priors=True, use_player=True,
            use_freq=False, min_hits=args.sample_min_hits, draws_per_model=64,
        )
        keep = [j for j, p in enumerate(d["phases"]) if int(p) in (0, 1, 2, 3)]
        out[k] = [
            {"x": rows[i][0], "label": rows[i][1], "cand": rows[i][2],
             "expert": rows[i][3], "di": i, "ph": int(d["phases"][i])}
            for i in keep
        ]
    return out


# --------------------------------------------------------------------------- #
# models
# --------------------------------------------------------------------------- #
class MaskedMLP(torch.nn.Module):
    """v25's selector with the padding mass bug fixed."""

    def __init__(self, d_in: int, hidden: int = 32, dropout: float = 0.15):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(d_in, hidden), torch.nn.ReLU(),
            torch.nn.Dropout(dropout), torch.nn.Linear(hidden, 1),
        )

    def forward(self, x, pad=None):
        s = self.net(x).squeeze(-1)
        return s.masked_fill(pad, -1e9) if pad is not None else s


class SetAttentionRanker(torch.nn.Module):
    """Each candidate attends to the others before being scored."""

    def __init__(self, d_in: int, d_model: int = 48, heads: int = 4,
                 layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.embed = torch.nn.Sequential(
            torch.nn.Linear(d_in, d_model), torch.nn.GELU(), torch.nn.Dropout(dropout)
        )
        layer = torch.nn.TransformerEncoderLayer(
            d_model, heads, dim_feedforward=96, dropout=dropout,
            batch_first=True, norm_first=True, activation="gelu",
        )
        self.encoder = torch.nn.TransformerEncoder(layer, layers)
        self.head = torch.nn.Sequential(
            torch.nn.Linear(d_model, 32), torch.nn.GELU(),
            torch.nn.Dropout(dropout), torch.nn.Linear(32, 1),
        )

    def forward(self, x, pad=None):
        h = self.encoder(self.embed(x), src_key_padding_mask=pad)
        s = self.head(h).squeeze(-1)
        return s.masked_fill(pad, -1e9) if pad is not None else s


def pack(rows):
    n = len(rows)
    length = max(len(r["x"]) for r in rows)
    d = rows[0]["x"].shape[1]
    x = torch.zeros((n, length, d), dtype=torch.float32)
    y = torch.full((n,), -1, dtype=torch.long)
    lens = torch.zeros(n, dtype=torch.long)
    for i, r in enumerate(rows):
        xi, yi = r["x"], r["label"]
        x[i, : len(xi)] = xi
        y[i] = yi
        lens[i] = len(xi)
    pad = torch.arange(length)[None, :] >= lens[:, None]
    return x, y, pad


def listwise_loss(scores, y, pad, smooth: float = 0.0):
    logp = F.log_softmax(scores.masked_fill(pad, -1e9), dim=-1)
    nll = -logp.gather(1, y.clamp_min(0).unsqueeze(1)).squeeze(1)
    if smooth > 0:
        nll = (1.0 - smooth) * nll + smooth * -logp.mean(dim=-1)
    return nll[y >= 0].mean()


def fit_torch(model, train_rows, val_rows, args, batch_size: int = 2048):
    """Full-batch for small tables, mini-batch once the window gets large.

    The original protocol trained on 2,300 rows full-batch.  With a tournament
    window (24k rows) a single epoch over the whole table becomes ~10x slower per
    epoch, so past ``batch_size`` rows we switch to mini-batches with more steps.
    """
    x, y, pad = pack(train_rows)
    vx, vy, vpad = pack(val_rows) if val_rows else (None, None, None)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    n = x.shape[0]
    mini = n > batch_size
    if mini:
        n_batches = max(1, int(np.ceil(n / batch_size)))
        epochs = max(args.epochs // n_batches, 12)
    else:
        n_batches = 1
        epochs = args.epochs
    gen = torch.Generator().manual_seed(0)
    best = (float("inf"), None)
    stale = 0
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(n, generator=gen) if mini else torch.arange(n)
        for b in range(n_batches):
            if mini:
                idx = order[b * batch_size:(b + 1) * batch_size]
                if idx.numel() == 0:
                    continue
                xb, yb, pb = x[idx], y[idx], pad[idx]
            else:
                xb, yb, pb = x, y, pad
            opt.zero_grad()
            loss = listwise_loss(model(xb, pb), yb, pb, args.label_smooth)
            loss.backward()
            opt.step()
        if vx is not None and epoch % 5 == 0:
            model.eval()
            with torch.no_grad():
                vl = float(listwise_loss(model(vx, vpad), vy, vpad, args.label_smooth))
            if vl < best[0]:
                best, stale = (vl, copy.deepcopy(model.state_dict())), 0
            else:
                stale += 5
                if stale >= args.patience:
                    break
    if best[1] is not None:
        model.load_state_dict(best[1])
    model.eval()
    return model


def fit_lgbm(train_rows, val_rows, seed: int, args):
    import lightgbm as lgb

    def flat(rows):
        xs, ys, groups = [], [], []
        for r in rows:
            if r["label"] < 0:
                continue
            x = r["x"].numpy()
            rel = np.zeros(len(x), dtype=np.int8)
            rel[r["label"]] = 1
            xs.append(x)
            ys.append(rel)
            groups.append(len(x))
        return np.vstack(xs), np.concatenate(ys), groups

    X, y, g = flat(train_rows)
    model = lgb.LGBMRanker(
        objective="lambdarank", n_estimators=args.lgb_estimators,
        learning_rate=0.05, num_leaves=15, min_child_samples=30,
        subsample=0.9, subsample_freq=1, colsample_bytree=0.8,
        reg_lambda=1.0, random_state=seed, verbose=-1,
    )
    callbacks = []
    if val_rows:
        Xv, yv, gv = flat(val_rows)
        callbacks = [lgb.early_stopping(50, verbose=False)]
        model.fit(X, y, group=g, eval_set=[(Xv, yv)], eval_group=[gv],
                  eval_at=[1, 3], callbacks=callbacks)
    else:
        model.fit(X, y, group=g)
    return model


def split_packed(scores: np.ndarray, rows):
    lens = [len(r["x"]) for r in rows]
    out, ofs = [], 0
    for length in lens:
        out.append(scores[ofs, :length])
        ofs += 1
    return out


def score_rows(kind, model, rows):
    """Per-row candidate scores as a list of 1-D arrays (batched)."""
    if not rows:
        return []
    if kind == "lgbm":
        return _lgbm_stack(model, rows)
    x, _y, pad = pack(rows)
    with torch.no_grad():
        s = model(x, pad).numpy()
    return split_packed(s, rows)


def _lgbm_stack(model, rows):
    """Predict in one shot, then re-split by candidate count."""
    lens = [len(r["x"]) for r in rows]
    X = np.vstack([r["x"].numpy() for r in rows])
    pred = np.asarray(model.predict(X), dtype=np.float64)
    out, ofs = [], 0
    for length in lens:
        out.append(pred[ofs: ofs + length])
        ofs += length
    return out


def rank_metrics(rows, scores):
    h1, h3 = [], []
    for r, s in zip(rows, scores):
        order = np.argsort(-s)
        cand, expert = r["cand"], r["expert"]
        h1.append(int(cand[int(order[0])] == expert))
        h3.append(int(expert in [cand[int(j)] for j in order[:3]]))
    return np.asarray(h1), np.asarray(h3)


def boot_ci(hits, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    b = np.asarray([hits[rng.integers(0, len(hits), len(hits))].mean() for _ in range(n_boot)])
    return [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def paired_delta(base, after, seed=0):
    diff = after.astype(float) - base.astype(float)
    rng = np.random.default_rng(seed)
    boots = np.asarray([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)])
    return {"delta": float(diff.mean()),
            "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]}


# --------------------------------------------------------------------------- #
# shared helpers (candidate-feature surgery + frozen-reference scoring)
# --------------------------------------------------------------------------- #
N_PLAYER_DIMS = 20


def drop_player(rows, n_comp: int = 6):
    """Remove the 20 player-pool columns, keeping trailing composition columns."""
    out = []
    for r in rows:
        x = r["x"]
        n = x.shape[1]
        keep = [torch.arange(0, n - n_comp - N_PLAYER_DIMS)]
        if n_comp:
            keep.append(torch.arange(n - n_comp, n))
        r = dict(r)
        r["x"] = x[:, torch.cat(keep)]
        out.append(r)
    return out


def load_ref_features(path: Path):
    """Load a frozen v24/v25 selector (ListwiseSelector keys "net.*")."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    d_ref = int(blob["input_dim"])
    models = []
    for sd in blob["state_dicts"]:
        stripped = {k[len("net."):]: v for k, v in sd.items() if k.startswith("net.")} or dict(sd)
        m = MaskedMLP(d_ref)
        m.net.load_state_dict(stripped)
        m.eval()
        models.append(m)
    return models, d_ref


def score_ref(models, rows, d_ref: int):
    """Score rows with the frozen ensemble on its own (prefixed) feature layout."""
    x, _y, pad = pack(rows)
    with torch.no_grad():
        s = torch.stack([m(x[:, :, :d_ref], pad) for m in models]).mean(0).numpy()
    return split_packed(s, rows)


# --------------------------------------------------------------------------- #
# hard negatives
# --------------------------------------------------------------------------- #
def hn_filter(rows, logits_a, logits_b, keep_rank: int):
    """Drop training candidates both base models rank far down; keep the expert."""
    if keep_rank <= 0:
        return rows
    order_a = logits_a.argsort(dim=-1, descending=True)
    order_b = logits_b.argsort(dim=-1, descending=True)
    H = logits_a.shape[1]
    rank_a = torch.empty_like(order_a)
    rank_b = torch.empty_like(order_b)
    rank_a.scatter_(1, order_a, torch.arange(H).expand_as(order_a))
    rank_b.scatter_(1, order_b, torch.arange(H).expand_as(order_b))
    kept = []
    for r in rows:
        if r["label"] < 0:
            kept.append(r)
            continue
        di, cand = r["di"], r["cand"]
        keep = [
            j for j, c in enumerate(cand)
            if j == r["label"] or min(int(rank_a[di, c]), int(rank_b[di, c])) <= keep_rank
        ]
        if len(keep) == len(cand):
            kept.append(r)
            continue
        kept.append({
            "x": r["x"][keep],
            "label": keep.index(r["label"]),
            "cand": [cand[j] for j in keep],
            "expert": r["expert"], "di": di, "ph": r["ph"],
        })
    return kept


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path("runs/selector_v25_cache.pt"))
    ap.add_argument("--v25-ban", type=Path, default=Path("runs/selector_v25_ens_ban.pt"))
    ap.add_argument("--v25-pick", type=Path, default=Path("runs/selector_v25_ens_pick.pt"))
    ap.add_argument("--meta", type=Path, default=Path("runs/agent_kpl_v12_patch/hero_meta.npz"))
    ap.add_argument("--patch-descriptors", type=Path,
                    default=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"))
    ap.add_argument("--ranked-meta", type=Path, default=Path("data/processed/camp_ranked_meta.npz"))
    ap.add_argument("--raw-games", type=Path,
                    default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    ap.add_argument("--train-start", default="2026-08-01")
    ap.add_argument("--train-end", default="2026-09-01")
    ap.add_argument("--val-start", default="2026-09-01")
    ap.add_argument("--val-end", default="2026-10-01")
    ap.add_argument("--test-start", default="2026-10-01")
    ap.add_argument("--test-end", default="2026-11-01")
    ap.add_argument("--pools", nargs="+", default=["base", "wide", "full"],
                    choices=["base", "wide", "full"])
    ap.add_argument("--models", nargs="+", default=["mlp", "attn", "lgbm"],
                    choices=["mlp", "attn", "lgbm"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46, 47, 48, 49])
    ap.add_argument("--epochs", type=int, default=260)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--lgb-estimators", type=int, default=400)
    ap.add_argument("--hn-rank", type=int, default=0,
                    help="hard-negative filter: drop candidates whose best base rank > N (0=off)")
    ap.add_argument("--sample-min-hits", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true", help="pool diagnostics only")
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"),
                    help="cache the built candidate tables between reruns")
    ap.add_argument("--out", type=Path, default=Path("reports/selector_v27.json"))
    args = ap.parse_args()

    torch.set_num_threads(4)
    data, table = load_splits(args)
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    camp_ban, camp_pick = camp_vectors(args, table)

    report = {
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "protocol": {
            "train": f"{args.train_start}..{args.train_end}",
            "val": f"{args.val_start}..{args.val_end}",
            "test": f"{args.test_start}..{args.test_end}",
        },
        "phases": {},
    }

    # ---- candidate tables, built once per pool ---------------------------
    rows_all = {}
    # the rows embed role one-hots and role-composition counts, so the cache key
    # has to follow the hero role table -- otherwise a role edit silently keeps
    # serving rows built with the old roles.
    role_sig = float(torch.as_tensor(table.role_onehot, dtype=torch.float64).sum().item())
    rows_key = {
        "cache": str(args.cache), "pools": list(args.pools),
        "splits": (args.train_start, args.train_end, args.val_start,
                   args.val_end, args.test_start, args.test_end),
        "min_hits": args.sample_min_hits, "role_sig": role_sig,
    }
    if args.rows_cache.exists():
        try:
            blob = torch.load(args.rows_cache, map_location="cpu", weights_only=False)
            if blob.get("key") == rows_key and set(blob.get("rows", {})) >= set(args.pools):
                rows_all = blob["rows"]
                print(f"[rows-cache] loaded {args.rows_cache}", flush=True)
        except Exception as exc:  # noqa: BLE001 - stale cache just rebuilds
            print(f"[rows-cache] unusable ({exc}), rebuilding", flush=True)
    if not rows_all:
        for pool in args.pools:
            rows_all[pool] = build_rows_for_pool(
                pool, data, table, cache, camp_ban, camp_pick, args
            )
            print(f"[rows] {pool} built", flush=True)
        if args.rows_cache.parent.exists():
            torch.save({"key": rows_key, "rows": rows_all}, args.rows_cache)
            print(f"[rows-cache] wrote {args.rows_cache}", flush=True)

    for phase, ps in PHASE_SET.items():
        te_mask = torch.as_tensor([int(p) in ps for p in data["test"]["phases"]], dtype=torch.bool)
        actions_te = data["test"]["actions"][te_mask]
        base1 = topk_hits(cache["logits12"]["test"][te_mask], actions_te, 1).numpy()
        base3 = topk_hits(cache["logits12"]["test"][te_mask], actions_te, 3).numpy()
        pref = torch.load(args.v25_ban if phase == "ban" else args.v25_pick,
                          map_location="cpu", weights_only=False)
        report["phases"][phase] = {
            "n_test": int(te_mask.sum().item()),
            "base_top1": float(base1.mean()), "base_top3": float(base3.mean()),
            "pools": {},
        }
        print(f"\n== {phase} (n={int(te_mask.sum())}) | v12 base top1 {base1.mean():.4f} "
              f"top3 {base3.mean():.4f}", flush=True)

        for pool in args.pools:
            rows_by_split = rows_all[pool]
            tr = [r for r in rows_by_split["train"] if r["ph"] in ps]
            va = [r for r in rows_by_split["val"] if r["ph"] in ps]
            te = [r for r in rows_by_split["test"] if r["ph"] in ps]
            coverage = float(np.mean([r["label"] >= 0 for r in te]))
            avg_size = float(np.mean([len(r["x"]) for r in te]))
            # align base hits to the pool's test rows (same order -> same decisions)
            pool_base1 = topk_hits(cache["logits12"]["test"][te_mask], actions_te, 1).numpy()

            entry = {
                "coverage": coverage, "avg_pool_size": avg_size,
                "n_test": len(te), "oracle_top3": coverage,
            }
            print(f"  [{pool}] size {avg_size:.1f} coverage {coverage:.3f}", flush=True)

            # ---- frozen v25 reference on the same rows --------------------
            ref_models = []
            for sd in pref["state_dicts"]:
                m = ListwiseSelector(pref["input_dim"])
                m.load_state_dict(sd)
                m.eval()
                ref_models.append(m)
            ref_sc = []
            xr, _yr, _padr = pack(te)
            with torch.no_grad():
                ref_sc = split_packed(
                    torch.stack([m(xr) for m in ref_models]).mean(0).numpy(), te
                )
            ref1, ref3 = rank_metrics(te, ref_sc)
            entry["ref_v25"] = {
                "top1": float(ref1.mean()), "top3": float(ref3.mean()),
                "capture_top3": float(ref3.mean() / coverage) if coverage else None,
                "paired_top3_vs_base": paired_delta(pool_base1, ref3),
            }

            if args.dry_run:
                report["phases"][phase]["pools"][pool] = entry
                continue

            # ---- train each model family --------------------------------
            tr_f = hn_filter(tr, cache["logits12"]["train"], cache["logits9"]["train"], args.hn_rank)
            va_f = hn_filter(va, cache["logits12"]["val"], cache["logits9"]["val"], args.hn_rank)
            d_in = tr_f[0]["x"].shape[1]
            families = {}
            for fam in args.models:
                per_seed, ens_sc = [], []
                seed_scores = []
                for sd in args.seeds:
                    torch.manual_seed(sd * 100 + PHASE_SEED_OFFSET[phase])
                    np.random.seed(sd)
                    if fam == "mlp":
                        model = MaskedMLP(d_in)
                        model = fit_torch(model, tr_f, va_f, args)
                        kind = "torch"
                    elif fam == "attn":
                        model = SetAttentionRanker(d_in)
                        model = fit_torch(model, tr_f, va_f, args)
                        kind = "torch"
                    else:
                        model = fit_lgbm(tr_f, va_f, sd, args)
                        kind = "lgbm"
                    sc_va = score_rows(kind, model, va)
                    sc_te = score_rows(kind, model, te)
                    _, v3 = rank_metrics(va, sc_va)
                    h1, h3 = rank_metrics(te, sc_te)
                    per_seed.append({"seed": sd, "val_top3": float(v3.mean()),
                                     "test_top1": float(h1.mean()),
                                     "test_top3": float(h3.mean())})
                    seed_scores.append([np.asarray(a, dtype=np.float64) for a in sc_te])
                    print(f"    {fam} seed {sd}: val {v3.mean():.4f} test3 {h3.mean():.4f} "
                          f"test1 {h1.mean():.4f}", flush=True)

                # score-mean ensemble
                ens_mean = [np.mean([s[i] for s in seed_scores], axis=0) for i in range(len(te))]
                e1, e3 = rank_metrics(te, ens_mean)
                # probability-mean ensemble (temperature-free calibration test)
                ens_prob = []
                for i in range(len(te)):
                    probs = []
                    for s in seed_scores:
                        v = s[i]
                        p = np.exp(v - v.max())
                        probs.append(p / p.sum())
                    ens_prob.append(np.mean(probs, axis=0))
                p1, p3 = rank_metrics(te, ens_prob)
                best = max(per_seed, key=lambda m: m["val_top3"]) if per_seed else None
                families[fam] = {
                    "per_seed": per_seed,
                    "ens_top1": float(e1.mean()), "ens_top3": float(e3.mean()),
                    "ens_capture_top3": float(e3.mean() / coverage) if coverage else None,
                    "probens_top1": float(p1.mean()), "probens_top3": float(p3.mean()),
                    "paired_ens_top3_vs_ref": paired_delta(ref3, e3),
                    "paired_ens_top3_vs_base": paired_delta(pool_base1, e3),
                    "best_by_val": best,
                }
                print(f"    {fam} ENS: top1 {e1.mean():.4f} top3 {e3.mean():.4f} "
                      f"(capture {e3.mean() / coverage:.3f}) | prob-ens {p3.mean():.4f}", flush=True)
            entry["models"] = families
            entry["ref_v25"]["paired_ens_top3_vs_ref"] = None
            report["phases"][phase]["pools"][pool] = entry

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[out] {args.out}", flush=True)

    # ---- headline ---------------------------------------------------------
    print("\n== headline (Top-3, 2026-10 holdout) ==")
    for phase in report["phases"]:
        ph = report["phases"][phase]
        for pool, e in ph["pools"].items():
            line = [f"{phase:4s} {pool:5s} cov {e['coverage']:.3f}",
                    f"ref_v25 {e['ref_v25']['top3']:.4f}"]
            for fam, r in e.get("models", {}).items():
                line.append(f"{fam} {r['ens_top3']:.4f}")
            print("  " + " | ".join(line))
    overall = {}
    for fam in args.models:
        vals = [report["phases"][p]["pools"][pl].get("models", {}).get(fam, {}).get("ens_top3")
                for p in ("ban", "pick") for pl in args.pools]
        vals = [v for v in vals if v is not None]
        if vals:
            overall[fam] = float(np.mean(vals))
    print(json.dumps(overall, indent=2))


if __name__ == "__main__":
    main()
