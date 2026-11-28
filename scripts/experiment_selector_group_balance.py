"""Selector-architecture replication of the GroupBalance finding.

Implementation of docs/selector_group_balance_protocol.md (pre-registered
2026-11-20).  Uses the frozen LOTO base-logit/candidate cache and the deployed
v29np feature surgery; only the training objective changes between arms.
Metrics are candidate-pool Top-3 agreement with the coach, NOT win rate.

Usage:
    .venv_llm\\Scripts\\python.exe -I scripts/experiment_selector_group_balance.py \
        --protocol both --seeds 42 43 --steps 250
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_selector_v25 as v25  # noqa: E402
import evaluate_selector_v27 as v27  # noqa: E402
import evaluate_selector_v28 as v28  # noqa: E402
from evaluate_oct_holdout import build_table, load_data  # noqa: E402
from experiment_loto_selector import (  # noqa: E402
    CACHE, LOTO_END, LOTO_START, PHASES, ROWS, TOURNAMENTS,
)
from experiment_loto_selector import cluster_boot_delta, subset_data  # noqa: E402
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, REPORTS_DIR  # noqa: E402

CUTOFFS = ["2025-09-01", "2026-01-01", "2026-04-01", "2026-06-01", "2026-08-01"]
LOTO_IDS = [lid for lid, _ in TOURNAMENTS]
NAME_OF = dict(TOURNAMENTS)
ARMS = ("ERM", "GroupBalance")
PHASE_OFFSET = {"ban": 0, "pick": 1}
EMPTY_RAW = ROOT / "data/processed/_empty_prematch.jsonl"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_all(args):
    if not EMPTY_RAW.exists():
        EMPTY_RAW.write_text("", encoding="utf-8")
    games_all = pd.read_parquet(GAMES_PARQUET)
    games_all = games_all[(games_all["ban_count"] == 5) & (games_all["date"] >= "2024-10-01")].copy()
    games_all = games_all.sort_values(["match_id", "game_no"]).reset_index(drop=True)
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(
        (ROOT / "data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    table = build_table(games_all, "2026-10-01", 42, heroes, hero_ids, args.meta)
    lineups, vocab, pool, form = v25.seq.build_player_context(EMPTY_RAW, table, "2026-07-01")
    patch_desc = v25.seq.load_patch_descriptors(args.patch_descriptors)
    pool_games = games_all[(games_all["date"] >= LOTO_START) & (games_all["date"] < LOTO_END)].copy()
    data, _ = load_data(pool_games, table, 20, lineups, vocab, pool, form, patch_descriptors=patch_desc)

    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    blob = torch.load(args.rows, map_location="cpu", weights_only=False)
    league_of = np.asarray(blob["league_of"], dtype=object)
    if len(data["actions"]) != len(league_of):
        raise SystemExit("row cache / data length mismatch -- rebuild cache")
    keep = np.isin(league_of, LOTO_IDS)
    idx = np.flatnonzero(keep)
    local_of = {int(g): int(i) for i, g in enumerate(idx)}
    data_local = subset_data(data, idx)
    league_local = league_of[idx]
    series_local = [str(s) for s in data_local["series_ids"]]
    dates_local = pd.to_datetime(pd.Series(data_local["dates"])).to_numpy()

    # alternative robustness units (prereg 2026-11-20, gap 3)
    cal = np.load(ROOT / "data/processed/patch_calendar.npz", allow_pickle=True)
    patch_days = np.asarray([str(x)[:10] for x in cal["dates"]])
    patch_ids = np.asarray(cal["patch_id"])
    bo_map = dict(zip(games_all["match_id"].astype(str), games_all["bo"].astype(int)))
    day_str = np.asarray([str(x)[:10] for x in dates_local])
    patch_local = np.asarray([int(patch_ids[max(0, int(np.searchsorted(patch_days, d)) - 1)])
                              for d in day_str])
    bo_local = np.asarray([int(bo_map.get(str(s), 0)) for s in data_local["series_ids"]])

    rows_by_phase = {}
    for phase in ("ban", "pick"):
        raw = [dict(r) for r in blob["rows"]["wide"]
               if int(r["di"]) in local_of and int(r["ph"]) in PHASES[phase]]
        for r in raw:
            r["di"] = local_of[int(r["di"])]
        rows = v28.append_composition(raw, data_local, table)
        rows = v27.drop_player(rows, 6)
        rows_by_phase[phase] = rows
        print(f"[data] {phase} rows={len(rows)} dim={rows[0]['x'].shape[1]}", flush=True)
    return (rows_by_phase, league_local, series_local, dates_local, table,
            len(idx), int((~keep).sum()), patch_local, bo_local)


def make_groups(league: np.ndarray, patch: np.ndarray, bo: np.ndarray, mode: str) -> np.ndarray:
    if mode == "tournament":
        return league
    if mode == "patch":
        return np.asarray([f"p{int(p)}" for p in patch])
    if mode == "tournament_patch":
        return np.asarray([f"{lid}|p{int(p)}" for lid, p in zip(league, patch)])
    if mode == "bo":
        return np.asarray([f"BO{int(b)}" for b in bo])
    if mode == "tournament_bo":
        return np.asarray([f"{lid}|BO{int(b)}" for lid, b in zip(league, bo)])
    raise ValueError(mode)


def fold_indices(protocol: str, key: str, series: list[str], league: np.ndarray, dates):
    sid = np.asarray(series)
    if protocol == "R":
        cutoff = pd.Timestamp(key)
        frame = pd.DataFrame({"sid": sid, "date": dates, "league": league})
        # train/val series must be strictly earlier than the cutoff
        first = frame.loc[frame["date"] < cutoff].groupby("sid")["date"].min().sort_values()
        if len(first) < 10:
            return None
        n_val = max(1, int(round(len(first) * 0.1)))
        train_ids = set(first.index[:-n_val].astype(str).tolist())
        val_ids = set(first.index[-n_val:].astype(str).tolist())
        test_ids = set(frame.loc[frame["date"] >= cutoff, "sid"].astype(str).tolist())
        train_ids -= test_ids
        val_ids -= test_ids
    else:
        j = int(key.split("_")[1])
        if j < 2 or j > 7:
            return None
        g = pd.DataFrame({"sid": sid, "league": league}).groupby("sid")["league"].first()
        train_lids, val_lid, test_lid = LOTO_IDS[: j - 1], LOTO_IDS[j - 1], LOTO_IDS[j]
        train_ids = set(g.index[g.isin(train_lids)].astype(str).tolist())
        val_ids = set(g.index[g == val_lid].astype(str).tolist())
        test_ids = set(g.index[g == test_lid].astype(str).tolist())
    idx_tr = np.flatnonzero(np.isin(sid, list(train_ids)))
    idx_va = np.flatnonzero(np.isin(sid, list(val_ids)))
    idx_te = np.flatnonzero(np.isin(sid, list(test_ids)))
    if len(idx_tr) < 500 or len(idx_va) < 50 or len(idx_te) < 50:
        return None
    test_groups = pd.Series(league[idx_te]).value_counts()
    usable = test_groups[test_groups >= 200]
    if protocol == "R" and len(usable) < 2:
        return None
    return {"train": idx_tr, "val": idx_va, "test": idx_te,
            "groups": sorted(set(league[idx_te].tolist())),
            "train_series": len(train_ids), "val_series": len(val_ids), "test_series": len(test_ids)}


def rows_for(rows: list[dict], idx: np.ndarray) -> list[dict]:
    keep = set(int(i) for i in idx)
    return [r for r in rows if int(r["di"]) in keep]


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def weighted_listwise(scores: torch.Tensor, y: torch.Tensor, pad: torch.Tensor,
                      weight: torch.Tensor | None) -> torch.Tensor:
    logp = F.log_softmax(scores.masked_fill(pad, -1e9), dim=-1)
    nll = -logp.gather(1, y.clamp_min(0).unsqueeze(1)).squeeze(1)
    valid = y >= 0
    if weight is None:
        return nll[valid].mean()
    w = weight[valid]
    return (nll[valid] * w).sum() / w.sum()


def group_weights(rows: list[dict], league: np.ndarray) -> np.ndarray | None:
    codes = np.asarray([str(league[int(r["di"])]) for r in rows])
    uniq, inv = np.unique(codes, return_inverse=True)
    counts = np.bincount(inv)
    return (len(rows) / (len(uniq) * counts[inv])).astype(np.float32)


def make_model(phase: str, d_in: int) -> torch.nn.Module:
    if phase == "ban":
        return v27.SetAttentionRanker(d_in)
    return v27.MaskedMLP(d_in)


def fit(model, tr_rows, va_rows, weight, args, seed: int, phase: str):
    torch.manual_seed(seed * 100 + PHASE_OFFSET[phase])
    np.random.seed(seed)
    x, y, pad = v27.pack(tr_rows)
    vx, vy, vpad = v27.pack(va_rows)
    wt = torch.as_tensor(weight, dtype=torch.float32) if weight is not None else None
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    n = len(y)
    gen = torch.Generator().manual_seed(0)
    best = (float("inf"), None)
    stale, step, order, cursor = 0, 0, None, 0
    model.train()
    while step < args.steps:
        if order is None or cursor >= n:
            order = torch.randperm(n, generator=gen)
            cursor = 0
        idx = order[cursor: cursor + args.batch_size]
        xb, yb, pb = x[idx], y[idx], pad[idx]
        wb = wt[idx] if wt is not None else None
        opt.zero_grad()
        loss = weighted_listwise(model(xb, pb), yb, pb, wb)
        loss.backward()
        opt.step()
        step += 1
        cursor += args.batch_size
        if step % args.val_every == 0:
            model.eval()
            with torch.no_grad():
                vl = float(weighted_listwise(model(vx, vpad), vy, vpad, None))
            model.train()
            if vl < best[0] - 1e-5:
                best, stale = (vl, {k: v.detach().clone() for k, v in model.state_dict().items()}), 0
            else:
                stale += args.val_every
                if stale >= args.patience:
                    break
    if best[1] is not None:
        model.load_state_dict(best[1])
    model.eval()
    return model, {"best_val_nll": best[0], "steps": step}


def proper_scores(rows, scores) -> dict:
    """Vectorized proper scoring rules on the same candidate distributions (prereg 2026-11-20)."""
    n = len(scores)
    if n == 0:
        return {"nll": None, "brier": None, "ece": None, "n_valid": 0}
    lens = [len(s) for s in scores]
    width = max(lens)
    mat = np.full((n, width), -1e9, dtype=np.float32)
    for i, (s, L) in enumerate(zip(scores, lens)):
        mat[i, :L] = s
    p = torch.softmax(torch.from_numpy(mat), dim=1).numpy()
    lab = np.asarray([int(r["label"]) for r in rows], dtype=np.int64)
    valid = lab >= 0
    if not valid.any():
        return {"nll": None, "brier": None, "ece": None, "n_valid": 0}
    idx = np.arange(n)
    pexp = p[idx, np.clip(lab, 0, width - 1)][valid]
    nll = float(np.mean(-np.log(np.maximum(pexp, 1e-12))))
    eye = np.zeros_like(p)
    eye[idx[valid], lab[valid]] = 1.0
    brier = float(np.mean(np.sum((p[valid] - eye[valid]) ** 2, axis=1)))
    top = p.argmax(axis=1)
    conf, corr = p[idx, top][valid], (top == lab)[valid]
    edges = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf < hi) if hi < 1.0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += float(m.sum()) / len(conf) * abs(float(conf[m].mean()) - float(corr[m].mean()))
    return {"nll": nll, "brier": brier, "ece": float(ece), "n_valid": int(valid.sum())}


def hits(rows, model, league) -> dict:
    scores = v27.score_rows("torch", model, rows)
    h1, h3 = v27.rank_metrics(rows, scores)
    out = {"overall": float(h3.mean()), "top1": float(h1.mean()), "groups": {}, "n": len(rows)}
    out.update(proper_scores(rows, scores))
    codes = np.asarray([str(league[int(r["di"])]) for r in rows])
    for g in sorted(set(codes.tolist())):
        m = codes == g
        if m.sum() >= 200:
            out["groups"][str(g)] = float(h3[m].mean())
    tops = list(out["groups"].values())
    out["n_groups"] = len(tops)
    out["worst_group"] = min(out["groups"], key=out["groups"].get) if tops else None
    out["worst_group_top3"] = min(tops) if tops else None
    out["mean_group_top3"] = float(np.mean(tops)) if tops else None
    return out


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def paired(folds: dict) -> dict:
    """Average seeds within each fold/phase, then average the two phases."""
    per_fold = {"worst": [], "overall": [], "mean_group": []}
    for fold in folds.values():
        phases = fold.get("phases", {})
        acc = {k: [] for k in per_fold}
        for phase in ("ban", "pick"):
            p = phases.get(phase, {})
            e, b = p.get("GroupBalance"), p.get("ERM")
            if not e or not b:
                continue
            for key, field in (("worst", "worst_group_top3"), ("overall", "overall"),
                               ("mean_group", "mean_group_top3")):
                a = [v[field] for v in e.get("seeds", {}).values() if v.get(field) is not None]
                c = [v[field] for v in b.get("seeds", {}).values() if v.get(field) is not None]
                if a and c:
                    acc[key].append(float(np.mean(a)) - float(np.mean(c)))
        for key in per_fold:
            if acc[key]:
                per_fold[key].append(float(np.mean(acc[key])))
    return {k: cluster_boot_delta(np.asarray(v), n_boot=5000, seed=0)
            for k, v in per_fold.items() if v}


def verdict(summary: dict, protocol: str) -> dict:
    if protocol not in summary:
        return {"status": "not_run"}
    s = summary[protocol]
    pairs = s.get("paired_vs_erm", {})
    g, o = pairs.get("worst"), pairs.get("overall")
    if g is None or s["n_folds"] < 3:
        return {"status": "inconclusive", "reason": "too_few_folds"}
    positive = g["sign_positive"] >= max(4, int(math.ceil(0.8 * s["n_folds"]))) and g["ci95"][0] > 0
    guarded = o is not None and o["ci95"][0] < -0.01
    if positive and guarded:
        status = "guarded_negative"
    elif positive:
        status = "positive_evidence"
    else:
        status = "no_evidence"
    return {"status": status, "worst": g, "overall": o, "n_folds": s["n_folds"]}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", choices=("R", "F", "both"), default="both")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--phases", nargs="+", choices=("ban", "pick"), default=["ban", "pick"])
    ap.add_argument("--group-mode", choices=("tournament", "patch", "tournament_patch",
                                             "bo", "tournament_bo"), default="tournament")
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--val-every", type=int, default=25)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cache", type=Path, default=CACHE,
                    help="frozen base-logit cache (use alternative cache for upstream-intervention arms)")
    ap.add_argument("--rows", type=Path, default=ROWS,
                    help="row cache matching --cache")
    ap.add_argument("--meta", type=Path, default=Path("runs/agent_kpl_v12_patch/hero_meta.npz"))
    ap.add_argument("--patch-descriptors", type=Path,
                    default=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"))
    ap.add_argument("--report", type=Path, default=REPORTS_DIR / "selector_group_balance_results.json")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    (rows_by_phase, league, series, dates, _table,
     n_kept, n_dropped, patch, bo) = load_all(args)
    group_labels = make_groups(league, patch, bo, args.group_mode)
    print(f"[data] group_mode={args.group_mode} n_groups={len(set(group_labels.tolist()))}", flush=True)
    print(f"[data] kept={n_kept} dropped={n_dropped} load={time.time()-t0:.1f}s", flush=True)

    if args.resume and args.report.exists():
        report = json.loads(args.report.read_text(encoding="utf-8"))
    else:
        report = {
            "protocol_doc": "docs/selector_group_balance_protocol.md",
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "data": {"n_decisions": int(n_kept), "n_dropped": int(n_dropped),
                     "tournaments": [{"id": lid, "name": NAME_OF[lid]} for lid in LOTO_IDS]},
            "folds": {}, "summary": {}, "verdict": {},
        }

    def dump() -> None:
        tmp = args.report.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        tmp.replace(args.report)

    protocols = ["R", "F"] if args.protocol == "both" else [args.protocol]
    for protocol in protocols:
        keys = CUTOFFS if protocol == "R" else [f"F_{j}" for j in range(2, 8)]
        for key in keys:
            if args.folds is not None and key not in args.folds:
                continue
            fi = fold_indices(protocol, key, series, league, dates)
            if fi is None:
                print(f"[fold] {protocol}:{key} skipped", flush=True)
                continue
            fold_name = f"{protocol}_{key}" if protocol == "R" else key
            entry = report["folds"].setdefault(protocol, {}).setdefault(
                fold_name, {"train_n": len(fi["train"]), "val_n": len(fi["val"]),
                            "test_n": len(fi["test"]), "test_groups": fi["groups"],
                            "phases": {}})
            print(f"\n=== {fold_name} train={len(fi['train'])} val={len(fi['val'])} "
                  f"test={len(fi['test'])} groups={fi['groups']} ===", flush=True)
            for phase in args.phases:
                all_rows = rows_by_phase[phase]
                tr = rows_for(all_rows, fi["train"])
                va = rows_for(all_rows, fi["val"])
                te = rows_for(all_rows, fi["test"])
                if not tr or not va or not te:
                    print(f"  {phase} empty split", flush=True)
                    continue
                d_in = tr[0]["x"].shape[1]
                pe = entry["phases"].setdefault(phase, {})
                for arm in args.arms:
                    ae = pe.setdefault(arm, {"seeds": {}})
                    weight = group_weights(tr, group_labels) if arm == "GroupBalance" else None
                    for sd in args.seeds:
                        if str(sd) in ae["seeds"]:
                            continue
                        t1 = time.time()
                        model = make_model(phase, d_in)
                        model, info = fit(model, tr, va, weight, args, sd, phase)
                        ev = hits(te, model, group_labels)
                        ev["train_info"] = info
                        ae["seeds"][str(sd)] = ev
                        dump()
                        print(f"  {phase:4s} {arm:12s} seed={sd} overall={ev['overall']:.4f} "
                              f"worst={ev['worst_group_top3']} best_nll={info['best_val_nll']:.4f} "
                              f"{time.time()-t1:.1f}s", flush=True)
    report["summary"] = {p: {"n_folds": len(f), "paired_vs_erm": paired(f)}
                         for p, f in report["folds"].items()}
    report["verdict"] = {p: verdict(report["summary"], p) for p in report["summary"]}
    report["elapsed_sec"] = time.time() - t0
    dump()
    print("\n=== verdict ===")
    print(json.dumps(report["verdict"], ensure_ascii=False, indent=2))
    print(f"[done] {args.report} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
