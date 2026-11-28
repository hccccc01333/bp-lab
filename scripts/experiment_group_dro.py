"""Group DRO / CVaR / ERM across tournaments: temporal-OOS BP imitation experiment.

Implementation of docs/group_dro_protocol.md (pre-registered 2026-11-20).

Only expert ban/pick actions are used as supervision.  The single variable
between arms is the training objective; data, model, schedule and evaluation
are identical.  Metrics are imitation accuracy (Top-1 / Top-3), NOT win rate.

Usage:
    .venv_llm\\Scripts\\python.exe -I scripts/experiment_group_dro.py \
        --protocol both --seeds 42 --steps 2500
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_bc_kpl as bc  # noqa: E402
from experiment_loto_selector import cluster_boot_delta  # noqa: E402
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, REPORTS_DIR, RUNS_DIR  # noqa: E402
from kplbp.rl.policy import DraftPolicy, PolicyConfig  # noqa: E402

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
LOTO_IDS = [lid for lid, _ in TOURNAMENTS]
NAME_OF = dict(TOURNAMENTS)
# gap 7 prereg: two extra 5-Ban tournaments already present in games.parquet.
EXTENDED_TOURNAMENTS = [("20240003", "24 年总"), ("20240004", "24 冬季杯")] + TOURNAMENTS

# Rolling-origin cumulative-test cutoffs (pre-registered, see protocol §3.1).
CUTOFFS = ["2025-09-01", "2026-01-01", "2026-04-01", "2026-06-01", "2026-08-01"]

ARMS = ("ERM", "GroupDRO", "CVaR", "GroupBalance", "BalancedSampling")
DATA_START = "2024-10-01"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_pool(games_path: Path, heroes_path: Path, hero_space: Path):
    df = pd.read_parquet(games_path)
    df = df[(df["ban_count"] == 5) & (df["date"] >= pd.Timestamp(DATA_START))].copy()
    df = df[df["league_id"].isin(LOTO_IDS)].copy()
    df = df.sort_values(["match_id", "game_no"]).reset_index(drop=True)

    if hero_space.exists():
        hero_ids = sorted(int(h) for h in json.loads(hero_space.read_text(encoding="utf-8"))["hero_ids"])
    else:
        hero_ids = sorted(
            set(int(x) for c in ("picks_blue", "picks_red", "bans_blue", "bans_red") for arr in df[c] for x in arr)
        )
    heroes_frame = pd.read_parquet(heroes_path)
    # Replay uses only hero identity / roles; meta rates are rebuilt per fold.
    replay_table = bc.build_hero_table(hero_ids, df, heroes_frame)
    t0 = time.time()
    samples, issues = bc.extract(df, replay_table)
    print(f"[data] replay {len(samples)} decisions from {df.match_id.nunique()} series "
          f"in {time.time() - t0:.1f}s; issues={issues}", flush=True)
    if not samples:
        raise SystemExit("no replayable samples")

    data = bc.to_tensors(samples, replay_table)
    meta = df.groupby("match_id").agg(league_id=("league_id", "first"), start_date=("date", "min")).to_dict("index")
    series_ids = [s.series_id for s in samples]
    groups = [str(meta[s]["league_id"]) for s in series_ids]
    dates = np.array([meta[s]["start_date"] for s in series_ids], dtype=object)
    data["groups"] = groups
    data["series_ids"] = series_ids
    return df, samples, data, groups, dates, hero_ids, heroes_frame, issues


def series_set(df: pd.DataFrame, mask: pd.Series) -> set[str]:
    return set(df.loc[mask, "match_id"].astype(str).tolist())


def fold_indices(protocol: str, key: str, df: pd.DataFrame, series_ids: list[str],
                 groups: list[str], dates: np.ndarray) -> dict | None:
    """Return train/val/test decision-index arrays for one fold."""
    sid_arr = np.asarray(series_ids)
    g_arr = np.asarray(groups)

    if protocol == "R":
        cutoff = pd.Timestamp(key)
        tr_dates = df.loc[df["date"] < cutoff].groupby("match_id")["date"].min().sort_values()
        if len(tr_dates) < 10:
            return None
        n_val = max(1, int(round(len(tr_dates) * 0.1)))
        val_ids = set(tr_dates.index[-n_val:].astype(str).tolist())
        train_ids = set(tr_dates.index[:-n_val].astype(str).tolist())
        test_ids = series_set(df, df["date"] >= cutoff)
    else:
        j = int(key.split("_")[1])
        train_ids = set(LOTO_IDS[: j - 1])
        val_ids = {LOTO_IDS[j - 1]}
        test_ids = {LOTO_IDS[j]}
        gid = df.groupby("match_id")["league_id"].first()
        tr_dates = df.groupby("match_id")["date"].min()
        train_ids = set(gid.index[gid.isin(train_ids)].astype(str).tolist())
        val_ids = set(gid.index[gid.isin(val_ids)].astype(str).tolist())
        test_ids = set(gid.index[gid.isin(test_ids)].astype(str).tolist())
        del tr_dates

    idx_tr = np.flatnonzero(np.isin(sid_arr, list(train_ids)))
    idx_va = np.flatnonzero(np.isin(sid_arr, list(val_ids)))
    idx_te = np.flatnonzero(np.isin(sid_arr, list(test_ids)))
    if len(idx_tr) < 1000 or len(idx_va) < 100 or len(idx_te) < 100:
        return None

    if protocol == "R":
        test_groups = pd.Series(g_arr[idx_te]).value_counts()
        usable = test_groups[test_groups >= 200]
        if len(usable) < 2:
            return None
    return {"train": idx_tr, "val": idx_va, "test": idx_te,
            "train_series": len(train_ids), "val_series": len(val_ids), "test_series": len(test_ids),
            "groups": sorted(set(g_arr[idx_te].tolist()))}


def slice_data(data: dict, idx: np.ndarray, groups: list[str], heroes_frame,
               train_df: pd.DataFrame, hero_ids: list[int]) -> dict:
    """Slice decision-level tensors; rebuild meta features from train only."""
    n = len(data["actions"])
    idx_t = torch.as_tensor(idx, dtype=torch.long)
    out: dict = {}
    for k, v in data.items():
        if isinstance(v, torch.Tensor):
            out[k] = v[idx_t] if v.ndim > 0 and v.shape[0] == n else v.clone()
        elif isinstance(v, list) and len(v) == n:
            out[k] = [v[int(i)] for i in idx]
        else:
            out[k] = v
    table = bc.build_hero_table(hero_ids, train_df, heroes_frame)
    out["meta_pick"] = torch.as_tensor(table.meta_pick_rate, dtype=torch.float32)
    out["meta_ban"] = torch.as_tensor(table.meta_ban_rate, dtype=torch.float32)
    out["roles"] = torch.as_tensor(table.role_onehot, dtype=torch.float32)
    unique_groups = sorted(set(groups))
    gmap = {g: i for i, g in enumerate(unique_groups)}
    out["group_names"] = unique_groups
    out["group_index"] = torch.as_tensor([gmap[g] for g in out["groups"]], dtype=torch.long)
    out["n_groups"] = len(unique_groups)
    return out


# --------------------------------------------------------------------------- #
# Training objectives
# --------------------------------------------------------------------------- #
def make_policy(n_heroes: int, hidden: int, dropout: float) -> DraftPolicy:
    policy = DraftPolicy(PolicyConfig(
        n_heroes=n_heroes, use_prior=False, d_hero=16, d_hidden=hidden,
        n_layers=2, dropout=dropout,
    ))
    torch.nn.init.orthogonal_(policy.logit_head.weight, gain=1.0)
    torch.nn.init.zeros_(policy.logit_head.bias)
    return policy


def objective(loss_vec: torch.Tensor, gidx: torch.Tensor, arm: str, q: np.ndarray,
              eta: float, alpha: float, n_groups: int):
    """Return scalar loss and updated group weights.

    Group weights are treated as constants inside a step (no gradient through q).
    q is updated *after* the loss is formed, using detached group losses.
    """
    if arm == "ERM":
        return loss_vec.mean(), q, {}
    if arm == "CVaR":
        k = max(1, math.ceil(alpha * len(loss_vec)))
        return torch.topk(loss_vec, k).values.mean(), q, {}
    uniq = torch.unique(gidx)
    gmeans: dict[int, torch.Tensor] = {}
    for g in uniq.tolist():
        mask_g = gidx == g
        gmeans[int(g)] = loss_vec[mask_g].mean()
    if arm == "GroupBalance":
        return torch.stack(list(gmeans.values())).mean(), q, {"group_losses": gmeans}
    if arm == "GroupDRO":
        qt = torch.as_tensor(q, dtype=torch.float32)
        loss = sum(qt[g] * v for g, v in gmeans.items())
        return loss, q, {"group_losses": gmeans}
    raise ValueError(f"unknown arm {arm}")


def val_mean_ce(policy: DraftPolicy, data: dict) -> float:
    total = 0.0
    n = len(data["actions"])
    policy.eval()
    with torch.no_grad():
        for start in range(0, n, 256):
            idx = torch.arange(start, min(start + 256, n))
            hf, gf, mask = bc.batch_features(data, idx)
            logits, _ = policy(hf, gf, mask)
            total += float(F.cross_entropy(logits, data["actions"][idx])) * len(idx)
    policy.train()
    return total / n


def fit_arm(train_data: dict, val_data: dict, args, arm: str, eta: float, alpha: float):
    torch.manual_seed(args.seed)
    policy = make_policy(args.n_heroes, args.hidden, args.dropout)
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)
    n = len(train_data["actions"])
    gen = torch.Generator().manual_seed(args.seed)
    q = np.full(train_data["n_groups"], 1.0 / train_data["n_groups"], dtype=np.float64)
    best = {"val_ce": float("inf"), "state": None, "step": 0}
    history: list[dict] = []
    stale = 0
    order, cursor, step = None, 0, 0
    if arm == "BalancedSampling":
        g_all = train_data["group_index"]
        gc = torch.bincount(g_all, minlength=train_data["n_groups"]).float()
        w_all = len(g_all) / (train_data["n_groups"] * gc[g_all])
        w_all = w_all / w_all.sum()
    policy.train()
    while step < args.steps:
        if order is None or cursor >= n:
            order = torch.randperm(n, generator=gen)
            cursor = 0
        idx = order[cursor: cursor + args.batch_size]
        if arm == "BalancedSampling":
            idx = torch.multinomial(w_all, len(idx), replacement=True, generator=gen)
        hf, gf, mask = bc.batch_features(train_data, idx)
        logits, _ = policy(hf, gf, mask)
        loss_vec = F.cross_entropy(logits, train_data["actions"][idx], reduction="none")
        gidx = train_data["group_index"][idx]
        obj_arm = "ERM" if arm == "BalancedSampling" else arm
        loss, q_new, aux = objective(loss_vec, gidx, obj_arm, q, eta, alpha, train_data["n_groups"])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
        opt.step()
        step += 1
        cursor += args.batch_size
        if arm == "GroupDRO":
            for g, v in aux["group_losses"].items():
                q_new[g] *= math.exp(eta * float(v.detach()))
            q_new /= q_new.sum()
            q = q_new
        if step % args.val_every == 0:
            vce = val_mean_ce(policy, val_data)
            history.append({"step": step, "val_ce": vce, "q": q.tolist() if arm == "GroupDRO" else None})
            if vce < best["val_ce"] - 1e-5:
                best = {"val_ce": vce,
                        "state": {k: v.detach().clone() for k, v in policy.state_dict().items()},
                        "step": step}
                stale = 0
            else:
                stale += args.val_every
                if stale >= args.patience:
                    break
    if best["state"] is not None:
        policy.load_state_dict(best["state"])
    policy.eval()
    return policy, {"best_step": best["step"], "best_val_ce": best["val_ce"],
                    "history": history, "final_q": q.tolist()}


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def eval_policy(policy: DraftPolicy, data: dict) -> dict:
    logps = []
    n = len(data["actions"])
    with torch.no_grad():
        for start in range(0, n, 256):
            idx = torch.arange(start, min(start + 256, n))
            hf, gf, mask = bc.batch_features(data, idx)
            logits, _ = policy(hf, gf, mask)
            logps.append(F.log_softmax(logits, dim=-1))
    logp = torch.cat(logps, dim=0)
    out = bc.rank_metrics(logp, data["actions"])
    out["groups"] = {}
    for g in data["group_names"]:
        idx = np.flatnonzero(np.asarray(data["groups"]) == g)
        if len(idx) >= 200:
            out["groups"][g] = bc.rank_metrics(logp[torch.as_tensor(idx, dtype=torch.long)],
                                               data["actions"][torch.as_tensor(idx, dtype=torch.long)])
    tops = [v["top3"] for v in out["groups"].values()]
    out["n_groups"] = len(tops)
    out["worst_group_top3"] = float(min(tops)) if tops else None
    out["mean_group_top3"] = float(np.mean(tops)) if tops else None
    out["worst_group_name"] = (min(out["groups"], key=lambda g: out["groups"][g]["top3"]) if tops else None)
    return out


def aggregate(report: dict) -> dict:
    """Paired fold-level deltas vs ERM with tournament/cutoff cluster bootstrap."""
    out = {}
    for protocol, folds in report["folds"].items():
        arms = sorted({a for f in folds.values() for a in f["arms"]})
        per_arm = {a: {"worst": [], "overall": [], "mean_group": []} for a in arms}
        for f in folds.values():
            base = f["arms"].get("ERM")
            if base is None:
                continue
            for a in arms:
                cur = f["arms"].get(a)
                if cur is None or a == "ERM":
                    continue
                if cur["eval"]["worst_group_top3"] is not None and base["eval"]["worst_group_top3"] is not None:
                    per_arm[a]["worst"].append(cur["eval"]["worst_group_top3"] - base["eval"]["worst_group_top3"])
                per_arm[a]["overall"].append(cur["eval"]["top3"] - base["eval"]["top3"])
                if cur["eval"]["mean_group_top3"] is not None and base["eval"]["mean_group_top3"] is not None:
                    per_arm[a]["mean_group"].append(cur["eval"]["mean_group_top3"] - base["eval"]["mean_group_top3"])
        pairs = {}
        for a in arms:
            if a == "ERM":
                continue
            pairs[a] = {k: cluster_boot_delta(np.asarray(v), n_boot=5000, seed=0)
                        for k, v in per_arm[a].items() if v}
        erm_worst = [f["arms"]["ERM"]["eval"]["worst_group_top3"]
                     for f in folds.values()
                     if "ERM" in f["arms"] and f["arms"]["ERM"]["eval"]["worst_group_top3"] is not None]
        out[protocol] = {"n_folds": len(folds), "paired_vs_erm": pairs,
                         "erm_worst_mean": float(np.mean(erm_worst)) if erm_worst else None}
    return out


def verdict_of(summary: dict, protocol: str) -> dict:
    if protocol not in summary:
        return {"status": "not_run"}
    s = summary[protocol]
    pairs = s.get("paired_vs_erm", {})
    g = pairs.get("GroupDRO", {}).get("worst")
    overall = pairs.get("GroupDRO", {}).get("overall")
    if g is None or s["n_folds"] < 3:
        return {"status": "inconclusive", "reason": "too_few_folds"}
    positive = g["sign_positive"] >= max(4, int(math.ceil(0.8 * s["n_folds"]))) and g["ci95"][0] > 0
    guarded = overall is not None and overall["ci95"][0] < -0.01
    if positive and guarded:
        status = "guarded_negative"
    elif positive:
        status = "positive_evidence"
    else:
        status = "no_evidence"
    return {"status": status, "worst": g, "overall": overall, "n_folds": s["n_folds"]}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--games", type=Path, default=GAMES_PARQUET)
    ap.add_argument("--heroes", type=Path, default=HEROES_PARQUET)
    ap.add_argument("--hero-space", type=Path, default=Path("data/models/feature_spec_full.json"))
    ap.add_argument("--protocol", choices=("R", "F", "both"), default="both")
    ap.add_argument("--folds", nargs="+", default=None,
                    help="fold keys to run, e.g. F_2 F_3 F_4 or 2026-06-01")
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42],
                    help="one seed per run; use separate --report files for multi-seed replication")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--patience", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--eta", type=float, default=0.05, help="GroupDRO multiplicative step size")
    ap.add_argument("--alpha", type=float, default=0.10, help="CVaR quantile")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", type=Path, default=RUNS_DIR / "group_dro")
    ap.add_argument("--report", type=Path, default=REPORTS_DIR / "group_dro_results.json")
    ap.add_argument("--sensitivity", action="store_true", help="also run eta/alpha sensitivity on R_2026-06-01")
    ap.add_argument("--save-policies", action="store_true")
    ap.add_argument("--resume", action="store_true", help="continue from an existing --report JSON, skipping finished arms")
    ap.add_argument("--extended", action="store_true",
                    help="include 20240003/20240004 5-Ban tournaments (gap 7 prereg)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.extended:
        globals()["TOURNAMENTS"] = EXTENDED_TOURNAMENTS
        globals()["LOTO_IDS"] = [lid for lid, _ in EXTENDED_TOURNAMENTS]
        globals()["NAME_OF"] = dict(EXTENDED_TOURNAMENTS)
        print(f"[data] extended tournaments: {LOTO_IDS}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.n_heroes = 124
    if len(args.seeds) != 1:
        raise SystemExit("only one seed per run is supported; run separate reports for replication")
    args.seed = int(args.seeds[0])
    t_start = time.time()

    (df, samples, data_all, groups, dates, hero_ids,
     heroes_frame, replay_issues) = load_pool(args.games, args.heroes, args.hero_space)
    args.n_heroes = len(hero_ids)
    series_ids = data_all["series_ids"]

    protocols = ["R", "F"] if args.protocol == "both" else [args.protocol]
    folds_to_run: list[tuple[str, str, dict]] = []
    for protocol in protocols:
        keys = CUTOFFS if protocol == "R" else [f"F_{j}" for j in range(2, len(LOTO_IDS))]
        for key in keys:
            if args.folds is not None and key not in args.folds:
                continue
            fi = fold_indices(protocol, key, df, series_ids, groups, dates)
            if fi is None:
                print(f"[fold] {protocol}:{key} skipped (insufficient groups/samples)", flush=True)
                continue
            folds_to_run.append((protocol, key, fi))

    if args.resume and args.report.exists():
        report = json.loads(args.report.read_text(encoding="utf-8"))
        print(f"[resume] loaded {args.report} ({len(report.get('folds', {}))} protocols)", flush=True)
    else:
        report = {
            "protocol_doc": "docs/group_dro_protocol.md",
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "data": {"n_decisions": len(samples), "n_series": df.match_id.nunique(),
                     "n_heroes": len(hero_ids), "replay_issues": replay_issues,
                     "tournaments": [{"id": lid, "name": NAME_OF[lid],
                                      "n_games": int((df.league_id == lid).sum())} for lid in LOTO_IDS]},
            "folds": {},
            "summary": {},
            "verdict": {},
        }

    def dump() -> None:
        tmp = args.report.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        tmp.replace(args.report)

    for protocol, key, fi in folds_to_run:
        fold_key = f"{protocol}_{key}" if protocol == "R" else key
        prior = report["folds"].setdefault(protocol, {}).get(fold_key, {})
        pending = [a for a in args.arms if a not in prior.get("arms", {})]
        print(f"\n=== fold {fold_key}: train={len(fi['train'])} val={len(fi['val'])} "
              f"test={len(fi['test'])} test_groups={fi['groups']} pending={pending} ===", flush=True)
        if not pending:
            continue
        train_df = df[df["match_id"].astype(str).isin(
            set(series_ids[i] for i in fi["train"]))].copy()
        splits = {}
        for name in ("train", "val", "test"):
            splits[name] = slice_data(data_all, fi[name], groups, heroes_frame, train_df, hero_ids)
        entry = prior if prior else {
            "train_n": len(fi["train"]), "val_n": len(fi["val"]), "test_n": len(fi["test"]),
            "train_series": fi["train_series"], "val_series": fi["val_series"],
            "test_series": fi["test_series"], "test_groups": fi["groups"], "arms": {}}
        for arm in pending:
            t0 = time.time()
            policy, info = fit_arm(splits["train"], splits["val"], args, arm, args.eta, args.alpha)
            ev = eval_policy(policy, splits["test"])
            if args.save_policies:
                policy.save(args.out / f"{fold_key}_{arm}.pt")
            entry["arms"][arm] = {"eval": ev, "train": info, "elapsed_sec": time.time() - t0}
            report["folds"][protocol][fold_key] = entry
            dump()
            print(f"  {arm:13s} overall_top3={ev['top3']:.4f} worst={ev['worst_group_top3']} "
                  f"({ev['worst_group_name']}) best_step={info['best_step']} "
                  f"{time.time() - t0:.1f}s", flush=True)

    report["summary"] = aggregate(report)
    report["verdict"] = {p: verdict_of(report["summary"], p) for p in protocols}
    report["elapsed_sec"] = time.time() - t_start
    dump()
    print("\n=== summary ===")
    print(json.dumps(report["verdict"], ensure_ascii=False, indent=2))
    print(f"[done] wrote {args.report} in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
