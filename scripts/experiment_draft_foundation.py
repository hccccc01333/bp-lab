"""v41 draft-foundation gates B0 (capacity) and B1 (candidate coverage).

Pre-registered in docs/agent_v41_draft_foundation.md.  Nothing in this script
may be re-tuned after results are written; amendments must be logged in the
protocol's §10 change log BEFORE the run that uses them.

B0: same BC labels / same LOTO yardstick, small (S, ~0.1M) vs large (L, ~28M)
    base policies.  Paired Top-3, tournament-cluster bootstrap, forward-chain,
    label-shuffle control.
B1: with B0 passed, coverage of the new model's top-15 vs the deployed v12
    top-15 on the 2026-10 holdout.

The seq data and folds are rebuilt with the same helpers as
experiment_loto_selector.py so the yardstick is not a new one.  No player
features (B0 default, docs/FINAL_WRAPUP.md).
"""

from __future__ import annotations

import argparse
import copy
import json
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

from evaluate_oct_holdout import build_table, load_data  # noqa: E402
from experiment_loto_selector import (  # noqa: E402
    CACHE, LOTO_END, LOTO_START, ROWS, TOURNAMENTS,
    cluster_boot_delta, subset_data,
)
from kplbp.models.draft_foundation import (  # noqa: E402
    FoundationSeqPolicy, count_params, large_config, small_config,
)
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET  # noqa: E402
import train_bc_seq as seq  # noqa: E402

PHASES = {"ban": {"ban"}, "pick": {"pick"}}
B0_OUT = ROOT / "reports/draft_foundation_b0.json"
B0_REPORT = ROOT / "reports/draft_foundation_b0.md"
B1_OUT = ROOT / "reports/draft_foundation_b1.json"

B0_RULE = (
    "B0 PASS iff L beats S in >=6/8 LOTO folds (sign), "
    "cluster-bootstrap 95% CI of paired Top-3 delta lower bound > 0 "
    "(Bonferroni alpha 0.05/4 across B0/B1/C'/D'), "
    "forward-chain sign >=4/6 with CI lower bound >= 0, and label-shuffle "
    "knocks the gain back inside +/-1pp."
)
B1_RULE = (
    "B1 PASS iff cov_new15 >= cov_v12_15 (paired, CI lower >= -0.5pp) and "
    "cov_union15 is no more than 1pp below the deployed wide pool."
)


# --------------------------------------------------------------------------- #
# data (frozen, shared by both arms and both gates)
# --------------------------------------------------------------------------- #
def build_foundation_data(args) -> tuple[dict, np.ndarray, dict]:
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) &
                  (games["date"] >= "2024-10-01")].copy()
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(
        (ROOT / "data/models/feature_spec_full.json").read_text(encoding="utf-8")
    )["hero_ids"])
    table = build_table(games, "2026-10-01", 42, heroes, hero_ids, args.meta)
    patch_desc = seq.load_patch_descriptors(args.patch_descriptors)
    pool = games[(games["date"] >= LOTO_START) &
                 (games["date"] < LOTO_END)].copy()
    data, issues = load_data(pool, table, 20, patch_descriptors=patch_desc)
    if issues.get("illegal_or_global_bp") or issues.get("short_bans"):
        print(f"[data] extraction issues: {issues}", flush=True)
    series_to_league = dict(zip(pool["match_id"].astype(str),
                                pool["league_id"].astype(str)))
    league_of = np.asarray([series_to_league.get(str(s), "unknown")
                            for s in data["series_ids"]], dtype=object)
    unknown = int((league_of == "unknown").sum())
    if unknown:
        raise SystemExit(f"{unknown} decisions have no league label")
    meta = {"n_heroes": len(hero_ids), "n_decisions": len(data["actions"]),
            "issues": issues,
            "league_counts": {lid: int((league_of == lid).sum())
                              for lid, _ in TOURNAMENTS}}
    return data, league_of, meta


def split_indices(league_of, test_lid, val_lid, train_lids):
    out = {}
    for name, lids in (("train", train_lids), ("val", [val_lid]),
                       ("test", [test_lid])):
        out[name] = np.flatnonzero(np.isin(league_of, lids))
    return out


def phase_mask(data, phase):
    kinds = np.asarray(data["kinds"])
    m = np.isin(kinds, list(PHASES[phase]))
    return m


# --------------------------------------------------------------------------- #
# step-budget trainer (BC CE + hard-negative ranking, lambda from protocol)
# --------------------------------------------------------------------------- #
def fit_steps(model, train_data, val_data, args, phase):
    # Early stopping uses a fixed subsample of the validation tournament.  The
    # protocol fixes the val *tournament* and the 25-step cadence, not the
    # number of val decisions; this keeps the 28M arm CPU-feasible.
    if len(val_data["actions"]) > args.val_subset:
        pick = np.random.default_rng(7).choice(len(val_data["actions"]),
                                               args.val_subset, replace=False)
        val_data = subset_data(val_data, np.sort(pick))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.wd)
    n = len(train_data["actions"])
    gen = torch.Generator().manual_seed(0)
    order, cursor, step = None, 0, 0
    best = (float("inf"), None)
    stale = 0
    model.train()
    while step < args.steps:
        if order is None or cursor >= n:
            order = torch.randperm(n, generator=gen)
            cursor = 0
        idx = order[cursor:cursor + args.batch_size]
        logits, _ = model(*seq.batch(train_data, idx))
        ce = F.cross_entropy(logits, train_data["actions"][idx],
                             reduction="none")
        rank = torch.zeros_like(ce)
        if args.rank_coef > 0:
            with torch.no_grad():
                neg = logits.detach().clone()
                neg.scatter_(1, train_data["actions"][idx].unsqueeze(1), -1e9)
                k = min(args.hard_neg_k, neg.shape[1] - 1)
                _, top = neg.topk(k, dim=1)
                pick = torch.randint(0, k, (len(idx),), device=top.device)
                neg_h = top.gather(1, pick.unsqueeze(1)).squeeze(1)
            pos_h = logits.gather(1, train_data["actions"][idx].unsqueeze(1)).squeeze(1)
            neg_logit = logits.gather(1, neg_h.unsqueeze(1)).squeeze(1)
            rank = -F.logsigmoid(pos_h - neg_logit)
        loss = (ce + args.rank_coef * rank).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        step += 1
        cursor += args.batch_size
        if step % args.val_every == 0 or step == args.steps:
            model.eval()
            with torch.inference_mode():
                vl, vn, vt3 = 0.0, 0, 0
                for s in range(0, len(val_data["actions"]), 256):
                    vi = torch.arange(s, min(s + 256, len(val_data["actions"])))
                    lo, _ = model(*seq.batch(val_data, vi))
                    vl += float(F.cross_entropy(lo, val_data["actions"][vi],
                                                reduction="sum"))
                    vn += len(vi)
                    order_v = lo.argsort(dim=-1, descending=True)
                    rk = (order_v == val_data["actions"][vi].unsqueeze(1)).float().argmax(1) + 1
                    vt3 += int((rk <= 3).sum())
            model.train()
            vloss = vl / max(vn, 1)
            if vloss < best[0] - 1e-5:
                best = (vloss, copy.deepcopy(model.state_dict()))
                stale = 0
            else:
                stale += args.val_every
                if stale >= args.patience:
                    break
    if best[1] is not None:
        model.load_state_dict(best[1])
    model.eval()
    return model


def hit_vectors(model, data, idx, batch_size=512):
    """Return masked Top-1/3/15 hit vectors on selected decisions."""
    h1, h3, h15, ll = [], [], [], []
    with torch.inference_mode():
        for s in range(0, len(idx), batch_size):
            ii = torch.as_tensor(idx[s:s + batch_size], dtype=torch.long)
            logits, _ = model(*seq.batch(data, ii))
            a = data["actions"][ii]
            order = logits.argsort(dim=-1, descending=True)
            rank = (order == a.unsqueeze(1)).float().argmax(1) + 1
            h1.append((rank <= 1).numpy())
            h3.append((rank <= 3).numpy())
            h15.append((rank <= 15).numpy())
            ll.append(-F.log_softmax(logits, -1).gather(1, a.unsqueeze(1)).squeeze(1).numpy())
    return (np.concatenate(h1), np.concatenate(h3), np.concatenate(h15),
            np.concatenate(ll))


# --------------------------------------------------------------------------- #
# B0
# --------------------------------------------------------------------------- #
def train_arm(arm, n_heroes, n_patch, data, splits, ph, args):
    torch.manual_seed(args.seed * 100 + (0 if arm == "S" else 1))
    np.random.seed(args.seed)
    cfg = (small_config if arm == "S" else large_config)(n_heroes, n_patch)
    model = FoundationSeqPolicy(cfg)
    tr, va = splits["train"], splits["val"]
    model = fit_steps(model, subset_data(data, tr), subset_data(data, va),
                      args, ph)
    return model, count_params(model)


def b0_run(args, data, league_of, meta, modes=("loto",)):
    n_patch = data["patch_descriptor"].shape[1] if "patch_descriptor" in data else 0
    folds = [lid for lid, _ in TOURNAMENTS if lid in args.folds]
    report = {
        "protocol": "v41 B0 capacity gate", "rule": B0_RULE,
        "arm_specs": {"S": "small_config (d64/2L, ~0.1M)",
                      "L": "large_config (d512/8L deep stack over 4 learned "
                           "summary slots + 128d/2L token encoder, ~28M)"},
        "val_subset_for_early_stop": args.val_subset,
        "steps": args.steps, "batch_size": args.batch_size,
        "rank_coef": args.rank_coef, "seeds": args.seeds,
        "loto_folds": folds, "meta": meta, "folds": {}, "forward": {},
        "label_shuffle": {}, "summary": {},
    }
    t0 = time.time()
    for mode in modes:
        for j, test_lid in enumerate(folds):
            if mode == "loto":
                val_lid = (TOURNAMENTS[j - 1] if j > 0 else TOURNAMENTS[j + 1])[0]
                train_lids = [l for l, _ in TOURNAMENTS if l not in (test_lid, val_lid)]
            else:
                if j == 0:
                    continue
                val_lid = TOURNAMENTS[j - 1][0]
                train_lids = [l for l, _ in TOURNAMENTS[:j - 1]]
                if not train_lids:
                    continue
            print(f"\n=== {mode} test={test_lid} val={val_lid} "
                  f"train={','.join(train_lids)} ===", flush=True)
            splits_all = split_indices(league_of, test_lid, val_lid, train_lids)
            key = "folds" if mode == "loto" else "forward"
            fold = {"val": val_lid, "train": train_lids, "phases": {}}
            for ph in ("ban", "pick"):
                pm = phase_mask(data, ph)
                splits = {k: v[pm[v]] for k, v in splits_all.items()}
                fold["phases"][ph] = {}
                for arm in ("S", "L"):
                    seed_hits, info = [], {}
                    for sd in args.seeds:
                        args.seed = sd
                        model, npar = train_arm(arm, meta["n_heroes"], n_patch,
                                                data, splits, ph, args)
                        h = hit_vectors(model, data, splits["test"])
                        seed_hits.append(h)
                        info[f"seed{sd}"] = {"params": npar,
                                             "test_n": len(splits["test"]),
                                             "test_top1": float(h[0].mean()),
                                             "test_top3": float(h[1].mean()),
                                             "test_top15": float(h[2].mean()),
                                             "test_logloss": float(h[3].mean())}
                        del model
                    ens = [np.mean([h[i] for h in seed_hits], axis=0) for i in range(4)]
                    fold["phases"][ph][arm] = {
                        **info, "ens_top1": float(ens[0].mean()),
                        "ens_top3": float(ens[1].mean()),
                        "ens_top15": float(ens[2].mean()),
                        "ens_logloss": float(ens[3].mean()),
                        "_hits3": ens[1], "_hits15": ens[2],
                    }
                    print(f"  [{mode}/{ph}/{arm}] top3 {ens[1].mean():.4f} "
                          f"top15 {ens[2].mean():.4f}", flush=True)
            report[key][test_lid] = fold
            # incremental write
            B0_OUT.write_text(json.dumps(strip_hits(report), ensure_ascii=False,
                                         indent=2), encoding="utf-8")

    # label-shuffle control: one representative fold, both phases; permute
    # action labels across decisions (fixed seed) and retrain both arms.
    if args.label_shuffle:
        test_lid = folds[0]
        val_lid = (TOURNAMENTS[0] if test_lid == folds[0] else TOURNAMENTS[0])[0]
        val_lid = TOURNAMENTS[1][0] if test_lid == TOURNAMENTS[0][0] else TOURNAMENTS[0][0]
        train_lids = [l for l, _ in TOURNAMENTS if l not in (test_lid, val_lid)]
        splits_all = split_indices(league_of, test_lid, val_lid, train_lids)
        shuf = {"test": splits_all["test"]}
        rng = np.random.default_rng(20261119)
        perm = rng.permutation(len(data["actions"]))
        shuffled = dict(data)
        shuffled["actions"] = data["actions"][torch.as_tensor(perm)]
        for ph in ("ban", "pick"):
            pm = phase_mask(data, ph)
            splits = {k: v[pm[v]] for k, v in shuf.items()}
            shuf_splits = dict(splits)
            # train/val with shuffled labels too
            for k in ("train", "val"):
                shuf_splits[k] = splits_all[k][pm[splits_all[k]]]
            out = {}
            for arm in ("S", "L"):
                args.seed = args.seeds[0]
                model, npar = train_arm(arm, meta["n_heroes"], n_patch,
                                        shuffled, {**shuf_splits, "test": splits["test"]},
                                        ph, args)
                h = hit_vectors(model, data, splits["test"])
                out[arm] = {"test_top3": float(h[1].mean()),
                            "test_top15": float(h[2].mean())}
                del model
            out["delta_top3_pp"] = (out["L"]["test_top3"] - out["S"]["test_top3"]) * 100
            report["label_shuffle"][ph] = out
            print(f"  [shuffle/{ph}] delta {out['delta_top3_pp']:+.2f}pp", flush=True)

    # ------------------------------------------------------------------ #
    # paired summaries
    # ------------------------------------------------------------------ #
    for mode, key in (("loto", "folds"), ("forward", "forward")):
        if not report[key]:
            continue
        for ph in ("ban", "pick"):
            s = {}
            for arm in ("S", "L"):
                top3 = [report[key][lid]["phases"][ph][arm]["ens_top3"]
                        for lid in report[key]]
                s[arm] = {"mean_top3": float(np.mean(top3)),
                          "per_fold": {lid: round(float(t), 5)
                                       for lid, t in zip(report[key], top3)}}
            if "S" in s and "L" in s:
                deltas = np.asarray([
                    report[key][lid]["phases"][ph]["L"]["_hits3"].mean()
                    - report[key][lid]["phases"][ph]["S"]["_hits3"].mean()
                    for lid in report[key]])
                stat = cluster_boot_delta(deltas, seed=0)
                need = int(np.ceil(0.75 * stat["folds"]))
                stat["sign_threshold"] = need
                if stat["folds"] > 1:
                    rng_b = np.random.default_rng(0)
                    boots = np.asarray([
                        deltas[rng_b.integers(0, len(deltas), len(deltas))].mean()
                        for _ in range(5000)])
                    stat["ci95_bonferroni"] = [float(np.quantile(boots, 0.0125)),
                                               float(np.quantile(boots, 0.9875))]
                else:
                    stat["ci95_bonferroni"] = stat["ci95"]
                stat["passes_sign"] = bool(stat["sign_positive"] >= need)
                stat["passes_ci"] = bool(stat["ci95_bonferroni"][0] > 0)
                s["L_minus_S"] = stat
            report["summary"][f"{mode}/{ph}"] = s

    # overall B0 verdict over ban+pick pooled per fold (equal weight)
    verdict = {"passes": False, "reasons": []}
    for ph in ("ban", "pick"):
        st = report["summary"].get(f"loto/{ph}", {}).get("L_minus_S")
        if not st:
            continue
        if not st["passes_sign"]:
            verdict["reasons"].append(f"{ph}: sign {st['sign_positive']}/{st['folds']}")
        if not st["passes_ci"]:
            verdict["reasons"].append(f"{ph}: CI lower {st['ci95_bonferroni'][0]:.4f}")
    for ph in ("ban", "pick"):
        fw = report["summary"].get(f"forward/{ph}", {}).get("L_minus_S")
        if fw and not (fw["sign_positive"] >= fw["sign_threshold"]
                       and fw["ci95_bonferroni"][0] >= 0):
            verdict["reasons"].append(f"forward-chain gate failed ({ph})")
    sh = report["label_shuffle"]
    if sh:
        worst = max(abs(v["delta_top3_pp"]) for v in sh.values())
        if worst > 1.0:
            verdict["reasons"].append(f"label-shuffle delta {worst:.2f}pp > 1pp")
    if "forward" not in modes:
        verdict["reasons"].append("forward-chain not run (partial/smoke run)")
    verdict["passes"] = not verdict["reasons"]
    report["verdict"] = verdict
    report["elapsed_sec"] = round(time.time() - t0, 1)
    B0_OUT.write_text(json.dumps(strip_hits(report), ensure_ascii=False,
                                 indent=2), encoding="utf-8")
    write_b0_report(report)
    print("\n[B0 verdict]", verdict, flush=True)
    return report


def add_combined_summary(path: Path = B0_OUT) -> dict:
    """Post-process a finished B0 JSON with protocol §3.4's combined Top-3 delta.

    Per-phase hit vectors are stripped from the saved report, so the combined
    paired delta is reconstructed from the per-fold, per-arm means using their
    decision counts as weights (ban and pick are disjoint decision sets).
    """
    r = json.loads(path.read_text(encoding="utf-8"))
    for mode, key in (("loto", "folds"), ("forward", "forward")):
        if not r.get(key):
            continue
        deltas = []
        for fold in r[key].values():
            a, b = fold["phases"]["ban"], fold["phases"]["pick"]
            def n_test(arm):
                sk = next(k for k in arm if k.startswith("seed"))
                return arm[sk]["test_n"]
            na = n_test(a["S"])
            nb = n_test(b["S"])
            da = a["L"]["ens_top3"] - a["S"]["ens_top3"]
            db = b["L"]["ens_top3"] - b["S"]["ens_top3"]
            deltas.append((na * da + nb * db) / (na + nb))
        d = np.asarray(deltas)
        rng = np.random.default_rng(0)
        boots = np.asarray([d[rng.integers(0, len(d), len(d))].mean()
                            for _ in range(5000)])
        need = int(np.ceil(0.75 * len(d)))
        stat = {
            "delta": float(d.mean()),
            "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
            "ci95_bonferroni": [float(np.quantile(boots, 0.0125)),
                                float(np.quantile(boots, 0.9875))],
            "folds": len(d), "sign_positive": int((d > 0).sum()),
            "sign_threshold": need,
            "per_fold": [round(float(x), 5) for x in d],
        }
        r["summary"][f"{mode}/combined"] = {"L_minus_S": stat}
    path.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    return r


def strip_hits(report):
    r = json.loads(json.dumps(report, default=lambda o: o.tolist()
                              if hasattr(o, "tolist") else str(o)))
    for key in ("folds", "forward"):
        for fold in r.get(key, {}).values():
            for ph in fold.get("phases", {}).values():
                for arm in ph.values():
                    arm.pop("_hits3", None)
                    arm.pop("_hits15", None)
    return r


def write_b0_report(report):
    lines = ["# v41 B0：容量判定", "",
             f"> {report['rule']}", "",
             f"> steps={report['steps']}, batch={report['batch_size']}, "
             f"seeds={report['seeds']}, elapsed={report.get('elapsed_sec')}s", "",
             "## 1. 配对 Top-3（赛事级 cluster bootstrap）", "",
             "| mode/phase | arm | mean Top-3 | Δpp | CI95(Bonf) | sign |",
             "|---|---|---:|---:|---|---:|"]
    for k, s in report["summary"].items():
        for arm in ("S", "L"):
            e = s.get(arm, {})
            st = s.get("L_minus_S") if arm == "L" else None
            ci = st["ci95_bonferroni"] if st else [0, 0]
            lines.append(f"| {k} | {arm} | {e.get('mean_top3', 0)*100:.2f} | "
                         f"{(st['delta']*100 if st else 0):+.2f} | "
                         f"[{ci[0]*100:+.2f}, {ci[1]*100:+.2f}] | "
                         f"{(str(st['sign_positive'])+'/'+str(st['folds'])) if st else '-'} |")
    lines += ["", "## 2. 标签打乱对照", "", "| phase | S Top-3 | L Top-3 | Δpp |",
              "|---|---:|---:|---:|"]
    for ph, v in report.get("label_shuffle", {}).items():
        lines.append(f"| {ph} | {v['S']['test_top3']*100:.2f} | "
                     f"{v['L']['test_top3']*100:.2f} | {v['delta_top3_pp']:+.2f} |")
    lines += ["", "## 3. 判定", "",
              f"**{'PASS' if report['verdict']['passes'] else 'FAIL'}**："
              + ("；".join(report["verdict"]["reasons"]) or "全部规则通过"), ""]
    B0_REPORT.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #
# B1 (only if B0 passes)
# --------------------------------------------------------------------------- #
def b1_run(args, data, league_of, b0, meta):
    if not b0["verdict"]["passes"]:
        out = {"status": "SKIPPED", "reason": "B0 failed",
               "rule": B1_RULE}
        B1_OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                          encoding="utf-8")
        return out
    cache = torch.load(CACHE, map_location="cpu", weights_only=False)
    v12 = cache["logits12"]["all"]
    if v12.shape[0] != len(data["actions"]):
        raise SystemExit(f"B1 cache/data mismatch {v12.shape[0]} vs {len(data['actions'])}")
    dates = pd.to_datetime(data["dates"])
    oct_mask = (dates >= "2026-10-01") & (dates < "2026-11-01")
    sep_mask = (dates >= "2026-09-01") & (dates < "2026-10-01")
    idx = np.flatnonzero(oct_mask)
    val_idx = np.flatnonzero(sep_mask)
    if len(idx) == 0 or len(val_idx) == 0:
        raise SystemExit("B1: no 2026-10 holdout / 2026-09 val decisions")
    n_patch = data["patch_descriptor"].shape[1] if "patch_descriptor" in data else 0
    # 2026-09 is the early-stopping tournament; the 2026-10 holdout is touched
    # only at final scoring time (protocol §4.2).
    train_idx = np.flatnonzero(~(oct_mask | sep_mask))
    out = {"status": "RUN", "rule": B1_RULE, "n_holdout": int(len(idx)),
           "n_val_early_stop": int(len(val_idx)),
           "n_train": int(len(train_idx)), "phases": {}}
    for ph in ("ban", "pick"):
        pm = phase_mask(data, ph)
        tr, va, te = train_idx[pm[train_idx]], val_idx[pm[val_idx]], idx[pm[idx]]
        args.seed = args.seeds[0]
        model, npar = train_arm("L", meta["n_heroes"], n_patch, data,
                                {"train": tr, "val": va}, ph, args)
        h = hit_vectors(model, data, te)
        perm_te = torch.as_tensor(te, dtype=torch.long)
        v12_top15 = v12[perm_te].argsort(dim=-1, descending=True)[:, :15]
        act = data["actions"][perm_te]
        v12_hit = (v12_top15 == act.unsqueeze(1)).any(1).float().numpy()
        cov_v12 = float(v12_hit.mean())
        new_hit = np.asarray(h[2], dtype=np.float64)
        cov_new = float(new_hit.mean())
        # Paired cluster bootstrap over series (protocol §2.4 / §4.3): resample
        # whole BO-series on the 2026-10 holdout, never individual decisions.
        s_te = np.asarray(data["series_ids"])[te]
        groups = np.unique(s_te)
        gid = np.searchsorted(groups, s_te)
        by_g = [np.flatnonzero(gid == i) for i in range(len(groups))]
        rng_b = np.random.default_rng(0)
        boots = np.empty(2000, dtype=np.float64)
        for b in range(2000):
            pick = rng_b.integers(0, len(groups), len(groups))
            ii = np.concatenate([by_g[g] for g in pick])
            boots[b] = new_hit[ii].mean() - v12_hit[ii].mean()
        cov_ci = [float(np.quantile(boots, 0.025)),
                  float(np.quantile(boots, 0.975))]
        hs15 = []
        with torch.inference_mode():
            for s in range(0, len(te), 512):
                ii = torch.as_tensor(te[s:s + 512], dtype=torch.long)
                lo, _ = model(*seq.batch(data, ii))
                hs15.append(lo.argsort(dim=-1, descending=True)[:, :15])
        new15 = torch.cat(hs15, dim=0)
        cov_union = float((torch.cat([v12_top15, new15], 1) == act.unsqueeze(1)).any(1).float().mean())
        out["phases"][ph] = {"cov_v12_15": cov_v12, "cov_new15": cov_new,
                             "cov_union15": cov_union,
                             "delta_cov": cov_new - cov_v12,
                             "delta_ci95": cov_ci, "params": npar}
        del model
    # Deployed wide-pool coverage (v12∪v9 top-15), protocol §4.2.  The gate is
    # per-phase: union coverage must stay within 1pp of that deployed pool.
    wide_pool = {"ban": 0.876, "pick": 0.852}
    out["wide_pool_baseline"] = wide_pool
    out["passes"] = all(
        (v["delta_cov"] >= 0 and v["delta_ci95"][0] >= -0.005 and
         v["cov_union15"] + 0.01 >= wide_pool[ph])
        for ph, v in out["phases"].items())
    B1_OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    print("[B1]", out, flush=True)
    return out


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gate", choices=["b0", "b1", "both"], default="b0")
    ap.add_argument("--mode", choices=["loto", "forward", "both"], default="both")
    ap.add_argument("--folds", nargs="+", default=[lid for lid, _ in TOURNAMENTS])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--val-every", type=int, default=25)
    ap.add_argument("--val-subset", type=int, default=3000,
                    help="fixed subsample of the val tournament used for early stopping")
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--rank-coef", type=float, default=0.2)
    ap.add_argument("--hard-neg-k", type=int, default=8)
    ap.add_argument("--label-shuffle", action="store_true")
    ap.add_argument("--meta", type=Path,
                    default=ROOT / "runs/agent_kpl_v12_patch/hero_meta.npz")
    ap.add_argument("--patch-descriptors", type=Path,
                    default=ROOT / "runs/agent_kpl_v12_patch/patch_descriptors.npz")
    args = ap.parse_args()
    torch.set_num_threads(4)
    t_start = time.time()
    data, league_of, meta = build_foundation_data(args)
    print(f"[data] decisions={meta['n_decisions']} heroes={meta['n_heroes']} "
          f"folds={meta['league_counts']} ({time.time()-t_start:.0f}s)", flush=True)
    modes = ("loto", "forward") if args.mode == "both" else (args.mode,)
    b0 = b0_run(args, data, league_of, meta, modes=modes)
    if args.gate in ("b1", "both"):
        b1_run(args, data, league_of, b0, meta)


if __name__ == "__main__":
    main()
