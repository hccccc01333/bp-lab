"""Candidate-level intent features: inject per-candidate intent match scores.

Different from train_intent_selector.py (aux loss, which failed): here the
intent scores are computed for EVERY candidate from visible prefix state only,
then appended as input features. No action leakage, no auxiliary objective.

For each candidate hero c at a decision, compute (relative to visible state):
  strength    meta_pick[c] percentile rank
  combo       max duo/trio(c, own_picks) percentile
  counter     max counter(c, opp_picks) percentile
  replace     role/cap similarity to strongest banned core
  rolefill    c fills a missing role in own lineup
  break_combo max duo/trio(c, opp_picks) percentile   [ban]
  deny_counter max counter(c, own_picks) percentile   [ban]
  protect     max duo/trio(c, own_picks) percentile   [ban]
  cross_game  c used by opponent earlier in series    [ban]

Then A/B: control (deployed dims) vs +intent features, matched seeds/loss/arch.

Usage
-----
    python -I scripts/train_intent_features_selector.py --seeds 42 43
"""

from __future__ import annotations
import os

import argparse
import copy
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_selector_v27 as v27  # noqa: E402
import evaluate_selector_v31_capabilities as v31  # noqa: E402
import evaluate_selector_v32_phase as v32  # noqa: E402
from evaluate_camp_relation_prior import load_relation_matrices  # noqa: E402
from label_intents import build_series_used  # noqa: E402

INTENT_FEATS = ["strength", "combo", "counter", "replace", "rolefill",
                "break_combo", "deny_counter", "protect", "cross_game"]


def pct_rank_vec(ref: np.ndarray, val: float) -> float:
    return float((ref < val).mean()) if len(ref) else 0.5


def intent_features_for_rows(rows, data, table, counter, duo, trio, hero_role, hero_caps, series_used):
    """Append intent columns to each row's x tensor, matched by row 'di'."""
    meta_pick = np.asarray(table.meta_pick_rate, dtype=float)
    meta_ban = np.asarray(table.meta_ban_rate, dtype=float)
    out = []
    for r in rows:
        i = r["di"]
        kind = data["kinds"][i]
        side = int(data["sides"][i])
        ph = np.asarray(data["prefix_heroes"][i])[: int(data["seq_len"][i])]
        pk = np.asarray(data["prefix_kind"][i])[: int(data["seq_len"][i])]
        ps = np.asarray(data["prefix_side"][i])[: int(data["seq_len"][i])]
        own_p = [int(x) for x, k, s in zip(ph, pk, ps) if k == 1 and s == side]
        opp_p = [int(x) for x, k, s in zip(ph, pk, ps) if k == 1 and s != side]
        opp_b = [int(x) for x, k, s in zip(ph, pk, ps) if k == 0 and s != side]
        mid, gno = data["series_ids"][i], int(data["game_nos"][i])
        prev_used = series_used.get((mid, gno), {})
        opp_prev = prev_used.get("blue" if side == 1 else "red", set())

        # reference arrays for percentile ranking (over all heroes)
        allh = np.arange(len(table.hero_ids))
        combo_ref = np.maximum(duo[:, own_p].max(1), trio[:, own_p].max(1)) if own_p else np.zeros(len(allh))
        ctr_ref = counter[:, opp_p].max(1) if opp_p else np.zeros(len(allh))
        bc_ref = np.maximum(duo[:, opp_p].max(1), trio[:, opp_p].max(1)) if opp_p else np.zeros(len(allh))
        dc_ref = counter[:, own_p].max(1) if own_p else np.zeros(len(allh))

        own_roles = [hero_role.get(h, "") for h in own_p]
        missing = {rr for rr in set(hero_role.values()) if rr and rr not in own_roles}
        # strongest banned core (by meta pick)
        if opp_b:
            best = max(opp_b, key=lambda h: meta_pick[h] if h < len(meta_pick) else 0)
            cb = np.asarray(hero_caps.get(best, np.zeros(8)), dtype=float)
        else:
            best, cb = None, np.zeros(8)

        x = r["x"]  # (n_cand, d)
        cand = r["cand"]
        extra = np.zeros((len(cand), len(INTENT_FEATS)), dtype=np.float32)
        for j, c in enumerate(cand):
            cid = int(c)
            if cid >= len(meta_pick):
                continue
            extra[j, 0] = pct_rank_vec(meta_pick, meta_pick[cid])
            extra[j, 1] = pct_rank_vec(combo_ref, max(duo[cid][own_p].max() if own_p else 0,
                                                      trio[cid][own_p].max() if own_p else 0))
            extra[j, 2] = pct_rank_vec(ctr_ref, counter[cid][opp_p].max() if opp_p else 0)
            if best is not None:
                ca = np.asarray(hero_caps.get(cid, np.zeros(8)), dtype=float)
                sim = float(ca @ cb / (np.linalg.norm(ca) * np.linalg.norm(cb) + 1e-8)) if ca.any() else 0.0
                rm = 1.0 if hero_role.get(cid, "") == hero_role.get(best, "") and hero_role.get(cid, "") else 0.0
                extra[j, 3] = 0.6 * rm + 0.4 * sim
            hid = int(table.hero_ids[cid])
            extra[j, 4] = 1.0 if hero_role.get(hid, "") in missing else 0.0
            extra[j, 5] = pct_rank_vec(bc_ref, max(duo[cid][opp_p].max() if opp_p else 0,
                                                   trio[cid][opp_p].max() if opp_p else 0))
            extra[j, 6] = pct_rank_vec(dc_ref, counter[cid][own_p].max() if own_p else 0)
            extra[j, 7] = pct_rank_vec(combo_ref, max(duo[cid][own_p].max() if own_p else 0,
                                                     trio[cid][own_p].max() if own_p else 0))
            extra[j, 8] = 1.0 if hid in opp_prev else 0.0
        out.append({**r, "x": torch.cat([x, torch.as_tensor(extra)], dim=1)})
    return out


def fit(model, tr, va, args):
    x, y, pad = v27.pack(tr); vx, vy, vpad = v27.pack(va)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    best = (float("inf"), None); stale = 0
    for ep in range(args.epochs):
        model.train(); opt.zero_grad()
        loss = v27.listwise_loss(model(x, pad), y, pad, args.label_smooth)
        loss.backward(); opt.step()
        if ep % 5 == 0:
            model.eval()
            with torch.no_grad():
                vl = float(v27.listwise_loss(model(vx, vpad), vy, vpad, args.label_smooth))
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--caps", type=Path, default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--relations", type=Path, default=Path("data/processed/camp_hero_relations_ui.jsonl"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--phase", choices=["ban", "pick", "both"], default="both")
    ap.add_argument("--out", type=Path, default=Path("reports/intent_features_selector.json"))
    args = ap.parse_args()
    torch.set_num_threads(4)

    class A: pass
    a = A()
    a.meta = Path("runs/agent_kpl_v12_patch/hero_meta.npz")
    a.patch_descriptors = Path("runs/agent_kpl_v12_patch/patch_descriptors.npz")
    a.ranked_meta = Path("data/processed/camp_ranked_meta.npz")
    a.raw_games = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"
    a.train_start, a.train_end = "2026-08-01", "2026-09-01"
    a.val_start, a.val_end = "2026-09-01", "2026-10-01"
    a.test_start, a.test_end = "2026-10-01", "2026-11-01"
    a.label_smooth = 0.0
    data, table = v27.load_splits(a)
    rows_all = torch.load(args.rows_cache, map_location="cpu", weights_only=False)["rows"]["wide"]
    caps, _ = v31.load_caps(args.caps)

    heroes = pd.read_parquet(ROOT / "data/processed/heroes.parquet")
    hero_ids = [int(h) for h in table.hero_ids]
    name_to_id = dict(zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int)))
    counter, duo, trio, _ = load_relation_matrices(args.relations, hero_ids, name_to_id)
    hero_role = {int(r.hero_id): str(r.role) for r in heroes.itertuples(index=False)}
    caps_df = pd.read_csv(args.caps)
    core = ["前排", "开团", "控制", "保护", "爆发", "持续输出", "消耗", "机动"]
    hero_caps = {int(r.hero_id): np.array([float(r[c]) for c in core]) for _, r in caps_df.iterrows()}
    games = pd.read_parquet(ROOT / "data/processed/games.parquet")
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2024-10-01")]
    series_used = build_series_used(games)

    report = {"seeds": args.seeds, "intent_feats": INTENT_FEATS, "phases": {}}
    phases = [("ban", {0, 2}), ("pick", {1, 3})] if args.phase == "both" else \
             [("pick", {1, 3})] if args.phase == "pick" else [("ban", {0, 2})]
    for phase, ps in phases:
        base_rows = {k: v32.build_rows(rows_all[k], data[k], table, ps, phase,
                                       use_caps=(phase == "ban"), caps=caps if phase == "ban" else None,
                                       use_phase=False, prior=None, phase_mode="")
                     for k in ("train", "val", "test")}
        int_rows = {k: intent_features_for_rows(base_rows[k], data[k], table, counter, duo, trio,
                                                 hero_role, hero_caps, series_used)
                    for k in ("train", "val", "test")}
        d0 = base_rows["train"][0]["x"].shape[1]
        d1 = int_rows["train"][0]["x"].shape[1]
        arch = "attn" if phase == "ban" else "mlp"
        print(f"[{phase}] dim {d0} -> {d1}", flush=True)

        arms = {}
        for arm, rows in (("control", base_rows), ("intent_feat", int_rows)):
            d_in = rows["train"][0]["x"].shape[1]
            all_scores, per_seed = [], []
            for sd in args.seeds:
                torch.manual_seed(sd * 100 + v27.PHASE_SEED_OFFSET[phase])
                np.random.seed(sd)
                model = v27.SetAttentionRanker(d_in) if arch == "attn" else v27.MaskedMLP(d_in)
                model = fit(model, rows["train"], rows["val"], args)
                sc = v27.score_rows("torch", model, rows["test"])
                all_scores.append(sc)
                h1, h3 = v27.rank_metrics(rows["test"], sc)
                per_seed.append({"seed": sd, "top1": float(h1.mean()), "top3": float(h3.mean())})
                print(f"  [{phase}/{arm}] seed {sd}: t1 {h1.mean():.4f} t3 {h3.mean():.4f}", flush=True)
            ens = [np.mean([s[i] for s in all_scores], axis=0) for i in range(len(rows["test"]))]
            e1, e3 = v27.rank_metrics(rows["test"], ens)
            arms[arm] = {"per_seed": per_seed, "ens_top1": float(e1.mean()), "ens_top3": float(e3.mean()),
                         "ens_h3": e3.tolist()}
        delta = v27.paired_delta(np.array(arms["control"]["ens_h3"]), np.array(arms["intent_feat"]["ens_h3"]))
        report["phases"][phase] = {"d0": d0, "d1": d1, "arms": {k: {kk: vv for kk, vv in v.items() if kk != "ens_h3"}
                                                               for k, v in arms.items()},
                                   "paired_vs_control": delta}
        print(f"  [{phase}] control {arms['control']['ens_top3']:.4f} | intent_feat {arms['intent_feat']['ens_top3']:.4f} | "
              f"d {delta['delta']*100:+.2f}pp CI [{delta['ci95'][0]*100:+.2f},{delta['ci95'][1]*100:+.2f}]", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
