"""Downstream test: does opponent desire improve MY ban/pick decisions?

Pipeline (no inference-time leakage):
  1. Train opponent-desire model on TRAIN split (predicts opponent's next action
     from visible prefix only).
  2. Generate desire probability for each candidate in my rows (train/val/test).
     Desire prob is a function of the visible prefix, NOT of the future action.
  3. Append desire prob as a feature to my selector's candidate features.
  4. A/B: control (deployed features) vs +desire, same arch/loss/seeds.
     Compare Top-1/Top-3 on 2026-10 test, paired bootstrap.

If the opponent's desires are useful for my decisions (deny via ban / steal via
pick), my selector's action prediction should improve when it can see them.
"""
from __future__ import annotations
import os
import argparse, copy, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_selector_v27 as v27  # noqa
import evaluate_selector_v31_capabilities as v31  # noqa
import evaluate_selector_v32_phase as v32  # noqa
from opponent_desire import build_opponent_rows, fit_opp, softmax  # noqa

PHASES = {"ban": {0, 2}, "pick": {1, 3}}


def add_desire_feature(rows, desire_rows, desire_scores):
    """Append each candidate's opponent-desire probability to its feature vector."""
    out = []
    for r, dr in zip(rows, desire_rows):
        # dr has same cand order as r (built from same base rows)
        assert dr["cand"] == r["cand"], "candidate mismatch"
        # desire_scores for this row as list aligned to cand
        d = dr["desire_dist"]
        extra = torch.tensor(d, dtype=torch.float32).unsqueeze(1)
        out.append({**r, "x": torch.cat([r["x"], extra], dim=1)})
    return out


def fit_control(model, tr, va, args):
    x,y,pad = v27.pack(tr); vx,vy,vpad = v27.pack(va)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    best=(float('inf'),None); stale=0
    for ep in range(args.epochs):
        model.train(); opt.zero_grad()
        loss = v27.listwise_loss(model(x,pad), y, pad, args.label_smooth)
        loss.backward(); opt.step()
        if ep%5==0:
            model.eval()
            with torch.no_grad(): vl=float(v27.listwise_loss(model(vx,vpad),vy,vpad,args.label_smooth))
            if vl<best[0]: best,stale=(vl,copy.deepcopy(model.state_dict())),0
            else:
                stale+=5
                if stale>=50: break
    if best[1]: model.load_state_dict(best[1])
    model.eval(); return model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--caps", type=Path, default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45])
    ap.add_argument("--phase", choices=["ban","pick","both"], default="both")
    ap.add_argument("--out", type=Path, default=Path("reports/opponent_desire_downstream.json"))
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

    report = {"seeds": args.seeds, "phases": {}}
    phases = [("ban",{0,2}),("pick",{1,3})] if args.phase=="both" else \
             ([("ban",{0,2})] if args.phase=="ban" else [("pick",{1,3})])
    for phase, ps in phases:
        action_kind = "pick" if phase=="pick" else "ban"
        base = {k: v32.build_rows(rows_all[k], data[k], table, ps, phase,
                                  use_caps=(phase=="ban"), caps=caps if phase=="ban" else None,
                                  use_phase=False, prior=None, phase_mode="")
                for k in ("train","val","test")}
        # 1. train desire model on train
        opp = {k: build_opponent_rows(base[k], data[k], action_kind) for k in ("train","val","test")}
        d_in = base["train"][0]["x"].shape[1]
        arch = "attn" if phase=="ban" else "mlp"
        torch.manual_seed(42); np.random.seed(42)
        desire_model = v27.SetAttentionRanker(d_in) if arch=="attn" else v27.MaskedMLP(d_in)
        desire_model = fit_opp(desire_model, opp["train"], opp["val"], args)
        # 2. generate desire distribution over cand for every row
        desire_dist = {}
        for k in ("train","val","test"):
            sc = v27.score_rows("torch", desire_model, opp[k])  # list of arrays aligned to opp[k]
            desire_dist[k] = [softmax(s) for s in sc]
        # 3. build +desire rows
        plus = {}
        for k in ("train","val","test"):
            plus[k] = []
            for r, dist in zip(base[k], desire_dist[k]):
                extra = torch.tensor(dist, dtype=torch.float32).unsqueeze(1)
                plus[k].append({**r, "x": torch.cat([r["x"], extra], dim=1)})
        # 4. A/B
        arms = {}
        for arm, rows in (("control", base), ("plus_desire", plus)):
            all_sc, perseed = [], []
            for sd in args.seeds:
                torch.manual_seed(sd*100+v27.PHASE_SEED_OFFSET[phase]); np.random.seed(sd)
                m = v27.SetAttentionRanker(rows["train"][0]["x"].shape[1]) if arch=="attn" else v27.MaskedMLP(rows["train"][0]["x"].shape[1])
                m = fit_control(m, rows["train"], rows["val"], args)
                sc = v27.score_rows("torch", m, rows["test"])
                all_sc.append(sc)
                h1,h3 = v27.rank_metrics(rows["test"], sc)
                perseed.append({"seed":sd,"top1":float(h1.mean()),"top3":float(h3.mean())})
                print(f"  [{phase}/{arm}] seed {sd}: t1 {h1.mean():.4f} t3 {h3.mean():.4f}", flush=True)
            ens = [np.mean([s[i] for s in all_sc], axis=0) for i in range(len(rows["test"]))]
            e1,e3 = v27.rank_metrics(rows["test"], ens)
            arms[arm] = {"per_seed": perseed, "ens_top1": float(e1.mean()), "ens_top3": float(e3.mean()), "h3": e3.tolist()}
        delta = v27.paired_delta(np.array(arms["control"]["h3"]), np.array(arms["plus_desire"]["h3"]))
        report["phases"][phase] = {
            "arms": {k:{kk:vv for kk,vv in v.items() if kk!="h3"} for k,v in arms.items()},
            "paired_plus_vs_control": delta,
        }
        print(f"  [{phase}] control t3 {arms['control']['ens_top3']:.4f} | +desire t3 {arms['plus_desire']['ens_top3']:.4f} "
              f"| d {delta['delta']*100:+.2f}pp CI [{delta['ci95'][0]*100:+.2f},{delta['ci95'][1]*100:+.2f}]", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
