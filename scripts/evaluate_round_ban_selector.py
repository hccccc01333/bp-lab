"""A1: round-specific ban rate as a selector feature (preregistered).

Pre-registration: docs/prereg_round_ban_selector.md (written before running).

A/B test: control vs +round_ban feature, sharing arch/loss/seeds/data split.
Feature = firstRoundBanRate / secondRoundBanRate from Tianyuan trends m5,
taken as-of the decision date (strictly earlier), all 134 heroes x 558 days.
Only BAN decisions are H1; PICK is H3 (expected negative control).

Reuses marginal_gain_selector.py framework exactly (v27 loaders/rankers,
v32 build_rows, series_level_ci paired cluster bootstrap), only the feature
source and fields change.

Outputs: reports/round_ban_a1.json / .md
"""
from __future__ import annotations
import os
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_selector_v27 as v27  # noqa
import evaluate_selector_v31_capabilities as v31  # noqa
import evaluate_selector_v32_phase as v32  # noqa
from series_level_ci import paired_cluster_delta  # noqa

PHASES = {"ban": {0, 2}, "pick": {1, 3}}
TRENDS_DIR = ROOT / "data/raw/tianyuan/2026-11-19/heroes"


def build_round_ban_lookup(mode="m5"):
    """hero -> sorted [(date, firstRoundBanRate, secondRoundBanRate)] from trends."""
    out = {}
    for f in TRENDS_DIR.glob(f"*/trends_{mode}.json"):
        hid = int(f.parent.name)
        d = json.loads(f.read_text(encoding="utf-8"))
        out[hid] = sorted((str(x["date"]),
                           float(x.get("firstRoundBanRate") or 0),
                           float(x.get("secondRoundBanRate") or 0))
                          for x in (d.get("trends") or []))
    return out


def asof_rate(hist, date, idx):
    """last observation with d < date (strictly prior) to avoid same-day leakage."""
    if not hist:
        return 0.0, 0.0
    valid = [x for x in hist if x[0] < date]
    if not valid:
        return 0.0, 0.0
    return valid[-1][idx], 1.0


def add_round_ban(rows, data, lookup):
    """Append 4 features per candidate: frb, frb_avail, srb, srb_avail."""
    dates = data.get("dates")
    out = []
    for r in rows:
        di = r["di"]
        gd = str(dates[di])[:10] if dates is not None else "2026-11-01"
        extra = np.zeros((len(r["cand"]), 4), dtype=np.float32)
        for k, c in enumerate(r["cand"]):
            hist = lookup.get(int(c))
            frb, fa = asof_rate(hist, gd, 1)
            srb, sa = asof_rate(hist, gd, 2)
            extra[k] = [frb, fa, srb, sa]
        out.append({**r, "x": torch.cat([r["x"], torch.tensor(extra, dtype=torch.float32)], dim=1)})
    return out


def fit(model, tr, va, args):
    # Use v27's batched fit (mini-batch when table is large) to stay within the
    # limited local memory; the attention ranker on the ban arm OOMs full-batch.
    return v27.fit_torch(model, tr, va, args, batch_size=64)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--caps", type=Path, default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--phase", choices=["ban", "pick", "both"], default="both",
                    help="Run scope only; does not change any preregistered criterion.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45])
    ap.add_argument("--out", type=Path, default=Path("reports/round_ban_a1.json"))
    args = ap.parse_args()
    torch.set_num_threads(1)

    class A: pass
    a = A(); a.meta = Path("runs/agent_kpl_v12_patch/hero_meta.npz")
    a.patch_descriptors = Path("runs/agent_kpl_v12_patch/patch_descriptors.npz")
    a.ranked_meta = Path("data/processed/camp_ranked_meta.npz")
    # Local machines without the external KPL source use the empty placeholder;
    # v29np drops the player context, so empty == real context (see
    # report_selector_window_sweep.py and marginal_gain_selector.py convention).
    ext = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"
    a.raw_games = ext if ext.exists() else Path("data/processed/_empty_prematch.jsonl")
    a.train_start, a.train_end = "2026-08-01", "2026-09-01"
    a.val_start, a.val_end = "2026-09-01", "2026-10-01"
    a.test_start, a.test_end = "2026-10-01", "2026-11-01"
    a.label_smooth = 0.0

    data, table = v27.load_splits(a)
    rows_all = torch.load(args.rows_cache, map_location="cpu", weights_only=False)["rows"]["wide"]
    caps, _ = v31.load_caps(args.caps)
    lookup = build_round_ban_lookup("m5")
    print(f"[rb] round-ban lookup: {len(lookup)} heroes", flush=True)

    report = {"seeds": args.seeds, "split": {"test": "2026-10-01~2026-11-01"}, "phases": {}}
    run_phases = PHASES if args.phase == "both" else {args.phase: PHASES[args.phase]}
    for phase, ps in run_phases.items():
        base = {k: v32.build_rows(rows_all[k], data[k], table, ps, phase,
                                  use_caps=(phase == "ban"), caps=caps if phase == "ban" else None,
                                  use_phase=False, prior=None, phase_mode="")
                for k in ("train", "val", "test")}
        plus = {k: add_round_ban(base[k], data[k], lookup) for k in ("train", "val", "test")}
        # coverage: fraction of test decisions with >=1 available round-ban value
        cov = []
        for r in plus["test"]:
            # added columns are [frb, frb_avail, srb, srb_avail] at the tail
            frb_avail = r["x"][:, -3]
            cov.append(float((frb_avail > 0).any()))
        coverage = float(np.mean(cov))
        arch = "attn" if phase == "ban" else "mlp"
        ser_test = [str(data["test"]["series_ids"][r["di"]]) for r in base["test"]]
        arms = {}
        for arm, rows in (("control", base), ("plus_round_ban", plus)):
            allsc = []; perseed = []
            for sd in args.seeds:
                torch.manual_seed(sd * 100 + v27.PHASE_SEED_OFFSET[phase]); np.random.seed(sd)
                m = v27.SetAttentionRanker(rows["train"][0]["x"].shape[1]) if arch == "attn" \
                    else v27.MaskedMLP(rows["train"][0]["x"].shape[1])
                m = fit(m, rows["train"], rows["val"], args)
                sc = v27.score_rows("torch", m, rows["test"]); allsc.append(sc)
                h1, h3 = v27.rank_metrics(rows["test"], sc)
                perseed.append({"seed": sd, "top1": float(h1.mean()), "top3": float(h3.mean())})
                print(f"  [{phase}/{arm}] seed {sd}: t1 {h1.mean():.4f} t3 {h3.mean():.4f}", flush=True)
            ens = [np.mean([s[i] for s in allsc], axis=0) for i in range(len(rows["test"]))]
            e1, e3 = v27.rank_metrics(rows["test"], ens)
            arms[arm] = {"per_seed": perseed, "ens_top1": float(e1.mean()), "ens_top3": float(e3.mean()), "h3": e3}
        byser_c = defaultdict(list); byser_a = defaultdict(list)
        for s, h in zip(ser_test, arms["control"]["h3"]): byser_c[s].append(h)
        for s, h in zip(ser_test, arms["plus_round_ban"]["h3"]): byser_a[s].append(h)
        common = sorted(set(byser_c) & set(byser_a))
        delta = paired_cluster_delta([np.array(byser_c[s]) for s in common],
                                     [np.array(byser_a[s]) for s in common], seed=20261123)
        signs = [round(p["top3"] - c["top3"], 6)
                 for c, p in zip(arms["control"]["per_seed"], arms["plus_round_ban"]["per_seed"])]
        report["phases"][phase] = {
            "coverage": coverage,
            "arms": {k: {kk: vv for kk, vv in v.items() if kk != "h3"} for k, v in arms.items()},
            "paired_series_delta": delta, "per_seed_signs": signs,
            "sign_positive": sum(1 for x in signs if x > 0),
        }
        print(f"  [{phase}] control t3 {arms['control']['ens_top3']:.4f} | +roundban t3 "
              f"{arms['plus_round_ban']['ens_top3']:.4f} | series d {delta['delta']*100:+.2f}pp "
              f"CI [{delta['ci95'][0]*100:+.2f},{delta['ci95'][1]*100:+.2f}] signs {sum(1 for x in signs if x>0)}/{len(signs)}",
              flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
