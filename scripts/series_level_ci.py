"""Series-level bootstrap for selector metrics — correct statistical unit.

The dataset is BO1/3/5/7: one big match (match_id/series) = one "game" in the
domain sense.  Prior evaluation resampled 3,300 individual BP hands, treating
4 games of the same series as independent (pseudo-replication).  This inflates
sample size and shrinks confidence intervals.

This script recomputes the deployed selector's Top-1/Top-3 with bootstrap at the
SERIES level (41 test series), and contrasts with the hand-level bootstrap.

Also provides series-clustered A/B: paired_delta at series level for candidate
comparisons (used by the next steps).
"""
from __future__ import annotations
import os
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_selector_v27 as v27  # noqa
import evaluate_selector_v31_capabilities as v31  # noqa
import evaluate_selector_v32_phase as v32  # noqa

PHASES = {"ban": {0, 2}, "pick": {1, 3}}


def cluster_bootstrap(per_cluster, n_boot=5000, seed=0):
    """per_cluster: list of arrays, each cluster's values. Bootstrap clusters."""
    rng = np.random.default_rng(seed)
    K = len(per_cluster)
    means = []
    for _ in range(n_boot):
        idx = rng.integers(0, K, K)
        vals = np.concatenate([per_cluster[i] for i in idx])
        means.append(vals.mean())
    return np.array(means)


def paired_cluster_delta(base_clusters, after_clusters, n_boot=5000, seed=0):
    """Paired bootstrap at cluster level: diff per cluster, resample clusters."""
    rng = np.random.default_rng(seed)
    diffs = [np.asarray(a) - np.asarray(b) for a, b in zip(after_clusters, base_clusters)]
    K = len(diffs)
    ds = []
    for _ in range(n_boot):
        idx = rng.integers(0, K, K)
        ds.append(np.concatenate([diffs[i] for i in idx]).mean())
    all_d = np.concatenate(diffs)
    return {"delta": float(all_d.mean()),
            "ci95": [float(np.quantile(ds, .025)), float(np.quantile(ds, .975))],
            "n_clusters": K, "n_hands": int(sum(len(d) for d in diffs))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--caps", type=Path, default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out", type=Path, default=Path("reports/series_level_ci.json"))
    args = ap.parse_args()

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
    deck = data["test"]
    # map each row to series and game_no
    series_of = [str(deck["series_ids"][r["di"]]) for r in rows_all["test"]]
    game_of = [int(deck["game_nos"][r["di"]]) for r in rows_all["test"]]

    report = {"n_series": len(set(series_of)), "n_hands": len(series_of), "phases": {}}
    for phase, ps in PHASES.items():
        rows = v32.build_rows(rows_all["test"], deck, table, ps, phase,
                              use_caps=(phase == "ban"), caps=caps if phase == "ban" else None,
                              use_phase=False, prior=None, phase_mode="")
        # re-derive series mapping for the phase-filtered rows
        ser = [str(deck["series_ids"][r["di"]]) for r in rows]
        ckpt = Path("runs/selector_v29_ens_ban.pt") if phase == "ban" else Path("runs/selector_v29np_ens_pick.pt")
        scores = v32.score_v31(ckpt, rows, phase)
        h1, h3 = v27.rank_metrics(rows, scores)

        # cluster by series
        by_series = defaultdict(list)
        for s, a1, a3 in zip(ser, h1, h3):
            by_series[s].append((a1, a3))
        clusters1 = [np.array([x[0] for x in v]) for v in by_series.values()]
        clusters3 = [np.array([x[1] for x in v]) for v in by_series.values()]

        boot_s1 = cluster_bootstrap(clusters1, args.n_boot)
        boot_s3 = cluster_bootstrap(clusters3, args.n_boot)
        # hand-level bootstrap for contrast
        hand_ci1 = v27.boot_ci(h1, args.n_boot)
        hand_ci3 = v27.boot_ci(h3, args.n_boot)

        entry = {
            "n_series": len(by_series), "n_hands": len(h1),
            "top1": float(h1.mean()), "top3": float(h3.mean()),
            "top1_ci_hand": hand_ci1, "top1_ci_series": [float(np.quantile(boot_s1,.025)), float(np.quantile(boot_s1,.975))],
            "top3_ci_hand": hand_ci3, "top3_ci_series": [float(np.quantile(boot_s3,.025)), float(np.quantile(boot_s3,.975))],
            "top1_ci_width_hand": hand_ci1[1]-hand_ci1[0],
            "top1_ci_width_series": float(np.quantile(boot_s1,.975)-np.quantile(boot_s1,.025)),
            "top3_ci_width_hand": hand_ci3[1]-hand_ci3[0],
            "top3_ci_width_series": float(np.quantile(boot_s3,.975)-np.quantile(boot_s3,.025)),
        }
        report["phases"][phase] = entry
        print(f"[{phase}] top3 {h3.mean():.4f} | hand CI width {entry['top3_ci_width_hand']:.4f} "
              f"| series CI width {entry['top3_ci_width_series']:.4f} "
              f"(x{entry['top3_ci_width_series']/entry['top3_ci_width_hand']:.2f}) "
              f"series CI [{entry['top3_ci_series'][0]:.4f},{entry['top3_ci_series'][1]:.4f}]", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
