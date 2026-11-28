"""Re-cluster three-ablation paired deltas by SERIES, not tournament.

Reads raw per-decision Top-3 hit vectors saved by experiment_three_ablations.py
to the `.hits.npz` sidecar (jsonable() strips _hits3 from the JSON report).
Bootstraps over the 842 distinct series for the higher-power CI the user asked
for (the in-script summary uses only 8 tournament clusters).

Usage:
    python scripts/series_bootstrap_summary.py --report reports/three_ablations.json \
        --out reports/three_ablations_series.json
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", type=Path, default=ROOT / "reports/three_ablations.json")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/three_ablations_series.json")
    args = ap.parse_args()

    rep = json.loads(args.report.read_text(encoding="utf-8"))
    sidecar = str(args.report) + ".hits.npz"
    z = np.load(sidecar, allow_pickle=True)
    configs = [c for c in rep["configs"]]

    out = {"protocol": "full-KPL LOTO test decisions, SERIES-cluster bootstrap",
           "configs": configs, "phases": {}}
    all_series = set()
    for phase in ("ban", "pick"):
        phase_out = {}
        for cname in configs:
            if cname == "bc":
                continue
            deltas, sids_all = [], []
            for lid in rep["folds"]:
                hb = z.get(f"{lid}_{phase}_bc")
                hc = z.get(f"{lid}_{phase}_{cname}")
                sids = z.get(f"{lid}_{phase}")
                if hb is None or hc is None or sids is None:
                    continue
                if len(hb) != len(hc) or len(hb) != len(sids):
                    raise SystemExit(f"length mismatch {lid}/{phase}/{cname}")
                deltas.append(np.asarray(hc, dtype=float) - np.asarray(hb, dtype=float))
                sids_all.append(np.asarray(sids, dtype=object))
            if not deltas:
                continue
            d = np.concatenate(deltas)
            sids = np.concatenate(sids_all)
            uniq = np.unique(sids)
            all_series.update(uniq.tolist())
            # group decision indices by series once, then concatenate groups
            groups = [np.flatnonzero(sids == s) for s in uniq]
            sums = np.array([d[g].sum() for g in groups])
            lens = np.array([len(g) for g in groups])
            rng = np.random.default_rng(0)
            n_boot = 3000
            picks = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
            boots = (sums[picks].sum(axis=1) / lens[picks].sum(axis=1))
            boots = boots[np.isfinite(boots)]
            phase_out[cname] = {
                "delta_pp": round(float(d.mean() * 100), 3),
                "ci95_pp": [round(float(np.quantile(boots, 0.025) * 100), 3),
                            round(float(np.quantile(boots, 0.975) * 100), 3)],
                "n_decisions": int(len(d)), "n_series": int(len(uniq)),
                "sign_positive": int((d > 0).sum()),
            }
        out["phases"][phase] = phase_out
    out["n_series_total"] = len(all_series)

    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
