"""Combine per-seed Group DRO result JSONs into a paired multi-seed summary.

Averages each fold/arm metric across seeds, then recomputes paired fold-level
deltas with the same tournament/cutoff cluster bootstrap used by the main
experiment.  No new training is performed.

Usage:
    .venv_llm\\Scripts\\python.exe -I scripts/combine_group_dro_seeds.py \
        reports/group_dro_results_R.json reports/group_dro_results_R_seed43.json \
        reports/group_dro_results_R_seed43_balance.json \
        --out reports/group_dro_results_R_multiseed.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from experiment_group_dro import aggregate, verdict_of  # noqa: E402

METRICS = ("top1", "top3", "log_loss", "mrr", "worst_group_top3", "mean_group_top3", "n_groups")


def mean_eval(evals: list[dict]) -> dict:
    out = {}
    for k in METRICS:
        vals = [e.get(k) for e in evals]
        if all(v is not None for v in vals):
            out[k] = float(np.mean(vals))
        else:
            out[k] = None
    out["groups"] = {}
    for g in evals[0].get("groups", {}):
        vals = [e["groups"].get(g) for e in evals if e.get("groups", {}).get(g)]
        if vals:
            out["groups"][g] = {k: float(np.mean([v[k] for v in vals])) for k in ("top1", "top3", "log_loss", "mrr")}
    out["worst_group_name"] = evals[0].get("worst_group_name")
    out["n"] = int(np.mean([e["n"] for e in evals]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("reports/group_dro_results_multiseed.json"))
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()

    reports = [json.loads(p.read_text(encoding="utf-8")) for p in args.inputs]
    seeds = [r.get("config", {}).get("seed") for r in reports]
    seeds = [s if s is not None else r.get("config", {}).get("seeds") for s, r in zip(seeds, reports)]
    combined = {
        "protocol_doc": "docs/group_dro_protocol.md",
        "created": reports[0].get("created"),
        "seeds_combined": seeds,
        "inputs": [str(p) for p in args.inputs],
        "config": reports[0].get("config", {}),
        "data": reports[0].get("data", {}),
        "folds": {},
        "summary": {},
        "verdict": {},
    }
    for protocol, folds in reports[0].get("folds", {}).items():
        combined["folds"][protocol] = {}
        for name, fold in folds.items():
            arms = {}
            for arm in fold.get("arms", {}):
                evals = [r["folds"][protocol][name]["arms"][arm]["eval"]
                         for r in reports
                         if arm in r.get("folds", {}).get(protocol, {}).get(name, {}).get("arms", {})]
                if not evals:
                    continue
                arms[arm] = {"eval": mean_eval(evals), "n_seeds": len(evals)}
            entry = {k: v for k, v in fold.items() if k != "arms"}
            entry["arms"] = arms
            combined["folds"][protocol][name] = entry
    combined["summary"] = aggregate(combined)
    combined["verdict"] = {p: verdict_of(combined["summary"], p) for p in combined["summary"]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(combined, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(combined["verdict"], ensure_ascii=False, indent=2))
    print(f"wrote {args.out}")

    if args.report:
        import subprocess

        subprocess.run([sys.executable, "-I", "scripts/report_group_dro.py",
                        str(args.out), "--out", str(args.report)], check=True)


if __name__ == "__main__":
    main()
