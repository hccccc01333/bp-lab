"""S10: evaluate 4 scorers on the 6 REAL game-7 blind-pick batch decisions.

Read-only with respect to the existing project.  Writes only under
``reports/bench_blind_real/``:

* ``blind_real_metrics.json`` -- per-batch / per-algorithm metrics, verification,
  summary and explicit limitations;
* ``blind_real_metrics.csv``  -- one flat row per (batch, algorithm).

Protocol (``docs/prereg_s10_blind_g7_real.md``), all metrics are BATCH metrics:
for one side's five simultaneous final heroes T (a set, order ignored) and one
probability vector p over the legal hero set:

* top-5 recall  = |top5(p) intersect T| / 5
* top-10 recall = |top10(p) intersect T| / 5
* mean target probability = (1/5) sum_{h in T} p[h]
* NLL = -(1/5) sum_{h in T} log p[h]

Every scorer has EXACTLY zero mass outside the legal set, so a target hero that
the prereg legal rule excludes (prior-6-game used pool) has p=0.  We therefore
report BOTH the prereg-faithful ``mean_nll_floored_all5`` (log floor 1e-12,
explicitly labelled a floored diagnostic, not an honest likelihood) and
``mean_nll_legal_targets`` (only reachable targets; undefined when none exist).
The number of legal targets and the resulting recall ceiling are printed with
every batch.  No significance test, CI or decision-quality claim is made:
n=6 batches from 3 matches of one event.

Run:  python -B scripts/analyze_blind_real.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.dont_write_bytecode = True  # do not create __pycache__ outside the write scope

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_blind_real_tasks import OUT_DIR, PREREG, build_all  # noqa: E402
from kplbp.bench import algorithms as algos  # noqa: E402
import kplbp.bench.algo_series_dp  # noqa: E402,F401  -- registers blind_g7_batch
from kplbp.bench.tasks import TaskBuilder  # noqa: E402

ALGORITHMS = (
    "blind_g7_batch",
    "recent_window_prior",
    "meta_prior",
    "uniform_legal",
)
LOG_FLOOR = 1e-12
METRICS_JSON = OUT_DIR / "blind_real_metrics.json"
METRICS_CSV = OUT_DIR / "blind_real_metrics.csv"

LIMITATIONS = [
    "n=6 batches from 3 matches of one event: NO significance test, CI, p-value "
    "or winner claim; results are descriptive only.",
    "The prereg legal rule (hero table minus the team's prior-6-game used pool) "
    "excludes most real g7 targets: 23 of 30 target-hero instances are outside "
    "legal support, so top-5 recall is bounded above by 7/30 = 0.2333 on average.",
    "NLL over all 5 targets uses an explicit log floor of 1e-12 because out-of-"
    "support targets have p=0; it is a floored diagnostic, not a proper likelihood.",
    "The opponent's simultaneous five picks are NOT modelled: the legal mask "
    "excludes only the acting team's own used pool, mirrors are allowed, and the "
    "state hides opponent picks.",
    "blind_g7_batch maximises a hand-weighted meta/role synergy proxy, not a "
    "credible win model; recent_window_prior/meta_prior are descriptive "
    "frequencies. No win-rate, decision-quality or deployment claim follows.",
    "Targets are the reconstructed final five-hero SET from battle_player_list; "
    "within-batch order is meaningless and is not used.",
]


def _top_ids(p: np.ndarray, hero_ids: tuple[int, ...], k: int) -> list[int]:
    order = np.argsort(-p, kind="stable")[:k]
    return [int(hero_ids[i]) for i in order]


def _nll_floored(p_targets: np.ndarray) -> float:
    return float(-np.mean(np.log(np.maximum(p_targets, LOG_FLOOR))))


def evaluate_one(
    name: str, task: Any, ctx: algos.AlgorithmContext,
    hero_ids: tuple[int, ...], record: dict[str, Any],
) -> dict[str, Any]:
    """Score one (batch, algorithm) pair and check the scorer contract."""
    p = algos.run_algorithm(name, task, ctx)
    mask = np.asarray(task.legal_mask, dtype=bool)
    targets = list(task.meta["target_hero_ids"])
    pos = {int(h): i for i, h in enumerate(hero_ids)}

    if p.shape != mask.shape:
        raise AssertionError(f"{name}: shape {p.shape} != {mask.shape}")
    illegal_mass = float(p[~mask].sum())
    if illegal_mass != 0.0:
        raise AssertionError(f"{name}: illegal mass {illegal_mass}")
    norm_err = float(abs(float(p.sum()) - 1.0))
    if norm_err > 1e-9:
        raise AssertionError(f"{name}: norm error {norm_err}")
    min_legal = float(p[mask].min())
    if min_legal <= 0.0:
        raise AssertionError(f"{name}: zero/negative legal mass {min_legal}")

    top5 = _top_ids(p, hero_ids, 5)
    top10 = _top_ids(p, hero_ids, 10)
    tset = set(targets)
    hits5 = sorted(tset & set(top5))
    hits10 = sorted(tset & set(top10))
    p_targets = np.array([float(p[pos[h]]) if h in pos else 0.0 for h in targets])
    legal_flags = [bool(mask[pos[h]]) if h in pos else False for h in targets]
    legal_probs = [float(p[pos[h]]) for h, ok in zip(targets, legal_flags) if ok]

    return {
        "algorithm": name,
        "top5_recall": len(hits5) / len(targets),
        "top10_recall": len(hits10) / len(targets),
        "mean_target_prob": float(np.mean(p_targets)),
        "mean_nll_floored_all5": _nll_floored(p_targets),
        "mean_nll_legal_targets": (
            float(-np.mean(np.log(np.asarray(legal_probs)))) if legal_probs else None
        ),
        # Diagnostics, not prereg primary metrics:
        "n_legal_targets": int(sum(legal_flags)),
        "legal_target_top5_hit_rate": (len(hits5) / sum(legal_flags)) if sum(legal_flags) else None,
        "top5_hit_ids": hits5,
        "top10_hit_ids": hits10,
        "top5_ids": top5,
        "top10_ids": top10,
        "contract": {
            "illegal_mass": illegal_mass,
            "norm_error": norm_err,
            "min_legal_prob": min_legal,
            "n_legal_actions": int(mask.sum()),
        },
        "scorer_meta": {
            k: v for k, v in task.meta.items()
            if k.startswith("blind_g7_batch")
        },
    }


def aggregate(per_batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Unweighted means over the six batches (no inference)."""
    out: dict[str, Any] = {}
    for name in ALGORITHMS:
        rows = [b["algorithms"][name] for b in per_batch]
        nll_legal = [r["mean_nll_legal_targets"] for r in rows
                     if r["mean_nll_legal_targets"] is not None]
        hit_legal = [r["legal_target_top5_hit_rate"] for r in rows
                     if r["legal_target_top5_hit_rate"] is not None]
        out[name] = {
            "n_batches": len(rows),
            "mean_top5_recall": float(np.mean([r["top5_recall"] for r in rows])),
            "mean_top10_recall": float(np.mean([r["top10_recall"] for r in rows])),
            "mean_target_prob": float(np.mean([r["mean_target_prob"] for r in rows])),
            "mean_nll_floored_all5": float(np.mean([r["mean_nll_floored_all5"] for r in rows])),
            "mean_nll_legal_targets": (
                float(np.mean(nll_legal)) if nll_legal else None
            ),
            "n_batches_with_legal_targets": len(nll_legal),
            "mean_legal_target_top5_hit_rate": (
                float(np.mean(hit_legal)) if hit_legal else None
            ),
        }
    ceiling = float(np.mean([b["max_achievable_top5_recall"] for b in per_batch]))
    out["_structural_ceiling"] = {
        "mean_max_achievable_top5_recall": ceiling,
        "n_target_instances": sum(b["n_targets"] for b in per_batch),
        "n_legal_target_instances": sum(b["n_legal_targets"] for b in per_batch),
    }
    return out


def _fmt(v: Any) -> str:
    return "n/a" if v is None else f"{v:.4f}"


def print_report(per_batch: list[dict[str, Any]], summary: dict[str, Any],
                 verification: dict[str, Any]) -> None:
    print("=" * 108)
    print(f"S10 REAL blind game-7 batch evaluation | prereg={PREREG} | n=6 batches / 3 matches")
    print("NO significance claims. Simultaneous opponent picks are NOT modelled.")
    print("=" * 108)
    for i, b in enumerate(per_batch, 1):
        header = (
            f"[{i}/6] {b['batch_id']} | targets={b['target_hero_ids']} | "
            f"legal={b['n_legal_actions']} | legal_targets={b['n_legal_targets']}/5 | "
            f"max_top5_recall={b['max_achievable_top5_recall']:.3f}"
        )
        print(f"\n{header}")
        print(f"  {'algorithm':<22}{'top5':>8}{'top10':>8}{'mean_p':>10}"
              f"{'nll_all5*':>12}{'nll_legal':>11}{'hits5':>18}")
        for name in ALGORITHMS:
            r = b["algorithms"][name]
            hits = ",".join(str(h) for h in r["top5_hit_ids"]) or "-"
            print(
                f"  {name:<22}{r['top5_recall']:>8.3f}{r['top10_recall']:>8.3f}"
                f"{r['mean_target_prob']:>10.4f}{r['mean_nll_floored_all5']:>12.4f}"
                f"{_fmt(r['mean_nll_legal_targets']):>11}{hits:>18}"
            )
    print("\n" + "-" * 108)
    print("SUMMARY (unweighted mean over 6 batches; descriptive only)")
    print(f"  {'algorithm':<22}{'top5':>8}{'top10':>8}{'mean_p':>10}"
          f"{'nll_all5*':>12}{'nll_legal':>11}{'n':>4}")
    for name in ALGORITHMS:
        s = summary[name]
        print(
            f"  {name:<22}{s['mean_top5_recall']:>8.3f}{s['mean_top10_recall']:>8.3f}"
            f"{s['mean_target_prob']:>10.4f}{s['mean_nll_floored_all5']:>12.4f}"
            f"{_fmt(s['mean_nll_legal_targets']):>11}{s['n_batches_with_legal_targets']:>4}"
        )
    ceil = summary["_structural_ceiling"]
    print(f"\n  recall ceiling from legal-set rule: mean max top5 recall = "
          f"{ceil['mean_max_achievable_top5_recall']:.4f} "
          f"({ceil['n_legal_target_instances']}/{ceil['n_target_instances']} target heroes reachable)")
    a = summary["blind_g7_batch"]["mean_top5_recall"]
    b = summary["recent_window_prior"]["mean_top5_recall"]
    print(f"  H1 (descriptive): blind_g7_batch top5={a:.3f} vs "
          f"recent_window_prior top5={b:.3f} -> {'>= ' if a >= b else '< '}baseline; "
          f"no significance claim (n=6).")
    print("\nVERIFICATION")
    for k, v in verification.items():
        print(f"  {k}: {v}")
    print("\nWHAT THESE RESULTS CANNOT PROVE")
    for msg in LIMITATIONS:
        print(f"  - {msg}")
    print("  * nll_all5 uses log floor 1e-12; out-of-support targets get p=0.")


def main() -> None:
    builder, tasks, records = build_all()
    if not isinstance(builder, TaskBuilder):  # type guard for the imported helper
        raise TypeError("expected TaskBuilder")
    hero_ids = builder.hero_ids
    ctx = algos.AlgorithmContext(
        table=builder.table,
        hero_ids=hero_ids,
        builder=builder,
        train_cutoff="2026-09-01",
        recent_window_days=60,
    )

    per_batch: list[dict[str, Any]] = []
    illegal_masses: list[float] = []
    norm_errors: list[float] = []
    min_legal_probs: list[float] = []
    for task, rec in zip(tasks, records):
        alg_rows = {}
        for name in ALGORITHMS:
            row = evaluate_one(name, task, ctx, hero_ids, rec)
            alg_rows[name] = row
            illegal_masses.append(row["contract"]["illegal_mass"])
            norm_errors.append(row["contract"]["norm_error"])
            min_legal_probs.append(row["contract"]["min_legal_prob"])
        per_batch.append({
            "batch_id": rec["batch_id"],
            "match_id": rec["match_id"],
            "camp": rec["camp"],
            "team_id": rec["team_id"],
            "target_hero_ids": rec["target_hero_ids"],
            "n_targets": rec["n_targets"],
            "n_legal_actions": rec["n_legal_actions"],
            "n_legal_targets": rec["n_legal_targets"],
            "max_achievable_top5_recall": rec["max_achievable_top5_recall"],
            "algorithms": alg_rows,
        })

    summary = aggregate(per_batch)
    n_inst = summary["_structural_ceiling"]["n_target_instances"]
    n_legal_inst = summary["_structural_ceiling"]["n_legal_target_instances"]
    verification = {
        "n_distributions_checked": len(tasks) * len(ALGORITHMS),
        "max_illegal_mass": max(illegal_masses),
        "max_abs_norm_error": max(norm_errors),
        "min_legal_probability": min(min_legal_probs),
        "targets_outside_legal_support": f"{n_inst - n_legal_inst}/{n_inst}",
        "opponent_picks_modelled": False,
        "legal_set_rule": "hero table minus acting TEAM's heroes from prior 6 battles",
        "side_labels": "camp1=blue, camp2=red; order is a labelling device only",
    }
    if verification["max_illegal_mass"] != 0.0:
        raise AssertionError("illegal heroes present in an output distribution")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": {
            "prereg": PREREG,
            "n_batches": len(per_batch),
            "algorithms": list(ALGORITHMS),
            "metrics": {
                "top5_recall": "|top5(p) ∩ targets| / 5",
                "top10_recall": "|top10(p) ∩ targets| / 5",
                "mean_target_prob": "mean p over all 5 targets (out-of-support -> 0)",
                "mean_nll_floored_all5": "-mean log(max(p, 1e-12)) over all 5 targets",
                "mean_nll_legal_targets": "-mean log p over legal targets only; null if none",
            },
            "no_significance_claims": True,
            "log_floor": LOG_FLOOR,
        },
        "per_batch": per_batch,
        "summary": summary,
        "verification": verification,
        "limitations": LIMITATIONS,
    }
    with METRICS_JSON.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    fields = [
        "batch_id", "match_id", "camp", "team_id", "algorithm",
        "n_targets", "n_legal_actions", "n_legal_targets", "max_achievable_top5_recall",
        "top5_recall", "top10_recall", "mean_target_prob",
        "mean_nll_floored_all5", "mean_nll_legal_targets", "legal_target_top5_hit_rate",
        "top5_hit_ids", "top10_hit_ids", "illegal_mass", "norm_error", "min_legal_prob",
    ]
    with METRICS_CSV.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for b in per_batch:
            for name in ALGORITHMS:
                r = b["algorithms"][name]
                w.writerow({
                    "batch_id": b["batch_id"], "match_id": b["match_id"],
                    "camp": b["camp"], "team_id": b["team_id"], "algorithm": name,
                    "n_targets": b["n_targets"], "n_legal_actions": b["n_legal_actions"],
                    "n_legal_targets": b["n_legal_targets"],
                    "max_achievable_top5_recall": b["max_achievable_top5_recall"],
                    "top5_recall": r["top5_recall"], "top10_recall": r["top10_recall"],
                    "mean_target_prob": r["mean_target_prob"],
                    "mean_nll_floored_all5": r["mean_nll_floored_all5"],
                    "mean_nll_legal_targets": "" if r["mean_nll_legal_targets"] is None
                    else r["mean_nll_legal_targets"],
                    "legal_target_top5_hit_rate": "" if r["legal_target_top5_hit_rate"] is None
                    else r["legal_target_top5_hit_rate"],
                    "top5_hit_ids": "|".join(str(h) for h in r["top5_hit_ids"]),
                    "top10_hit_ids": "|".join(str(h) for h in r["top10_hit_ids"]),
                    "illegal_mass": r["contract"]["illegal_mass"],
                    "norm_error": r["contract"]["norm_error"],
                    "min_legal_prob": r["contract"]["min_legal_prob"],
                })

    print_report(per_batch, summary, verification)
    print(f"\n[write] {METRICS_JSON}")
    print(f"[write] {METRICS_CSV}")


if __name__ == "__main__":
    main()
