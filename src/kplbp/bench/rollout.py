"""Free-running full-series rollout evaluation for HoKDraftBench v0 T03.

Why this module exists
----------------------
The standard benchmark path scores each decision against the *true* prefix
(teacher forcing).  Protocol §4.3 T03 instead requires an autoregressive
rollout from an empty board: at each hand the algorithm sees only the state it
has itself produced, and its own top-1 action is applied before the next hand.

Key correctness points
----------------------
* The rollout starts from ``game_tasks[0].state.clone()`` — step 0, empty
  picks/bans, but with the correct series-wide ``blue_used`` / ``red_used``
  pools inherited from earlier games of the same series (fearless draft).
* At every hand the true hero is used *only* as the scoring label.  If a prior
  model deviation made the true hero illegal, the step is marked
  ``expert_legal=False`` and scored as a miss (top1=top3=0, NLL=log(n_legal))
  rather than being silently dropped.  Both all-step and expert-legal-only
  aggregates are reported so the off-policy mass is visible.
* Sequence-level diagnostics (protocol §4.3) are computed per game:
  full-sequence exact match, longest matching prefix, illegal-action count,
  illegal probability-mass violations, and candidate coverage (mean legal-set
  size over the full hero pool).

No datum is published here: all outputs are internal reports under
``reports/hokdraftbench_v0/`` and remain `TBD / 需确认` for release.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from kplbp.bench.algorithms import AlgorithmContext, run_algorithm
from kplbp.bench.metrics import ece, score_decision
from kplbp.bench.tasks import DecisionTask

EVENT_COLUMNS = (
    "algorithm", "decision_id", "game_id", "series_id", "league_id", "split", "phase",
    "side", "hand_index", "bo", "ban_count", "order_source",
    "expert_legal", "step_is_prefix_match",
    "top1", "top3", "top5", "nll", "brier", "confidence", "entropy",
    "illegal_mask_violations", "legal_mass_error", "latency_ms",
    "predicted_hero_id", "true_hero_id",
)

SEQUENCE_COLUMNS = (
    "algorithm", "game_id", "series_id", "league_id", "n_steps",
    "full_match", "prefix_len", "prefix_frac", "prefix_match_rate",
    "n_illegal_actions", "illegal_mass_violations", "candidate_coverage",
    "expert_legal_rate", "top1", "top3", "nll", "order_source",
)


def group_games(tasks: Sequence[DecisionTask]) -> dict[tuple[str, int], list[DecisionTask]]:
    """Group decision tasks by (series, game) and sort each game by hand index."""
    grouped: dict[tuple[str, int], list[DecisionTask]] = defaultdict(list)
    for task in tasks:
        grouped[(str(task.series_id), int(task.game_index))].append(task)
    for key in grouped:
        grouped[key].sort(key=lambda t: int(t.hand_index))
    return grouped


def _rollout_task(template: DecisionTask, state: Any, hand_index: int) -> DecisionTask:
    """Clone a decision task but swap in the model-induced state and mask."""
    return DecisionTask(
        spec=template.spec,
        decision_id=f"{template.decision_id}-rollout",
        series_id=template.series_id,
        league_id=template.league_id,
        side=state.current_side,
        phase=state.current_action,
        game_index=template.game_index,
        hand_index=hand_index,
        bo=template.bo,
        ban_count=template.ban_count,
        as_of_date=template.as_of_date,
        snapshot_date=template.snapshot_date,
        expert_hero_id=template.expert_hero_id,
        expert_index=template.expert_index,
        legal_mask=state.legal_mask().copy(),
        state=state.clone(),
        meta={
            **template.meta,
            "horizon": "full_series",
            "free_running": True,
        },
    )


def _argmax_legal(probs: np.ndarray, mask: np.ndarray) -> int:
    """Greedy in-support action; never returns an illegal index."""
    legal = np.flatnonzero(mask)
    if len(legal) == 0:
        raise ValueError("empty legal set during rollout")
    return int(legal[int(np.argmax(probs[legal]))])


def _miss_metrics(n_legal: int) -> dict[str, float]:
    """Neutral fallback when the true hero is illegal under the rolled state."""
    nll = float(np.log(max(n_legal, 2)))
    return {
        "top1": 0.0, "top3": 0.0, "top5": 0.0,
        "nll": nll, "brier": 1.0, "confidence": 1.0 / max(n_legal, 2),
        "entropy": float(np.log(max(n_legal, 2))),
    }


def rollout_games(
    tasks: Sequence[DecisionTask],
    algo_names: Sequence[str],
    ctx: AlgorithmContext,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run free-running rollout for every game and return events + sequences.

    The returned triple is ``(events, sequences, diagnostics)``.  ``events``
    conform to :data:`EVENT_COLUMNS`; ``sequences`` to :data:`SEQUENCE_COLUMNS`.
    """
    grouped = group_games(tasks)
    events: list[dict[str, Any]] = []
    sequences: list[dict[str, Any]] = []

    for (series_id, game_index), game_tasks in sorted(grouped.items()):
        if not game_tasks:
            continue
        template0 = game_tasks[0]
        order_source = str(template0.meta.get("order", "reconstructed_from_sets"))
        game_id = f"{series_id}-g{game_index}"
        n_steps = len(game_tasks)

        for algo in algo_names:
            state = template0.state.clone()
            true_ids: list[int] = []
            pred_ids: list[int] = []
            step_events: list[dict[str, Any]] = []
            prefix_len = 0
            expert_legal_count = 0
            illegal_mass_total = 0.0
            coverage_sum = 0.0

            for hand_index, template in enumerate(game_tasks):
                if state.done:
                    break
                roll_task = _rollout_task(template, state, hand_index)
                mask = roll_task.legal_mask
                n_legal = int(mask.sum())
                t0 = __import__("time").perf_counter()
                probs = run_algorithm(algo, roll_task, ctx)
                latency = (__import__("time").perf_counter() - t0) * 1000.0

                probs = np.asarray(probs, dtype=np.float64)
                pred_idx = _argmax_legal(probs, mask)
                pred_hid = int(ctx.hero_ids[pred_idx])
                true_hid = int(template.expert_hero_id)
                true_ids.append(true_hid)
                pred_ids.append(pred_hid)

                expert_legal = bool(mask[template.expert_index]) and (
                    int(ctx.hero_ids[template.expert_index]) == true_hid
                )
                if expert_legal:
                    expert_legal_count += 1
                    m = score_decision(probs, mask, template.expert_index, latency)
                else:
                    m = _miss_metrics(n_legal)
                    m["illegal_mask_violations"] = float(np.count_nonzero(probs[~mask] > 1e-12))
                    m["legal_mass_error"] = float(abs(float(probs[mask].sum()) - 1.0))
                    m["latency_ms"] = float(latency)

                illegal_mass_total += float(m["illegal_mask_violations"])
                coverage_sum += n_legal / max(ctx.n_heroes, 1)
                step_match = bool(pred_hid == true_hid)
                if step_match and prefix_len == hand_index:
                    prefix_len += 1

                step_events.append({
                    "algorithm": algo,
                    "decision_id": roll_task.decision_id,
                    "game_id": game_id,
                    "series_id": series_id,
                    "league_id": template.league_id,
                    "split": template.spec.split,
                    "phase": roll_task.phase,
                    "side": roll_task.side,
                    "hand_index": hand_index,
                    "bo": template.bo,
                    "ban_count": template.ban_count,
                    "order_source": order_source,
                    "expert_legal": int(expert_legal),
                    "step_is_prefix_match": int(step_match),
                    **m,
                    "predicted_hero_id": pred_hid,
                    "true_hero_id": true_hid,
                })

                state.apply(pred_idx)

            events.extend(step_events)
            n_pred = len(pred_ids)
            n_true = len(true_ids)
            full_match = int(n_pred == n_true and all(a == b for a, b in zip(pred_ids, true_ids)))
            prefix_rate = float(prefix_len / max(n_true, 1))
            n_illegal = sum(
                1 for e in step_events if e["illegal_mask_violations"] > 1e-12
            )
            seq = {
                "algorithm": algo,
                "game_id": game_id,
                "series_id": series_id,
                "league_id": template0.league_id,
                "n_steps": n_true,
                "full_match": full_match,
                "prefix_len": prefix_len,
                "prefix_frac": prefix_rate,
                "prefix_match_rate": float(
                    np.mean([e["step_is_prefix_match"] for e in step_events])
                ) if step_events else float("nan"),
                "n_illegal_actions": n_illegal,
                "illegal_mass_violations": illegal_mass_total,
                "candidate_coverage": coverage_sum / max(len(step_events), 1),
                "expert_legal_rate": expert_legal_count / max(len(step_events), 1),
                "top1": float(np.mean([e["top1"] for e in step_events])) if step_events else float("nan"),
                "top3": float(np.mean([e["top3"] for e in step_events])) if step_events else float("nan"),
                "nll": float(np.mean([e["nll"] for e in step_events])) if step_events else float("nan"),
                "order_source": order_source,
            }
            sequences.append(seq)

    diagnostics = {
        "n_games": len(grouped),
        "n_rollout_events": len(events),
        "n_sequence_rows": len(sequences),
        "free_running": True,
        "policy": "greedy argmax over legal mask at each hand",
        "off_policy_rule": "true hero illegal under rolled state -> miss, recorded via expert_legal",
        "sequence_level_metrics": list(SEQUENCE_COLUMNS),
    }
    return events, sequences, diagnostics


def to_event_frame(events: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(list(events), columns=EVENT_COLUMNS)


def to_sequence_frame(sequences: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(list(sequences), columns=SEQUENCE_COLUMNS)


def sequence_summary(sequences: pd.DataFrame) -> dict[str, Any]:
    """Aggregate sequence rows into per-algorithm overall metrics."""
    out: dict[str, Any] = {}
    for algo, g in sequences.groupby("algorithm", sort=True):
        out[str(algo)] = {
            "n_games": int(len(g)),
            "full_match_rate": float(g["full_match"].mean()),
            "prefix_len_mean": float(g["prefix_len"].mean()),
            "prefix_frac_mean": float(g["prefix_frac"].mean()),
            "prefix_match_rate": float(g["prefix_match_rate"].mean()),
            "n_illegal_actions": float(g["n_illegal_actions"].sum()),
            "illegal_mass_violations": float(g["illegal_mass_violations"].sum()),
            "candidate_coverage": float(g["candidate_coverage"].mean()),
            "expert_legal_rate": float(g["expert_legal_rate"].mean()),
            "top1": float(g["top1"].mean()),
            "top3": float(g["top3"].mean()),
            "nll": float(g["nll"].mean()),
        }
    return out


def write_frames(
    events: pd.DataFrame,
    sequences: pd.DataFrame,
    out_dir: str | Path,
    stem: str,
) -> dict[str, Path]:
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    paths = {
        "per_decision": d / f"bench_{stem}_rollout_per_decision.csv",
        "per_game": d / f"bench_{stem}_rollout_per_game.csv",
    }
    events.to_csv(paths["per_decision"], index=False, encoding="utf-8")
    sequences.to_csv(paths["per_game"], index=False, encoding="utf-8")
    return paths
