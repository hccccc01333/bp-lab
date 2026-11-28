"""Paired evaluation: official bp_list order vs archived list order.

The sequence BC/PPO pipeline replays archived lists in template order.  For the
127 games with an official ``bp_list`` we can rebuild the true prefix and score
the same frozen agent twice:

* ``archive``: prefix and target reconstructed from the four archived lists
  (the protocol used by ``train_bc_seq.py`` / ``train_seq_ppo.py``);
* ``true``: prefix and target taken from the official chronological actions.

The comparison is paired: same games, same model, two playbacks.  The absolute
level is only a hold-out estimate when the games fall outside the model's
training window; the useful quantity is the delta on slots where the two
orders disagree.

Usage:
    python scripts/evaluate_true_sequence.py
    python scripts/evaluate_true_sequence.py --mode seq --out reports/eval_true_seq.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kplbp.env.draft import DraftState, build_sequence  # noqa: E402
from kplbp.paths import GAMES_PARQUET, REPORTS_DIR, SOURCE_RAW_BATTLES  # noqa: E402
from shadow_common import load_seq_runtime, load_table, rank_of  # noqa: E402

PHASE_NAMES = {0: "ban1", 1: "pick1", 2: "ban2", 3: "pick2"}
SIDES = ("blue", "red")


def read_payload(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def payload_actions(data: dict) -> list[dict]:
    actions: list[dict] = []
    for item in data.get("bp_list") or []:
        try:
            actions.append(
                {
                    "side": "blue" if int(item["camp"]) == 1 else "red",
                    "kind": "pick" if int(item.get("is_ban_or_pick", 0)) == 1 else "ban",
                    "hero_id": int(item["hero_id"]),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    return actions


def archive_slots(row, sequence: list[tuple[str, str]]) -> list[int]:
    lists = {
        ("ban", "blue"): [int(h) for h in row.bans_blue],
        ("ban", "red"): [int(h) for h in row.bans_red],
        ("pick", "blue"): [int(h) for h in row.picks_blue],
        ("pick", "red"): [int(h) for h in row.picks_red],
    }
    used = {(kind, side): 0 for kind in ("ban", "pick") for side in SIDES}
    out: list[int] = []
    for kind, side in sequence:
        i = used[(kind, side)]
        if i >= len(lists[(kind, side)]):
            raise ValueError("short list")
        out.append(lists[(kind, side)][i])
        used[(kind, side)] = i + 1
    return out


def build_context(row, games: pd.DataFrame) -> dict:
    series = games[games["match_id"].astype(str) == str(row.match_id)].sort_values("game_no")
    prior = series[series["game_no"] < int(row.game_no)]
    used: dict[str, set[int]] = defaultdict(set)
    for prev in prior.itertuples(index=False):
        used[str(prev.blue_team_id)].update(int(h) for h in prev.picks_blue)
        used[str(prev.red_team_id)].update(int(h) for h in prev.picks_red)
    return {
        "bo": int(row.bo) if not pd.isna(row.bo) else 7,
        "game_index": int(row.game_no),
        "series_score_blue": 0 if pd.isna(row.series_score_blue_before) else int(row.series_score_blue_before),
        "series_score_red": 0 if pd.isna(row.series_score_red_before) else int(row.series_score_red_before),
        "blue_used": used[str(row.blue_team_id)],
        "red_used": used[str(row.red_team_id)],
    }


def make_state(table, context: dict, sequence: list[tuple[str, str]]) -> DraftState:
    return DraftState(
        hero_table=table,
        rules_ban_count=5,
        fearless=True,
        sequence_template="kpl",
        bo=context["bo"],
        game_index=context["game_index"],
        series_score_blue=context["series_score_blue"],
        series_score_red=context["series_score_red"],
        blue_used=set(context["blue_used"]),
        red_used=set(context["red_used"]),
    )


def replay(runtime, table, context: dict, sequence: list[tuple[str, str]], actions: list[dict]) -> list[dict]:
    """Score one playback; actions must match the template skeleton."""
    state = make_state(table, context, sequence)
    rows: list[dict] = []
    for step, act in enumerate(actions):
        if state.done:
            raise ValueError(f"extra action at step {step}")
        if act["side"] != state.current_side or act["kind"] != state.current_action:
            raise ValueError(f"skeleton mismatch at step {step}")
        ranking = runtime.topk(state, k=None)
        hero_id = int(act["hero_id"])
        rank = rank_of(ranking, hero_id)
        if rank is None:
            raise ValueError(f"hero {hero_id} illegal at step {step}")
        prob = next(item["prob"] for item in ranking if int(item["hero_id"]) == hero_id)
        rows.append(
            {
                "step": step,
                "phase": PHASE_NAMES.get(state._phase_index(), "unknown"),
                "side": act["side"],
                "kind": act["kind"],
                "hero_id": hero_id,
                "rank": rank,
                "prob": float(prob),
                "top1": int(ranking[0]["hero_id"]),
            }
        )
        state.apply_hero_id(hero_id)
    if not state.done:
        raise ValueError("incomplete replay")
    return rows


def log_prob(p: float) -> float:
    return float(np.log(max(float(p), 1e-12)))


def metrics(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    ranks = np.asarray([r["rank"] for r in rows], dtype=float)
    probs = np.asarray([r["prob"] for r in rows], dtype=float)
    return {
        "n": len(rows),
        "top1": float((ranks == 1).mean()),
        "top3": float((ranks <= 3).mean()),
        "log_loss": float(-np.log(np.clip(probs, 1e-12, 1.0)).mean()),
        "mrr": float((1.0 / ranks).mean()),
    }


def subset(rows: list[dict], **filters) -> dict:
    out = rows
    for key, value in filters.items():
        out = [r for r in out if r.get(key) == value]
    return metrics(out)


def find_pairs(true_slots: list[int], archived: list[int], sequence: list[tuple[str, str]]) -> list[dict]:
    """Same-team double-pick blocks whose two heroes are swapped."""
    pairs: list[dict] = []
    for side in SIDES:
        side_steps = [i for i, (kind, s) in enumerate(sequence) if kind == "pick" and s == side]
        for a, b in pairwise(side_steps):
            if b != a + 1:
                continue
            if archived[a] == true_slots[b] and archived[b] == true_slots[a] and archived[a] != archived[b]:
                pairs.append(
                    {
                        "slots": [a, b],
                        "clean_first": true_slots[:a] == archived[:a],
                        "true": [true_slots[a], true_slots[b]],
                        "archive": [archived[a], archived[b]],
                    }
                )
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sealed", type=Path, default=Path("runs/shadow/2026110601_g3_jdgblue/sealed.json"))
    parser.add_argument("--raw-dir", type=Path, default=SOURCE_RAW_BATTLES)
    parser.add_argument("--games", type=Path, default=GAMES_PARQUET)
    parser.add_argument("--mode", choices=("v7", "seq", "ppo"), default="v7")
    parser.add_argument("--seq-checkpoint", type=Path, default=None, help="evaluate a custom SeqDraftPolicy")
    parser.add_argument("--hero-meta", type=Path, default=None, help="hero_meta.npz for a custom checkpoint")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-games", type=int, default=0)
    parser.add_argument("--out", type=Path, default=REPORTS_DIR / "eval_true_sequence.json")
    args = parser.parse_args()

    torch.set_num_threads(1)
    sealed = json.loads(args.sealed.read_text(encoding="utf-8"))
    model = sealed["model"]
    seq_cfg = model["seq"]
    weights, temperature = seq_cfg["weights"], float(seq_cfg["temperature"])
    if args.mode == "seq":
        weights, temperature = [1.0, 1.0, 1.0, 1.0], float(seq_cfg["temperature"])
    elif args.mode == "ppo":
        weights, temperature = [0.0, 0.0, 0.0, 0.0], float(model["temperature"])

    mode = args.mode
    seq_path = Path(seq_cfg["path"])
    seq2_path = Path(seq_cfg["seq2"]) if seq_cfg.get("seq2") else None
    meta_path = Path(model["hero_meta"]) if model.get("hero_meta") else None
    if args.seq_checkpoint is not None:
        mode = "custom"
        seq_path = args.seq_checkpoint
        seq2_path = None
        weights = [1.0, 1.0, 1.0, 1.0]
        temperature = args.temperature if args.temperature is not None else 1.0
        meta_path = args.hero_meta or (args.seq_checkpoint.parent / "hero_meta.npz")
        if not meta_path.exists():
            raise SystemExit(f"hero meta not found for custom checkpoint: {meta_path}")

    table = load_table(meta_path=meta_path)
    runtime = load_seq_runtime(
        Path(model["ppo"]),
        seq_path,
        table,
        tuple(weights),
        temperature,
        seq2_path=seq2_path,
    )

    games = pd.read_parquet(args.games)
    by_battle = {str(b): row for b, row in zip(games["battle_id"], games.itertuples(index=False))}
    sequence = build_sequence(5)

    records: list[dict] = []
    skipped = {"unmatched": 0, "short": 0, "skeleton": 0, "archive_short": 0, "hero_set": 0, "illegal": 0}
    skipped_games: list[dict] = []
    files = sorted(args.raw_dir.glob("*.json"))
    if args.max_games:
        files = files[: args.max_games]

    for path in files:
        data = read_payload(path).get("data") or {}
        battle_id = str(data.get("battle_id") or path.stem)
        row = by_battle.get(battle_id)
        if row is None:
            skipped["unmatched"] += 1
            continue
        actions = payload_actions(data)
        if len(actions) != len(sequence):
            skipped["short"] += 1
            continue
        if [(a["kind"], a["side"]) for a in actions] != sequence:
            skipped["skeleton"] += 1
            continue
        try:
            archived = archive_slots(row, sequence)
        except ValueError:
            skipped["archive_short"] += 1
            continue
        true_slots = [a["hero_id"] for a in actions]
        archive_lists = {
            ("ban", "blue"): [int(h) for h in row.bans_blue],
            ("ban", "red"): [int(h) for h in row.bans_red],
            ("pick", "blue"): [int(h) for h in row.picks_blue],
            ("pick", "red"): [int(h) for h in row.picks_red],
        }
        true_lists = {(kind, side): [] for kind, side in archive_lists}
        for act in actions:
            true_lists[(act["kind"], act["side"])].append(act["hero_id"])
        if any(sorted(true_lists[k]) != sorted(archive_lists[k]) for k in archive_lists):
            skipped["hero_set"] += 1
            continue

        context = build_context(row, games)
        archive_actions = [
            {"kind": kind, "side": side, "hero_id": h} for (kind, side), h in zip(sequence, archived)
        ]
        try:
            archive_rows = replay(runtime, table, context, sequence, archive_actions)
            true_rows = replay(runtime, table, context, sequence, actions)
        except ValueError as exc:
            skipped["illegal"] += 1
            skipped_games.append({"battle_id": battle_id, "reason": str(exc)[:160]})
            continue

        pairs = find_pairs(true_slots, archived, sequence)
        for pair in pairs:
            if not pair["clean_first"]:
                continue
            # Same pre-block state, two candidate labels: compare their
            # probabilities in the identical distribution.  This comparison is
            # confounded by hero identity (the two heroes differ in role/meta);
            # the pair log-likelihood below controls for it.
            a = pair["slots"][0]
            state = make_state(table, context, sequence)
            for hid in archived[:a]:
                state.apply_hero_id(int(hid))
            ranking = runtime.topk(state, k=None)
            prob_by_hero = {int(item["hero_id"]): float(item["prob"]) for item in ranking}
            pair["p_archive_first"] = prob_by_hero.get(pair["archive"][0])
            pair["p_true_first"] = prob_by_hero.get(pair["true"][0])
            pair["top1_archive_first"] = int(rank_of(ranking, pair["archive"][0]) == 1)
            pair["top1_true_first"] = int(rank_of(ranking, pair["true"][0]) == 1)

            # Likelihood of the same two heroes under the two orders.  The
            # products cover both heroes, so hero popularity cancels.
            i, j = pair["slots"]
            pair["loglik_archive"] = log_prob(archive_rows[i]["prob"]) + log_prob(archive_rows[j]["prob"])
            pair["loglik_true"] = log_prob(true_rows[i]["prob"]) + log_prob(true_rows[j]["prob"])
            pair["loglik_delta"] = pair["loglik_archive"] - pair["loglik_true"]

        records.append(
            {
                "battle_id": battle_id,
                "date": str(row.date),
                "game_no": int(row.game_no),
                "archive": archive_rows,
                "true": true_rows,
                "pairs": pairs,
                "clean_pairs": [p for p in pairs if "p_archive_first" in p],
            }
        )

    archive_all = [r for rec in records for r in rec["archive"]]
    true_all = [r for rec in records for r in rec["true"]]
    swapped_slots = {rec["battle_id"]: [p["slots"] for p in rec["pairs"]] for rec in records}
    archive_swapped = [
        row
        for rec in records
        for step, row in enumerate(rec["archive"])
        if any(step in pair for pair in swapped_slots[rec["battle_id"]])
    ]
    true_swapped = [
        row
        for rec in records
        for step, row in enumerate(rec["true"])
        if any(step in pair for pair in swapped_slots[rec["battle_id"]])
    ]

    pairs = [p for rec in records for p in rec["clean_pairs"]]
    first_probs = {
        "n": len(pairs),
        "mean_p_archive": float(np.mean([p["p_archive_first"] for p in pairs])) if pairs else None,
        "mean_p_true": float(np.mean([p["p_true_first"] for p in pairs])) if pairs else None,
        "archive_preferred_rate": float(np.mean([p["p_archive_first"] > p["p_true_first"] for p in pairs])) if pairs else None,
        "top1_archive": float(np.mean([p["top1_archive_first"] for p in pairs])) if pairs else None,
        "top1_true": float(np.mean([p["top1_true_first"] for p in pairs])) if pairs else None,
        "note": "Confounded by hero identity: the two labels are different heroes.",
    }
    deltas = [p["loglik_delta"] for p in pairs]
    if deltas:
        from scipy.stats import binomtest

        wins = int(sum(d > 0 for d in deltas))
        pair_loglik = {
            "n": len(deltas),
            "mean_delta": float(np.mean(deltas)),
            "median_delta": float(np.median(deltas)),
            "archive_preferred_rate": wins / len(deltas),
            "sign_test_p": float(binomtest(wins, len(deltas), 0.5).pvalue),
            "note": "log P(pair | archive order) - log P(pair | true order); heroes cancel.",
        }
    else:
        pair_loglik = {"n": 0}

    flip_total = flip_after = 0
    steps_total = steps_after = 0
    for rec in records:
        first_swap = min((pair[0] for pair in swapped_slots[rec["battle_id"]]), default=len(sequence))
        for step, (a, t) in enumerate(zip(rec["archive"], rec["true"])):
            same = a["top1"] == t["top1"]
            flip_total += int(not same)
            steps_total += 1
            if step >= first_swap:
                flip_after += int(not same)
                steps_after += 1

    report = {
        "schema": "kpl-bp-paired-order-eval-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "sealed": str(args.sealed),
            "raw_dir": str(args.raw_dir),
            "mode": mode,
            "seq_checkpoint": str(seq_path),
            "hero_meta": str(meta_path) if meta_path else None,
            "weights": weights,
            "temperature": temperature,
            "games": len(records),
        },
        "coverage": {"files": len(files), "skipped": skipped, "skipped_games": skipped_games},
        "date_range": {
            "min": min((rec["date"] for rec in records), default=None),
            "max": max((rec["date"] for rec in records), default=None),
        },
        "archive_playback": metrics(archive_all),
        "true_playback": metrics(true_all),
        "swapped_slots": {
            "games": sum(1 for rec in records if rec["pairs"]),
            "n": len(archive_swapped),
            "archive_playback": metrics(archive_swapped),
            "true_playback": metrics(true_swapped),
            "same_state_first_slot": first_probs,
            "pair_loglik": pair_loglik,
        },
        "prediction_flips": {
            "overall": flip_total / steps_total if steps_total else None,
            "before_first_swap": (flip_total - flip_after) / (steps_total - steps_after) if steps_total > steps_after else None,
            "after_first_swap": flip_after / steps_after if steps_after else None,
            "n_steps": steps_total,
        },
        "by_phase": {
            phase: {
                "archive": subset(archive_all, phase=phase),
                "true": subset(true_all, phase=phase),
            }
            for phase in PHASE_NAMES.values()
        },
        "by_kind": {
            kind: {
                "archive": subset(archive_all, kind=kind),
                "true": subset(true_all, kind=kind),
            }
            for kind in ("ban", "pick")
        },
        "notes": [
            (
                "Paired diagnostic on the 127 official bp_list games; absolute accuracy is not a hold-out estimate "
                "when the games fall inside the model's training window."
            ),
            "same_state_first_slot compares the two candidate heroes at an identical pre-block state.",
        ],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "mode": mode,
                "games": len(records),
                "archive": report["archive_playback"],
                "true": report["true_playback"],
                "swapped": report["swapped_slots"],
                "flips": report["prediction_flips"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"[eval] wrote {args.out}")


if __name__ == "__main__":
    main()
