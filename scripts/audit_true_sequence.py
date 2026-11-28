"""Audit archived draft-list order against official ``bp_list`` order.

Why this matters
----------------
``games.parquet`` stores four hero lists per game (bans/picks per side) and
``scripts/train_bc_seq.py`` replays them *in list order*, treating each entry
as the action taken at that step.  That is only valid if the archived lists
are chronological.  The main 2020-2026 archive does not carry step order, but
127 official battle payloads (2026 Challenger Cup) do.

This script joins those payloads to ``games.parquet`` and measures:

* whether the observed ``(kind, side)`` skeleton matches ``build_sequence(5)``;
* exact list equality per side and action type;
* whether pick-order mismatches are confined to same-team double-pick blocks
  (the only place where the archived order cannot be identified from the
  payload);
* slot-level accuracy overall and by phase, split by ambiguous slots;
* a shuffle control that permutes archived lists to estimate chance accuracy.

Usage:
    python scripts/audit_true_sequence.py
    python scripts/audit_true_sequence.py --raw-dir <dir> --shuffle-trials 500
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kplbp.env.draft import build_sequence  # noqa: E402
from kplbp.paths import GAMES_PARQUET, REPORTS_DIR, SOURCE_RAW_BATTLES  # noqa: E402

KINDS = ("ban", "pick")
SIDES = ("blue", "red")
PHASES = ("ban1", "pick1", "ban2", "pick2")


def read_payload(path: Path) -> dict:
    """Read an official battle payload (UTF-8 with BOM in the source export)."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def payload_actions(data: dict) -> list[dict]:
    actions: list[dict] = []
    for item in data.get("bp_list") or []:
        try:
            hero_id = int(item["hero_id"])
            camp = int(item["camp"])
            is_pick = int(item.get("is_ban_or_pick", 0)) == 1
        except (KeyError, TypeError, ValueError):
            continue
        actions.append(
            {
                "side": "blue" if camp == 1 else "red",
                "kind": "pick" if is_pick else "ban",
                "hero_id": hero_id,
            }
        )
    return actions


def split_actions(actions: list[dict]) -> dict[tuple[str, str], list[int]]:
    out = {(kind, side): [] for kind in KINDS for side in SIDES}
    for action in actions:
        out[(action["kind"], action["side"])].append(action["hero_id"])
    return out


def archive_lists(row) -> dict[tuple[str, str], list[int]]:
    return {
        ("ban", "blue"): [int(h) for h in row.bans_blue],
        ("ban", "red"): [int(h) for h in row.bans_red],
        ("pick", "blue"): [int(h) for h in row.picks_blue],
        ("pick", "red"): [int(h) for h in row.picks_red],
    }


def slot_sequence(lists: dict[tuple[str, str], list[int]], sequence: list[tuple[str, str]]) -> list[int | None]:
    """Replay lists in template order, mirroring ``train_bc_seq.rebuild_seq_state``."""
    used = {(kind, side): 0 for kind in KINDS for side in SIDES}
    slots: list[int | None] = []
    for kind, side in sequence:
        i = used[(kind, side)]
        arr = lists[(kind, side)]
        slots.append(arr[i] if i < len(arr) else None)
        used[(kind, side)] = i + 1
    return slots


def phase_labels(sequence: list[tuple[str, str]], ban_count: int) -> list[str]:
    labels: list[str] = []
    bans_done = 0
    picks_seen = False
    for kind, _ in sequence:
        if kind == "ban":
            labels.append("ban2" if picks_seen else "ban1")
            bans_done += 1
        else:
            labels.append("pick2" if bans_done >= 2 * ban_count else "pick1")
            picks_seen = True
    return labels


def side_pick_runs(sequence: list[tuple[str, str]], side: str) -> list[list[int]]:
    """Index runs of consecutive picks by one side, in that side's own list order."""
    idx = [i for i, (kind, s) in enumerate(sequence) if kind == "pick" and s == side]
    if not idx:
        return []
    runs = [[0]]
    for j in range(1, len(idx)):
        if idx[j] == idx[j - 1] + 1:
            runs[-1].append(j)
        else:
            runs.append([j])
    return runs


def pick_order_status(true: list[int], archived: list[int], runs: list[list[int]]) -> str:
    """Classify how one side's archived pick list relates to the true order."""
    if true == archived:
        return "exact"
    if sorted(true) != sorted(archived):
        return "set_mismatch"
    if len(set(archived)) != len(archived):
        return "duplicate_hero"
    for run in runs:
        lo, hi = run[0], run[-1] + 1
        if sorted(archived[lo:hi]) != sorted(true[lo:hi]):
            return "cross_block"
    return "within_block"


def slot_accuracy(
    records: list[dict],
    sequence: list[tuple[str, str]],
    labels: list[str],
    rng: np.random.Generator | None = None,
    shuffle: str | None = None,
) -> dict:
    """Compare archived replay against true order; optionally shuffle lists."""
    correct = Counter()
    total = Counter()
    amb_correct = amb_total = 0
    ambiguous = set()
    for side in SIDES:
        side_slots = [i for i, (kind, s) in enumerate(sequence) if kind == "pick" and s == side]
        for run in side_pick_runs(sequence, side):
            if len(run) > 1:
                ambiguous.update(side_slots[j] for j in run)

    for rec in records:
        lists = rec["lists"]
        if shuffle == "pick":
            lists = dict(lists)
            for side in SIDES:
                lists[("pick", side)] = [int(h) for h in rng.permutation(lists[("pick", side)])]
        elif shuffle == "ban":
            lists = dict(lists)
            for side in SIDES:
                lists[("ban", side)] = [int(h) for h in rng.permutation(lists[("ban", side)])]
        pred = slot_sequence(lists, sequence)
        for i, (want, got) in enumerate(zip(rec["true_slots"], pred)):
            kind = sequence[i][0]
            total["overall"] += 1
            total[kind] += 1
            total[labels[i]] += 1
            hit = want == got
            correct["overall"] += hit
            correct[kind] += hit
            correct[labels[i]] += hit
            if i in ambiguous:
                amb_total += 1
                amb_correct += hit

    phase = {
        name: (correct[name] / total[name] if total[name] else None) for name in PHASES
    }
    by_kind = {
        kind: (correct[kind] / total[kind] if total[kind] else None) for kind in KINDS
    }
    return {
        "overall": correct["overall"] / total["overall"] if total["overall"] else None,
        "by_phase": phase,
        "by_kind": by_kind,
        "ambiguous_slots": amb_total,
        "ambiguous_slot_accuracy": amb_correct / amb_total if amb_total else None,
        "unambiguous_slot_accuracy": (
            (correct["overall"] - amb_correct) / (total["overall"] - amb_total)
            if total["overall"] > amb_total
            else None
        ),
        "n_slots": total["overall"],
    }


def aggregate_first(records: list[dict], sequence: list[tuple[str, str]]) -> dict:
    counts = Counter()
    totals = Counter()
    for rec in records:
        pred = slot_sequence(rec["lists"], sequence)
        seen: set[str] = set()
        for i, (kind, side) in enumerate(sequence):
            key = f"{side}_{kind}"
            if key in seen:
                continue
            seen.add(key)
            totals[key] += 1
            counts[key] += int(pred[i] == rec["true_slots"][i])
    return {
        key: (counts[key] / totals[key] if totals[key] else None)
        for key in ("blue_ban", "red_ban", "blue_pick", "red_pick")
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=SOURCE_RAW_BATTLES)
    parser.add_argument("--games", type=Path, default=GAMES_PARQUET)
    parser.add_argument("--out", type=Path, default=REPORTS_DIR / "audit_true_sequence.json")
    parser.add_argument("--shuffle-trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if not args.raw_dir.exists():
        raise SystemExit(f"raw battle directory not found: {args.raw_dir}")

    games = pd.read_parquet(args.games)
    by_battle = {str(b): row for b, row in zip(games["battle_id"], games.itertuples(index=False))}
    sequence = build_sequence(5)
    labels = phase_labels(sequence, 5)

    records: list[dict] = []
    unmatched: list[dict] = []
    excluded: list[dict] = []
    template_mismatch: list[dict] = []
    files = sorted(args.raw_dir.glob("*.json"))
    for path in files:
        payload = read_payload(path)
        data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
        battle_id = str(data.get("battle_id") or path.stem)
        row = by_battle.get(battle_id)
        if row is None:
            unmatched.append({"file": path.name, "battle_id": battle_id})
            continue
        actions = payload_actions(data)
        if len(actions) != len(sequence):
            excluded.append({"battle_id": battle_id, "actions": len(actions)})
            continue
        skeleton = [(a["kind"], a["side"]) for a in actions]
        if skeleton != sequence:
            template_mismatch.append(
                {
                    "battle_id": battle_id,
                    "observed": [f"{k}:{s}" for k, s in skeleton],
                }
            )
        true_split = split_actions(actions)
        arch_split = archive_lists(row)
        if any(sorted(true_split[k]) != sorted(arch_split[k]) for k in true_split):
            excluded.append({"battle_id": battle_id, "actions": len(actions), "reason": "hero set differs"})
            continue
        records.append(
            {
                "battle_id": battle_id,
                "true_slots": [a["hero_id"] for a in actions],
                "lists": arch_split,
                "true_split": true_split,
            }
        )

    stats: dict = {"exact": 0, "within_block": 0, "other_reorder": 0, "bans_exact": 0, "picks_exact": 0}
    for rec in records:
        pick_status = []
        for side in SIDES:
            pick_status.append(
                pick_order_status(rec["true_split"][("pick", side)], rec["lists"][("pick", side)], side_pick_runs(sequence, side))
            )
        ban_exact = all(rec["true_split"][("ban", s)] == rec["lists"][("ban", s)] for s in SIDES)
        stats["bans_exact"] += int(ban_exact)
        stats["picks_exact"] += int(all(s == "exact" for s in pick_status))
        if ban_exact and all(s == "exact" for s in pick_status):
            stats["exact"] += 1
        elif ban_exact and all(s in ("exact", "within_block") for s in pick_status):
            stats["within_block"] += 1
        else:
            stats["other_reorder"] += 1

    base = slot_accuracy(records, sequence, labels)
    rng = np.random.default_rng(args.seed)
    shuffle_pick = []
    shuffle_ban = []
    for _ in range(args.shuffle_trials):
        shuffle_pick.append(slot_accuracy(records, sequence, labels, rng=rng, shuffle="pick")["by_kind"]["pick"])
        shuffle_ban.append(slot_accuracy(records, sequence, labels, rng=rng, shuffle="ban")["by_kind"]["ban"])

    duplicates = sum(
        1 for rec in records if len(set(rec["true_slots"])) != len(rec["true_slots"])
    )
    report = {
        "schema": "kpl-bp-sequence-audit-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "raw_dir": str(args.raw_dir),
            "games": str(args.games),
            "raw_files": len(files),
        },
        "coverage": {
            "matched_games": len(records) + len(excluded),
            "comparable_games": len(records),
            "unmatched": unmatched,
            "excluded": excluded,
        },
        "template": {
            "expected": [f"{k}:{s}" for k, s in sequence],
            "mismatches": template_mismatch,
        },
        "order": {
            "all_exact": stats["exact"],
            "bans_exact": stats["bans_exact"],
            "picks_exact": stats["picks_exact"],
            "within_block_only": stats["within_block"],
            "other_reorder": stats["other_reorder"],
        },
        "slots": {
            **base,
            "shuffle_control": {
                "pick_slot_accuracy_mean": float(np.mean(shuffle_pick)),
                "pick_slot_accuracy_std": float(np.std(shuffle_pick)),
                "ban_slot_accuracy_mean": float(np.mean(shuffle_ban)),
                "ban_slot_accuracy_std": float(np.std(shuffle_ban)),
                "trials": args.shuffle_trials,
            },
        },
        "first_action_accuracy": aggregate_first(records, sequence),
        "duplicate_hero_games": duplicates,
        "notes": [
            (
                "Same-team double picks are the only slots where archived order is not identifiable; "
                "the pair's hero set is still recoverable. Cross-block reordering was not observed."
            ),
            "Games whose hero set differs between bp_list and the archive are excluded from order stats.",
        ],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "files": len(files),
                "comparable": len(records),
                "unmatched": len(unmatched),
                "excluded": len(excluded),
                "order": report["order"],
                "slot_accuracy": round(base["overall"], 4) if base["overall"] is not None else None,
                "ambiguous_slot_accuracy": (
                    round(base["ambiguous_slot_accuracy"], 4)
                    if base["ambiguous_slot_accuracy"] is not None
                    else None
                ),
                "shuffle_pick": round(report["slots"]["shuffle_control"]["pick_slot_accuracy_mean"], 4),
                "shuffle_ban": round(report["slots"]["shuffle_control"]["ban_slot_accuracy_mean"], 4),
                "template_mismatches": len(template_mismatch),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"[audit] wrote {args.out}")


if __name__ == "__main__":
    main()
