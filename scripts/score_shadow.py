"""Score a real BP against a frozen shadow prediction.

Verifies the seal (model/hero-table hashes), replays the actual draft, and
reports Top-1/Top-3/LogLoss/MRR overall and by phase, plus the strictly
pre-registered first-ban predictions.

Usage:
    python scripts/score_shadow.py --sealed runs/shadow/<id>/sealed.json \
        --bp-json runs/shadow/<id>/bp.json
    # backtest against a KPL game already in games.parquet:
    python scripts/score_shadow.py --sealed runs/shadow/test/sealed.json \
        --battle-id 123456 --allow-code-drift
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kplbp.env.draft import DraftState  # noqa: E402
from kplbp.paths import GAMES_PARQUET, REPORTS_DIR  # noqa: E402
from shadow_common import (  # noqa: E402
    apply_lineup_context,
    canonical_hash,
    code_hashes,
    load_agent,
    load_seq_runtime,
    load_table,
    rank_of,
    sha256_file,
    topk,
)

PHASE_NAMES = {0: "ban1", 1: "pick1", 2: "ban2", 3: "pick2"}


def load_bp_json(path: Path) -> tuple[list[dict], dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return payload, {}
    if "actions" in payload:
        return payload["actions"], payload
    raise SystemExit("bp json must be a list or an object with 'actions'")


def actions_from_battle_id(battle_id: str) -> tuple[list[dict], dict]:
    games = pd.read_parquet(GAMES_PARQUET)
    sub = games[games["battle_id"].astype(str) == str(battle_id)]
    if sub.empty:
        raise SystemExit(f"battle_id {battle_id} not found")
    row = sub.iloc[0]
    if int(row["ban_count"]) != 5:
        raise SystemExit("only 5-ban games are supported")
    from kplbp.env.draft import HeroTable
    from shadow_common import hero_ids_from_spec

    heroes = pd.read_parquet(Path("data/processed/heroes.parquet"))
    table = HeroTable.from_frame(heroes, hero_ids_from_spec())
    rules = sealed.get("rules") or {}
    state = DraftState(
        hero_table=table,
        rules_ban_count=int(rules.get("ban_count", 5)),
        fearless=bool(rules.get("fearless", False)),
        sequence_template=str(rules.get("sequence", "kpl")),
        bo=int(rules.get("bo", 1)),
        game_index=int(rules.get("game_index", 1)),
        series_score_blue=int(rules.get("series_score_blue", 0)),
        series_score_red=int(rules.get("series_score_red", 0)),
        blue_used=set(int(h) for h in rules.get("blue_used", [])),
        red_used=set(int(h) for h in rules.get("red_used", [])),
    )
    bans = {"blue": [int(x) for x in row["bans_blue"]], "red": [int(x) for x in row["bans_red"]]}
    picks = {"blue": [int(x) for x in row["picks_blue"]], "red": [int(x) for x in row["picks_red"]]}
    idx = {"bans_blue": 0, "bans_red": 0, "picks_blue": 0, "picks_red": 0}
    actions = []
    for kind, side in state.sequence:
        arr = bans if kind == "ban" else picks
        i = idx[f"{'bans' if kind == 'ban' else 'picks'}_{side}"]
        if i >= len(arr[side]):
            raise SystemExit("short BP arrays")
        hid = arr[side][i]
        idx[f"{'bans' if kind == 'ban' else 'picks'}_{side}"] += 1
        actions.append({"side": side, "kind": kind, "hero_id": hid})
        state.apply_hero_id(hid)
    meta = {
        "battle_id": str(battle_id),
        "match_id": str(row.get("match_id", "")),
        "game_no": int(row.get("game_no", 0)),
        "blue_team": str(row.get("blue_team", "")),
        "red_team": str(row.get("red_team", "")),
        "date": str(row.get("date", "")),
    }
    return actions, meta


def metrics(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    ranks = np.array([r["rank"] for r in rows], dtype=np.float64)
    probs = np.array([r["prob"] for r in rows], dtype=np.float64)
    return {
        "n": len(rows),
        "top1": float((ranks == 1).mean()),
        "top3": float((ranks <= 3).mean()),
        "log_loss": float(-np.log(np.clip(probs, 1e-12, 1.0)).mean()),
        "mrr": float((1.0 / ranks).mean()),
    }


def subset(rows: list[dict], key: str, value) -> dict:
    return metrics([r for r in rows if r.get(key) == value])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sealed", type=Path, required=True)
    parser.add_argument("--bp-json", type=Path, default=None)
    parser.add_argument("--battle-id", default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--allow-mismatch", action="store_true")
    parser.add_argument("--allow-code-drift", action="store_true")
    args = parser.parse_args()
    if (args.bp_json is None) == (args.battle_id is None):
        raise SystemExit("provide exactly one of --bp-json / --battle-id")

    sealed = json.loads(args.sealed.read_text(encoding="utf-8"))
    expected_seal = sealed.pop("sealed_sha256", None)
    actual_seal = canonical_hash(sealed)
    checks = {
        "seal": expected_seal == actual_seal,
        "ppo": sha256_file(Path(sealed["model"]["ppo"])) == sealed["model"]["ppo_sha256"],
        "bc": sha256_file(Path(sealed["model"]["bc"])) == sealed["model"]["bc_sha256"],
    }
    dapan_cfg = sealed["model"].get("dapan")
    if dapan_cfg:
        checks["dapan"] = sha256_file(Path(dapan_cfg["path"])) == dapan_cfg["sha256"]
    seq_cfg = sealed["model"].get("seq")
    if seq_cfg:
        checks["seq"] = sha256_file(Path(seq_cfg["path"])) == seq_cfg["sha256"]
        if seq_cfg.get("seq2"):
            checks["seq2"] = sha256_file(Path(seq_cfg["seq2"])) == seq_cfg["seq2_sha256"]
    if not args.allow_code_drift:
        checks["code"] = code_hashes() == sealed["code"]["sha256"]
    if not all(checks.values()) and not args.allow_mismatch:
        raise SystemExit(f"seal verification failed: {checks}")

    table = load_table(
        dapan_path=Path(dapan_cfg["path"]) if dapan_cfg else None,
        dapan_segment=dapan_cfg["segment"] if dapan_cfg else "match",
        dapan_weight=dapan_cfg["weight"] if dapan_cfg else 0.4,
        meta_path=Path(sealed["model"]["hero_meta"]) if sealed["model"].get("hero_meta") else None,
    )
    table_hash = canonical_hash(
        {
            "hero_ids": [int(h) for h in table.hero_ids],
            "meta_pick": [float(x) for x in table.meta_pick_rate],
            "meta_ban": [float(x) for x in table.meta_ban_rate],
            "roles": [[float(x) for x in row] for row in table.role_onehot],
        }
    )
    checks["hero_table"] = table_hash == sealed["hero_table"]["sha256"]
    if not checks["hero_table"] and not args.allow_mismatch:
        raise SystemExit("hero table changed since freeze")

    runtime = None
    policy = None
    if seq_cfg:
        runtime = load_seq_runtime(
            Path(sealed["model"]["ppo"]),
            Path(seq_cfg["path"]),
            table,
            seq_cfg["weights"],
            seq_cfg["temperature"],
            seq2_path=Path(seq_cfg["seq2"]) if seq_cfg.get("seq2") else None,
        )
    else:
        policy = load_agent(
            Path(sealed["model"]["ppo"]),
            Path(sealed["model"]["bc"]),
            sealed["model"]["phase_weights"],
            sealed["model"]["temperature"],
        )
    apply_lineup_context(runtime, sealed.get("context"))

    if args.bp_json is not None:
        actions, bp_meta = load_bp_json(args.bp_json)
    else:
        actions, bp_meta = actions_from_battle_id(args.battle_id)

    rules = sealed.get("rules") or {}
    state = DraftState(
        hero_table=table,
        rules_ban_count=int(rules.get("ban_count", 5)),
        fearless=bool(rules.get("fearless", False)),
        sequence_template=str(rules.get("sequence", "kpl")),
        bo=int(rules.get("bo", 1)),
        game_index=int(rules.get("game_index", 1)),
        series_score_blue=int(rules.get("series_score_blue", 0)),
        series_score_red=int(rules.get("series_score_red", 0)),
        blue_used=set(int(h) for h in rules.get("blue_used", [])),
        red_used=set(int(h) for h in rules.get("red_used", [])),
    )
    rows = []
    for step, act in enumerate(actions):
        if state.done:
            raise SystemExit(f"extra action at step {step}")
        if str(act.get("side")) != state.current_side or str(act.get("kind")) != state.current_action:
            raise SystemExit(
                f"action {step} order mismatch: got {act.get('side')}/{act.get('kind')}, "
                f"expected {state.current_side}/{state.current_action}"
            )
        hid = int(act["hero_id"])
        obs = state.observe()
        ranking = runtime.topk(state, k=None) if runtime is not None else topk(policy, obs, table, k=None)
        rank = rank_of(ranking, hid)
        if rank is None:
            raise SystemExit(f"hero {hid} is not legal at step {step}")
        prob = next(item["prob"] for item in ranking if int(item["hero_id"]) == hid)
        rows.append(
            {
                "step": step,
                "phase": PHASE_NAMES.get(state._phase_index(), "unknown"),
                "side": state.current_side,
                "kind": state.current_action,
                "hero_id": hid,
                "hero": ranking[rank - 1]["hero"],
                "rank": rank,
                "prob": prob,
                "top3": ranking[:3],
            }
        )
        state.apply_hero_id(hid)

    sealed_metrics = {}
    blue_pred = sealed["predictions"]["blue_first_ban"]
    if actions:
        blue_rank = rank_of(blue_pred, int(actions[0]["hero_id"]))
        sealed_metrics["blue_first_ban"] = {
            "hit": blue_rank is not None,
            "rank": blue_rank,
            "top3": blue_pred,
        }
    red_pred = sealed["predictions"].get("red_first_ban_after") or {}
    if len(actions) > 1:
        key = str(int(actions[0]["hero_id"]))
        branch = red_pred.get(key)
        if branch:
            red_rank = rank_of(branch, int(actions[1]["hero_id"]))
            sealed_metrics["red_first_ban_after_blue"] = {
                "hit": red_rank is not None,
                "rank": red_rank,
                "blue_ban": int(actions[0]["hero_id"]),
                "top3": branch,
            }

    result = {
        "schema": "kpl-bp-shadow-score-v1",
        "sealed": str(args.sealed),
        "verified": checks,
        "match": sealed.get("match", {}),
        "bp_meta": bp_meta,
        "metrics": metrics(rows),
        "pick": subset(rows, "kind", "pick"),
        "ban": subset(rows, "kind", "ban"),
        **{
            name: subset(rows, "phase", name)
            for name in ("ban1", "pick1", "ban2", "pick2")
        },
        "sealed_predictions": sealed_metrics,
        "steps": rows,
    }
    out = args.out or (REPORTS_DIR / "shadow" / f"{sealed['match']['match_id']}_score.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"verified": checks, "metrics": result["metrics"], "pick": result["pick"], "ban": result["ban"]}, ensure_ascii=False, indent=2))
    if sealed_metrics:
        print(json.dumps(sealed_metrics, ensure_ascii=False, indent=2))
    print(f"[shadow] wrote {out}")


if __name__ == "__main__":
    main()
