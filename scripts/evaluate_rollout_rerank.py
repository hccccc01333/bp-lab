"""Rollout rerank: BC Top-K -> complete draft -> player-conditioned value.

For every held-out pick, take the v12 BC Top-K candidates.  For each candidate,
complete the rest of the draft with the same BC agent (self-play), then score
the final 10-pick lineup with the as-of player-conditioned 5v5 value model.
Choose the candidate with the highest blue-side win probability (or lowest for
red).  This tests whether one-step lookahead + a real lineup value model adds
anything over BC ranking.

The value model is trained by ``train_player_value_asof.py`` and saved with
``--model-out``.  Player pools/forms use only games before the target game.
"""

from __future__ import annotations
import os

import argparse
import copy
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from kplbp.env.draft import DraftState, HeroTable, apply_meta_override  # noqa: E402
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from kplbp.rl.seq_policy import SeqDraftPolicy  # noqa: E402
from kplbp.rl.seq_runtime import SeqBlendRuntime  # noqa: E402
from train_player_value_asof import POS_ROLE, side_features  # noqa: E402
import train_bc_seq as seq  # noqa: E402


def load_value_scorer(path: Path, heroes: pd.DataFrame) -> dict:
    payload = np.load(path, allow_pickle=False)
    hero_ids = [int(h) for h in payload["hero_ids"].tolist()]
    player_idx = (
        [int(i) for i in payload["player_idx"].tolist()]
        if "player_idx" in payload else None
    )
    return {
        "coef": payload["coef"].astype(np.float64),
        "intercept": float(payload["intercept"][0]),
        "mu": payload["mu"].astype(np.float32),
        "sd": payload["sd"].astype(np.float32),
        "hero_ids": hero_ids,
        "hero_pos": {h: i for i, h in enumerate(hero_ids)},
        "hero_role": {int(r.hero_id): str(r.role) for r in heroes.itertuples(index=False)},
        "years": [int(y) for y in payload["years"].tolist()],
        "use_elo": int(np.asarray(payload["use_elo"]).reshape(-1)[0]) if "use_elo" in payload else 1,
        "player_idx": player_idx,
    }


def assign_players(players: list[dict], picks: list[int], hero_role: dict[int, str]) -> list[dict]:
    """Assign candidate heroes to the five players by role, then greedy."""
    remaining = [int(h) for h in picks]
    out = []
    for p in players[:5]:
        pos = int(p.get("position") or 0)
        role = POS_ROLE.get(pos)
        chosen = None
        if role is not None:
            for i, h in enumerate(remaining):
                if hero_role.get(h) == role:
                    chosen = remaining.pop(i)
                    break
        if chosen is None and remaining:
            chosen = remaining.pop(0)
        if chosen is None:
            chosen = int(p.get("hero_id") or 0)
        q = dict(p)
        q["hero_id"] = chosen
        out.append(q)
    return out


def value_score(
    scorer: dict,
    players1: list[dict],
    picks1: list[int],
    players2: list[dict],
    picks2: list[int],
    counts,
    history,
    year: int,
    elo_diff: float,
    assign_picks: bool = True,
) -> float:
    H = len(scorer["hero_ids"])
    hero_pos = scorer["hero_pos"]
    hero_role = scorer["hero_role"]
    q1 = assign_players(players1, picks1, hero_role) if assign_picks else players1
    q2 = assign_players(players2, picks2, hero_role) if assign_picks else players2
    p1 = side_features(q1, counts, history, H, hero_pos, hero_role, None)
    p2 = side_features(q2, counts, history, H, hero_pos, hero_role, None)
    player = np.asarray(p1 + p2 + [a - b for a, b in zip(p1, p2)], dtype=np.float32)
    if scorer.get("player_idx") is not None:
        player = player[np.asarray(scorer["player_idx"], dtype=np.int64)]
    player = (player - scorer["mu"]) / scorer["sd"]

    use_elo = int(scorer.get("use_elo", 1))
    x = np.zeros(2 * H + len(scorer["years"]) + use_elo, dtype=np.float64)
    for h in picks1:
        if h in hero_pos:
            x[hero_pos[h]] += 1.0
    for h in picks2:
        if h in hero_pos:
            x[H + hero_pos[h]] += 1.0
    yi = {y: i for i, y in enumerate(scorer["years"])}.get(int(year), 0)
    x[2 * H + yi] = 1.0
    if use_elo:
        x[2 * H + len(scorer["years"])] = float(elo_diff) / 400.0
    x = np.concatenate([x, player.astype(np.float64)])
    if len(x) != len(scorer["coef"]):
        raise RuntimeError(f"value feature size {len(x)} != coef {len(scorer['coef'])}")
    return float(x @ scorer["coef"] + scorer["intercept"])


def initial_state(g: dict, used: dict[str, set[int]], table: HeroTable) -> tuple[DraftState, list[int]]:
    """Create the state at step 0 and the archived action order."""
    blue_is_t1 = bool(g.get("camp1_is_team1", True))
    def ids(xs):
        return [int(x["hero_id"] if isinstance(x, dict) else x) for x in xs]
    if blue_is_t1:
        blue_team, red_team = str(g["team1_id"]), str(g["team2_id"])
        blue_picks, red_picks = ids(g["picks1"]), ids(g["picks2"])
        blue_bans, red_bans = ids(g["bans1"]), ids(g["bans2"])
    else:
        blue_team, red_team = str(g["team2_id"]), str(g["team1_id"])
        blue_picks, red_picks = ids(g["picks2"]), ids(g["picks1"])
        blue_bans, red_bans = ids(g["bans2"]), ids(g["bans1"])
    state = DraftState(
        hero_table=table,
        rules_ban_count=5,
        fearless=True,
        sequence_template="kpl",
        bo=int(g.get("bo") or 7),
        game_index=int(g.get("game_no") or 1),
        blue_used=set(used.get(blue_team, set())),
        red_used=set(used.get(red_team, set())),
    )
    bids = {"blue": 0, "red": 0}
    pids = {"blue": 0, "red": 0}
    actual: list[int] = []
    for action, side in state.sequence:
        if action == "ban":
            arr = blue_bans if side == "blue" else red_bans
            idx = bids
        else:
            arr = blue_picks if side == "blue" else red_picks
            idx = pids
        if idx[side] >= len(arr):
            raise RuntimeError("short pick/ban arrays")
        actual.append(int(arr[idx[side]]))
        idx[side] += 1
    return state, actual


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-games", type=Path, default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    ap.add_argument("--games", type=Path, default=GAMES_PARQUET)
    ap.add_argument("--heroes", type=Path, default=HEROES_PARQUET)
    ap.add_argument("--model-dir", type=Path, default=Path("runs/agent_kpl_v12_patch"))
    ap.add_argument("--value-scorer", type=Path, default=Path("data/processed/player_value_asof_scorer.npz"))
    ap.add_argument("--patch-descriptors", type=Path, default=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"))
    ap.add_argument("--start", default="2026-10-01")
    ap.add_argument("--end", default="2026-11-01")
    ap.add_argument("--max-games", type=int, default=40)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--rollouts", type=int, default=1, help="stochastic self-play completions per candidate")
    ap.add_argument("--phase", choices=["pick1", "pick2", "all"], default="pick2")
    ap.add_argument("--out", type=Path, default=Path("reports/rollout_rerank.json"))
    args = ap.parse_args()

    torch.set_num_threads(1)
    heroes = pd.read_parquet(args.heroes)
    spec = json.loads(Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))
    hero_ids = [int(h) for h in spec["hero_ids"]]
    table = HeroTable.from_frame(heroes, hero_ids)
    apply_meta_override(table, args.model_dir / "hero_meta.npz")
    ppo = DraftPolicy.load(args.model_dir / "policy_ppo.pt")
    s1 = SeqDraftPolicy.load(args.model_dir / "policy_seq.pt")
    s2 = SeqDraftPolicy.load(args.model_dir / "policy_seq_s43.pt")
    runtime = SeqBlendRuntime(
        ppo=ppo, seq=s1, seq2=s2, table=table,
        seq_weights=(0.9, 0.9, 1.0, 0.6), temperature=0.85,
    )
    _, vocab, pool, _ = seq.build_player_context(args.raw_games, table, "2026-07-01")
    runtime.player_pool = torch.as_tensor(pool, dtype=torch.float32)
    desc = seq.load_patch_descriptors(args.patch_descriptors)
    runtime.patch_descriptor = torch.as_tensor(desc["features"][-1], dtype=torch.float32)
    scorer = load_value_scorer(args.value_scorer, heroes)

    games = pd.read_parquet(args.games)
    games = games[(games["ban_count"] == 5) & (games["date"] >= args.start) & (games["date"] < args.end)].copy()
    games["battle_id"] = games["battle_id"].astype(str)
    meta = games.set_index("battle_id")[["elo_diff", "year", "date"]].to_dict("index")

    targets = []
    with args.raw_games.open(encoding="utf-8") as fh:
        for line in fh:
            g = json.loads(line)
            bid = str(g.get("battle_id"))
            if bid not in meta:
                continue
            if len(g.get("players1") or []) != 5 or len(g.get("players2") or []) != 5:
                continue
            targets.append(g)
    targets.sort(key=lambda g: (str(g.get("date", "")), str(g.get("match_id", "")), int(g.get("game_no", 0))))
    targets = targets[: args.max_games]
    target_ids = {str(g["battle_id"]) for g in targets}
    print(f"targets {len(targets)} games", flush=True)

    # as-of player pool/history snapshots before each target game
    counts: dict[str, Counter] = defaultdict(Counter)
    history: dict[str, list[tuple]] = defaultdict(list)
    snapshots: dict[str, tuple] = {}
    all_records = []
    with args.raw_games.open(encoding="utf-8") as fh:
        for line in fh:
            all_records.append(json.loads(line))
    all_records.sort(key=lambda g: (str(g.get("date", "")), str(g.get("match_id", "")), int(g.get("game_no", 0))))
    for g in all_records:
        bid = str(g.get("battle_id"))
        if bid in target_ids and bid not in snapshots:
            snapshots[bid] = (copy.deepcopy(counts), copy.deepcopy(history))
        y = g.get("y")
        if y is None:
            continue
        y = float(y)
        for _side, players, won in ((1, g.get("players1") or [], y), (2, g.get("players2") or [], 1.0 - y)):
            total_gold = sum(float(p.get("gold") or 0.0) for p in players) or 1.0
            for p in players[:5]:
                name = str(p.get("name") or "")
                if not name:
                    continue
                hero = int(p.get("hero_id") or 0)
                pos = scorer["hero_pos"].get(hero)
                if pos is not None:
                    counts[name][pos] += 1
                history[name].append((
                    won,
                    float(p.get("kill_num") or 0.0),
                    float(p.get("assist_num") or 0.0),
                    float(p.get("death_num") or 0.0),
                    float(p.get("hurt_to_hero_total_rate") or 0.0),
                    float(p.get("gold") or 0.0) / total_gold,
                    pos if pos is not None else -1,
                ))

    def set_lineup(g: dict) -> None:
        blue_is_t1 = bool(g.get("camp1_is_team1", True))
        bp, rp = (g["players1"], g["players2"]) if blue_is_t1 else (g["players2"], g["players1"])

        def pack(players):
            names = [str(p.get("name") or "").split(".")[-1] for p in players[:5]]
            ids = [vocab.get(n, 0) for n in names]
            roles = [int(p.get("position") or i) for i, p in enumerate(players[:5])]
            return torch.tensor(ids, dtype=torch.long), torch.tensor(roles, dtype=torch.long)

        runtime.blue_ids, runtime.blue_roles = pack(bp)
        runtime.red_ids, runtime.red_roles = pack(rp)

    used: dict[str, set[int]] = {}
    current_match = None
    rows = []
    for gi, g in enumerate(targets):
        if str(g.get("match_id")) != current_match:
            # fearless/global BP only carries inside one BO series
            used = {}
            current_match = str(g.get("match_id"))
        bid = str(g["battle_id"])
        counts_s, history_s = snapshots.get(bid, (counts, history))
        blue_is_t1 = bool(g.get("camp1_is_team1", True))
        if blue_is_t1:
            blue_team, red_team = str(g["team1_id"]), str(g["team2_id"])
        else:
            blue_team, red_team = str(g["team2_id"]), str(g["team1_id"])
        used.setdefault(blue_team, set())
        used.setdefault(red_team, set())
        state, actual = initial_state(g, used, table)
        set_lineup(g)
        year = int(meta[bid].get("year") or 0)
        elo = float(meta[bid].get("elo_diff") or 0.0)
        p1, p2 = (g["players1"], g["players2"]) if blue_is_t1 else (g["players2"], g["players1"])
        for step, (action, side) in enumerate(state.sequence):
            hid = actual[step]
            phase = 3 if step >= 16 else 2 if step >= 10 else 1 if step >= 4 else 0
            take = (
                args.phase == "all"
                or (args.phase == "pick1" and phase == 1)
                or (args.phase == "pick2" and phase == 3)
            )
            if action == "pick" and take:
                full = runtime.topk(state, k=None)
                full_ids = [int(c["hero_id"]) for c in full]
                full_rank = full_ids.index(hid) + 1 if hid in full_ids else None
                cands = runtime.topk(state, k=args.top_k)
                cand_ids = [int(c["hero_id"]) for c in cands]
                vals = []
                for cand in cand_ids:
                    cand_vals = []
                    for _ in range(args.rollouts):
                        st = copy.deepcopy(state)
                        st.apply_hero_id(cand)
                        while not st.done:
                            a = runtime.act(st, deterministic=args.rollouts == 1)
                            st.apply(a)
                        blue_picks = st.picks("blue")
                        red_picks = st.picks("red")
                        if blue_is_t1:
                            v = value_score(scorer, p1, blue_picks, p2, red_picks, counts_s, history_s, year, elo)
                        else:
                            v = value_score(scorer, p1, red_picks, p2, blue_picks, counts_s, history_s, year, elo)
                        cand_vals.append(v)
                    vals.append(float(np.mean(cand_vals)))
                vals_arr = np.asarray(vals, dtype=np.float64)
                order = np.argsort(-vals_arr if side == "blue" else vals_arr)
                chosen = cand_ids[int(order[0])]
                expert_rank = int(np.flatnonzero(np.asarray(cand_ids) == hid)[0]) + 1 if hid in cand_ids else None
                expert_value_rank = (
                    int(np.flatnonzero(np.asarray(cand_ids)[order] == hid)[0]) + 1
                    if expert_rank is not None else None
                )
                rows.append({
                    "battle_id": bid, "step": step, "phase": phase, "side": side,
                    "expert": hid, "expert_in_candidates": expert_rank is not None,
                    "expert_bc_full_rank": full_rank,
                    "expert_bc_rank": expert_rank, "expert_value_rank": expert_value_rank,
                    "chosen": chosen, "chosen_hit": chosen == hid,
                    "candidates": cand_ids, "values": vals_arr.tolist(),
                })
            state.apply_hero_id(hid)
        for h in state.picks("blue"):
            used[blue_team].add(h)
        for h in state.picks("red"):
            used[red_team].add(h)
        if gi % 10 == 0 and gi:
            print(f"games {gi}/{len(targets)} rows {len(rows)}", flush=True)

    def m(sub):
        if not sub:
            return {"n": 0}
        known = [r for r in sub if r["expert_bc_rank"] is not None]
        return {
            "n": len(sub),
            "bc_top1": float(np.mean([r["expert_bc_full_rank"] == 1 for r in sub])),
            "bc_top3": float(np.mean([r["expert_bc_full_rank"] <= 3 for r in sub])),
            "candidate_coverage": float(np.mean([r["expert_in_candidates"] for r in sub])),
            "rollout_top1": float(np.mean([r["chosen_hit"] for r in sub])),
            "rollout_top3_value": float(np.mean([
                r["expert_value_rank"] is not None and r["expert_value_rank"] <= 3
                for r in sub
            ])),
        }

    by_phase = {str(p): m([r for r in rows if r["phase"] == p]) for p in (1, 2, 3)}
    out = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "overall": m(rows),
        "by_phase": by_phase,
        "rows_sample": rows[:200],
        "note": "rollout uses v12 self-play completion + as-of player-conditioned 5v5 logistic value; accuracy is offline proxy",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("overall", "by_phase")}, ensure_ascii=False, indent=2))
    print(f"[rollout] wrote {args.out}")


if __name__ == "__main__":
    main()
