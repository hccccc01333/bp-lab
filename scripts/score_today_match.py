"""Score a finished KPL match with the deployed v12 agent.

The match JSON comes from the official ``history/<league>/matches/<match>.json``
archive.  It contains ``bp_list`` and ``battle_player_list`` for every game.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kplbp.env.draft import DraftState, HeroTable, apply_meta_override  # noqa: E402
from kplbp.paths import HEROES_PARQUET  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from kplbp.rl.seq_policy import SeqDraftPolicy  # noqa: E402
from kplbp.rl.seq_runtime import SeqBlendRuntime  # noqa: E402
from kplbp.rl.selector_runtime import BLEND_W, load_selector_assist  # noqa: E402
import train_bc_seq as seq  # noqa: E402


def selector_metrics(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    hit1 = sum(1 for r in rows if r.get("sel_rank") == 1)
    hit3 = sum(1 for r in rows if r.get("sel_rank") is not None and r["sel_rank"] <= 3)
    return {"n": int(len(rows)), "top1": hit1 / len(rows), "top3": hit3 / len(rows)}


def metrics(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    ranks = np.asarray([r["rank"] for r in rows])
    probs = np.asarray([r["prob"] for r in rows], dtype=np.float64)
    return {
        "n": int(len(rows)),
        "top1": float((ranks == 1).mean()),
        "top3": float((ranks <= 3).mean()),
        "log_loss": float(-np.log(np.clip(probs, 1e-12, 1.0)).mean()),
        "mrr": float((1.0 / ranks).mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--match-json", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=Path("runs/agent_kpl_v12_full"))
    ap.add_argument("--raw-games", type=Path, required=True)
    ap.add_argument("--patch-descriptors", type=Path, default=Path("data/processed/patch_descriptors.npz"))
    ap.add_argument("--relations", type=Path, default=None)
    ap.add_argument("--meta-daily", type=Path, default=None)
    ap.add_argument("--meta-alpha", type=float, default=0.4)
    ap.add_argument("--relation-alpha-pick", type=float, default=0.24)
    ap.add_argument("--relation-alpha-ban", type=float, default=0.08)
    ap.add_argument("--relation-w-duo-pick", type=float, default=0.5)
    ap.add_argument("--relation-w-duo-ban", type=float, default=1.0)
    ap.add_argument("--out", type=Path, default=Path("reports/today_match_score.json"))
    ap.add_argument("--selector-ban", type=Path, default=None, help="frozen phase selector (runs/selector_v25_ens_ban.pt)")
    ap.add_argument("--selector-pick", type=Path, default=None, help="frozen phase selector (runs/selector_v25_ens_pick.pt)")
    ap.add_argument("--ranked-meta", type=Path, default=Path("data/processed/camp_ranked_meta.npz"))
    args = ap.parse_args()

    torch.set_num_threads(1)
    payload = json.loads(args.match_json.read_text(encoding="utf-8"))
    match = payload["match"]
    battles = sorted(payload["battles"], key=lambda b: int(b.get("battle_seq", 0)))

    heroes = __import__("pandas").read_parquet(HEROES_PARQUET)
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
    if args.relations is not None:
        rel = np.load(args.relations)
        runtime.set_relation_prior(
            counter=rel["counter"],
            duo=rel["duo"],
            trio=rel["trio"],
            hero_ids=tuple(int(x) for x in rel["hero_ids"].tolist()),
            alpha_pick=args.relation_alpha_pick,
            alpha_ban=args.relation_alpha_ban,
            w_duo_pick=args.relation_w_duo_pick,
            w_duo_ban=args.relation_w_duo_ban,
        )
    if args.meta_daily is not None:
        meta = np.load(args.meta_daily)
        runtime.set_meta_prior(
            dates=tuple(str(x) for x in meta["dates"].tolist()),
            matrix=meta["prior"],
            hero_ids=tuple(int(x) for x in meta["hero_ids"].tolist()),
            alpha=args.meta_alpha,
        )
    lineups, vocab, pool, form_map = seq.build_player_context(args.raw_games, table, "2026-07-01")
    role_map = {}
    for teams in lineups.values():
        for lineup in teams.values():
            for name, role in lineup:
                role_map.setdefault(name, int(role))
    runtime.player_pool = torch.as_tensor(pool, dtype=torch.float32)
    desc = seq.load_patch_descriptors(args.patch_descriptors)
    runtime.patch_descriptor = torch.as_tensor(desc["features"][-1], dtype=torch.float32)
    match_date = str(match.get("start_time", ""))[:10]
    di = desc["date_to_idx"].get(match_date)
    if di is not None:
        # historical matches must be scored under the patch active at the time
        runtime.patch_descriptor = torch.as_tensor(desc["features"][di], dtype=torch.float32)

    # dedicated eval-configured runtime for the phase selectors (the main
    # runtime keeps the deployed v12 alphas; the selector was trained with
    # the October-holdout alphas: rel 0.16 / ban2 0.08 / meta 0.40)
    sel_assists = {}
    if args.selector_ban or args.selector_pick:
        sel_runtime = SeqBlendRuntime(
            ppo=ppo, seq=s1, seq2=s2, table=table, seq_weights=BLEND_W, temperature=1.0,
        )
        sel_runtime.set_meta_prior(
            dates=runtime.meta_prior_dates, matrix=runtime.meta_prior_matrix,
            hero_ids=runtime.meta_prior_hero_ids, alpha=0.40,
        )
        if args.relations is not None:
            sel_runtime.set_relation_prior(
                counter=runtime.relation_counter, duo=runtime.relation_duo,
                trio=runtime.relation_trio, hero_ids=runtime.relation_hero_ids,
                alpha_pick=0.0, alpha_ban=0.0, w_duo_pick=0.5, w_duo_ban=1.0,
            )
        sel_runtime.player_pool = runtime.player_pool
        for phase, path in (("ban", args.selector_ban), ("pick", args.selector_pick)):
            if path is None or not Path(path).exists():
                continue
            sel_assists[phase] = load_selector_assist(
                base=sel_runtime,
                v9_paths=[Path("runs/bc_seq_v9a42") / "policy_seq.pt", Path("runs/bc_seq_v9a43") / "policy_seq.pt"],
                selector_path=path, counter=runtime.relation_counter, duo=runtime.relation_duo,
                rel_hero_ids=runtime.relation_hero_ids,
                ranked_meta_path=args.ranked_meta,
            )
        print(f"[selector] phases: {sorted(sel_assists)}")

    used: dict[str, set[int]] = {}
    score: dict[str, int] = {}
    all_rows = []
    per_game = []
    runtime.current_date = str(match.get("start_time", ""))[:10]
    for battle in battles:
        if len(battle.get("bp_list") or []) != 20:
            continue
        c1 = str(battle["camp1"]["team_id"])
        c2 = str(battle["camp2"]["team_id"])
        used.setdefault(c1, set())
        used.setdefault(c2, set())
        score.setdefault(c1, 0)
        score.setdefault(c2, 0)
        players = battle.get("battle_player_list") or []
        by_camp = {1: [], 2: []}
        for p in players:
            camp = int(p.get("camp", 0))
            raw = str(p.get("actual_player_name") or "")
            name = raw.split(".")[-1] if "." in raw else raw
            if name:
                by_camp.setdefault(camp, []).append(name)
        if len(by_camp[1]) != 5 or len(by_camp[2]) != 5:
            raise SystemExit(f"{battle['battle_id']}: incomplete lineup")
        def pack(names):
            ids = [vocab.get(n, 0) for n in names]
            roles = [role_map.get(n, i) for i, n in enumerate(names)]
            return torch.tensor(ids, dtype=torch.long), torch.tensor(roles, dtype=torch.long)
        blue_ids, blue_roles = pack(by_camp[1])
        red_ids, red_roles = pack(by_camp[2])
        runtime.blue_ids, runtime.blue_roles = blue_ids, blue_roles
        runtime.red_ids, runtime.red_roles = red_ids, red_roles

        def form_mat(team_id: str, names: list[str]) -> np.ndarray:
            fm = form_map.get((str(match.get("match_id")), int(battle.get("battle_seq", 1))), {}).get(team_id, {})
            mat = np.zeros((5, 7), dtype=np.float32)
            for j, nm in enumerate(names[:5]):
                if nm in fm:
                    mat[j] = fm[nm]
            return mat

        runtime.lineup_form = torch.as_tensor(
            np.concatenate([form_mat(c1, by_camp[1]), form_mat(c2, by_camp[2])], axis=0)
        )
        for a in sel_assists.values():
            a.base.blue_ids, a.base.blue_roles = blue_ids, blue_roles
            a.base.red_ids, a.base.red_roles = red_ids, red_roles

        state = DraftState(
            hero_table=table,
            rules_ban_count=5,
            fearless=True,
            sequence_template="kpl",
            bo=int(match.get("bo", 7)),
            game_index=int(battle.get("battle_seq", 1)),
            series_score_blue=score[c1],
            series_score_red=score[c2],
            blue_used=set(used[c1]),
            red_used=set(used[c2]),
        )
        rows = []
        for step, act in enumerate(battle.get("bp_list") or []):
            kind = "pick" if int(act.get("is_ban_or_pick", 0)) == 1 else "ban"
            side = "blue" if int(act.get("camp", 0)) == 1 else "red"
            if (kind, side) != (state.current_action, state.current_side):
                raise SystemExit(
                    f"{battle['battle_id']} step {step}: got {side}/{kind}, "
                    f"expected {state.current_side}/{state.current_action}"
                )
            hid = int(act["hero_id"])
            if not state.is_legal_hero_id(hid):
                raise SystemExit(f"{battle['battle_id']} step {step}: illegal hero {hid}")
            ranking = runtime.topk(state, k=None)
            rank = next((i + 1 for i, x in enumerate(ranking) if int(x["hero_id"]) == hid), None)
            if rank is None:
                raise SystemExit(f"{battle['battle_id']} step {step}: hero not ranked")
            prob = next(float(x["prob"]) for x in ranking if int(x["hero_id"]) == hid)
            sel_rank = None
            if sel_assists:
                phase = "ban" if kind == "ban" else "pick"
                if phase in sel_assists:
                    out = sel_assists[phase].topk(state, k=3)
                    sel_ids = [int(x["hero_id"]) for x in out["selector"]]
                    if hid in sel_ids:
                        sel_rank = sel_ids.index(hid) + 1
            rows.append({
                "step": step, "kind": kind, "side": side,
                "hero_id": hid, "hero": act.get("hero_name", ""),
                "rank": int(rank), "prob": prob, "sel_rank": sel_rank,
            })
            state.apply_hero_id(hid)
        all_rows.extend(rows)
        per_game.append({
            "battle_id": battle["battle_id"],
            "game_index": int(battle.get("battle_seq", 1)),
            "blue_team": battle["camp1"]["team_name"],
            "red_team": battle["camp2"]["team_name"],
            "winner": battle["camp1"]["team_name"] if int(battle.get("win_camp", 0)) == 1 else battle["camp2"]["team_name"],
            "metrics": metrics(rows),
            "rows": rows,
        })
        if int(battle.get("win_camp", 0)) == 1:
            score[c1] += 1
        else:
            score[c2] += 1
        used[c1].update(int(x) for x in state.picks("blue"))
        used[c2].update(int(x) for x in state.picks("red"))

    result = {
        "match": {
            "match_id": match.get("match_id"),
            "camp1": match["camp1"]["team_name"],
            "camp2": match["camp2"]["team_name"],
            "score": [match["camp1"].get("score"), match["camp2"].get("score")],
            "start_time": match.get("start_time"),
        },
        "model_dir": str(args.model_dir),
        "relation_prior": None if args.relations is None else {
            "path": str(args.relations),
            "alpha_pick": args.relation_alpha_pick,
            "alpha_ban": args.relation_alpha_ban,
            "w_duo_pick": args.relation_w_duo_pick,
            "w_duo_ban": args.relation_w_duo_ban,
        },
        "meta_prior": None if args.meta_daily is None else {
            "path": str(args.meta_daily),
            "alpha": args.meta_alpha,
        },
        "overall": metrics(all_rows),
        "pick": metrics([r for r in all_rows if r["kind"] == "pick"]),
        "ban": metrics([r for r in all_rows if r["kind"] == "ban"]),
        "selector_overall": selector_metrics(all_rows) if sel_assists else None,
        "selector_pick": selector_metrics([r for r in all_rows if r["kind"] == "pick"]) if sel_assists else None,
        "selector_ban": selector_metrics([r for r in all_rows if r["kind"] == "ban"]) if sel_assists else None,
        "games": per_game,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("match", "overall", "pick", "ban")}, ensure_ascii=False, indent=2))
    for g in per_game:
        print(g["game_index"], g["metrics"])
    print(f"[today] wrote {args.out}")


if __name__ == "__main__":
    main()
