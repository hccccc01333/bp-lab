"""Forward-test the deployed serve path on November KPL matches.

Replays every official match JSON after the selector's OOS boundary (Nov 1+)
through the same code path the tools use (SeqBlendRuntime + SelectorAssist),
and reports the acceptance metrics:

-  base v12 Top-1/Top-3 (per phase)
-  selector (frozen seed ensemble) Top-1/Top-3 (per phase)
-  wide candidate pool membership for the coach action (>=90% target)

Caveat: November lineups are not in the local raw archive (cutoff 2026-10-27),
so player ids fall back to the unknown-player embedding for every decision.

Run:
    python scripts/forward_nov.py \
      --history "${KPL_SOURCE_ROOT}/data/history"
"""

from __future__ import annotations
import os

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kplbp.env.draft import DraftState, HeroTable, apply_meta_override  # noqa: E402
from kplbp.paths import HEROES_PARQUET  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from kplbp.rl.seq_policy import SeqDraftPolicy  # noqa: E402
from kplbp.rl.seq_runtime import SeqBlendRuntime  # noqa: E402
from kplbp.rl.selector_runtime import BLEND_W, load_selector_assist  # noqa: E402
from evaluate_camp_relation_prior import load_relation_matrices  # noqa: E402
import train_bc_seq as seq  # noqa: E402


def build_eval_context(
    model_dir: Path,
    raw_games: Path = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl",
    relations: Path = Path("data/processed/camp_hero_relations_ui.jsonl"),
    meta_prior: Path = Path("data/processed/91m/meta_prior.npz"),
    ranked_meta: Path = Path("data/processed/camp_ranked_meta.npz"),
    selector_ban: Path = Path("runs/selector_v25_ens_ban.pt"),
    selector_pick: Path = Path("runs/selector_v25_ens_pick.pt"),
) -> dict:
    """Shared serve-path setup: runtime, priors, patch descriptors, selectors."""
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    table = HeroTable.from_frame(heroes, hero_ids)
    apply_meta_override(table, model_dir / "hero_meta.npz")
    ppo = DraftPolicy.load(model_dir / "policy_ppo.pt")
    s1 = SeqDraftPolicy.load(model_dir / "policy_seq.pt")
    s2 = SeqDraftPolicy.load(model_dir / "policy_seq_s43.pt")
    runtime = SeqBlendRuntime(ppo=ppo, seq=s1, seq2=s2, table=table, seq_weights=BLEND_W, temperature=1.0)
    name_to_id = dict(zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int)))
    counter, duo, trio, _stats = load_relation_matrices(relations, table.hero_ids, name_to_id)
    rel_ids = tuple(int(h) for h in table.hero_ids)
    runtime.set_relation_prior(counter=counter, duo=duo, trio=trio, hero_ids=rel_ids,
                               alpha_pick=0.0, alpha_ban=0.0, w_duo_pick=0.5, w_duo_ban=1.0)
    meta = np.load(meta_prior)
    runtime.set_meta_prior(dates=tuple(str(x) for x in meta["dates"].tolist()),
                           matrix=meta["prior"],
                           hero_ids=tuple(int(x) for x in meta["hero_ids"].tolist()), alpha=0.40)
    lineups, vocab, pool, form_map = seq.build_player_context(raw_games, table, "2026-07-01")
    runtime.player_pool = torch.as_tensor(pool, dtype=torch.float32)
    role_map: dict[str, int] = {}
    for teams in lineups.values():
        for lineup in teams.values():
            for name, role in lineup:
                role_map.setdefault(name, int(role))
    desc = seq.load_patch_descriptors(model_dir / "patch_descriptors.npz")
    assists = {}
    for phase, path in (("ban", selector_ban), ("pick", selector_pick)):
        if Path(path).exists():
            assists[phase] = load_selector_assist(
                base=runtime,
                v9_paths=[Path("runs/bc_seq_v9a42") / "policy_seq.pt", Path("runs/bc_seq_v9a43") / "policy_seq.pt"],
                selector_path=path, counter=counter, duo=duo,
                rel_hero_ids=rel_ids, ranked_meta_path=ranked_meta,
            )
    return {
        "runtime": runtime, "table": table, "desc": desc,
        "lineups": lineups, "vocab": vocab, "form_map": form_map,
        "role_map": role_map, "assists": assists,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--history", type=Path, required=True)
    ap.add_argument("--league", default="20260004")
    ap.add_argument("--model-dir", type=Path, default=Path("runs/agent_kpl_v12_patch"))
    ap.add_argument("--relations", type=Path, default=Path("data/processed/camp_hero_relations_ui.jsonl"))
    ap.add_argument("--meta-prior", type=Path, default=Path("data/processed/91m/meta_prior.npz"))
    ap.add_argument("--ranked-meta", type=Path, default=Path("data/processed/camp_ranked_meta.npz"))
    ap.add_argument("--selector-ban", type=Path, default=Path("runs/selector_v25_ens_ban.pt"))
    ap.add_argument("--selector-pick", type=Path, default=Path("runs/selector_v25_ens_pick.pt"))
    ap.add_argument("--raw-games", type=Path, default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    ap.add_argument("--start", default="2026-11-01")
    ap.add_argument("--pool", action="store_true", help="also measure wide-pool membership")
    ap.add_argument("--out", type=Path, default=Path("reports/forward_selector_nov.json"))
    args = ap.parse_args()

    torch.set_num_threads(1)
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    table = HeroTable.from_frame(heroes, hero_ids)
    apply_meta_override(table, args.model_dir / "hero_meta.npz")
    name_to_id = dict(zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int)))
    pos_of = {hid: i for i, hid in enumerate(table.hero_ids)}

    ppo = DraftPolicy.load(args.model_dir / "policy_ppo.pt")
    s1 = SeqDraftPolicy.load(args.model_dir / "policy_seq.pt")
    s2 = SeqDraftPolicy.load(args.model_dir / "policy_seq_s43.pt")
    runtime = SeqBlendRuntime(ppo=ppo, seq=s1, seq2=s2, table=table, seq_weights=BLEND_W, temperature=1.0)
    counter, duo, trio, _stats = load_relation_matrices(args.relations, table.hero_ids, name_to_id)
    rel_ids = tuple(int(h) for h in table.hero_ids)
    runtime.set_relation_prior(counter=counter, duo=duo, trio=trio, hero_ids=rel_ids,
                               alpha_pick=0.0, alpha_ban=0.0, w_duo_pick=0.5, w_duo_ban=1.0)
    meta = np.load(args.meta_prior)
    runtime.set_meta_prior(dates=tuple(str(x) for x in meta["dates"].tolist()),
                           matrix=meta["prior"],
                           hero_ids=tuple(int(x) for x in meta["hero_ids"].tolist()), alpha=0.40)
    lineups, vocab, pool_arr, form_map = seq.build_player_context(args.raw_games, table, "2026-07-01")
    runtime.player_pool = torch.as_tensor(pool_arr, dtype=torch.float32)
    role_map: dict[str, int] = {}
    for teams in lineups.values():
        for lineup in teams.values():
            for name, role in lineup:
                role_map.setdefault(name, int(role))
    desc = seq.load_patch_descriptors(Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"))

    assists = {}
    for phase, path in (("ban", args.selector_ban), ("pick", args.selector_pick)):
        if Path(path).exists():
            assists[phase] = load_selector_assist(
                base=runtime,
                v9_paths=[Path("runs/bc_seq_v9a42") / "policy_seq.pt", Path("runs/bc_seq_v9a43") / "policy_seq.pt"],
                selector_path=path, counter=counter, duo=duo,
                rel_hero_ids=rel_ids, ranked_meta_path=args.ranked_meta,
            )
    print(f"[selector] phases: {sorted(assists)}")

    matches = sorted((args.history / args.league / "matches").glob("*.json"))
    matches = [m for m in matches if str(m.stem)[:8] >= args.start.replace("-", "")]
    print(f"[matches] {len(matches)}: {[m.stem for m in matches]}")

    stats = {p: {"n": 0, "b1": 0, "b3": 0, "s1": 0, "s3": 0, "pool": 0}
             for p in ("ban", "pick")}
    rows = []
    for mp in matches:
        payload = json.loads(mp.read_text(encoding="utf-8"))
        match = payload["match"]
        match_date = str(match.get("start_time", ""))[:10]
        di = desc["date_to_idx"].get(match_date)
        if di is not None:
            runtime.patch_descriptor = torch.as_tensor(desc["features"][di], dtype=torch.float32)
        battles = sorted(payload["battles"], key=lambda b: int(b.get("battle_seq", 0)))
        used: dict[str, set[int]] = {}
        score = {1: 0, 2: 0}
        for battle in battles:
            if len(battle.get("bp_list") or []) != 20:
                continue
            camp1_team = str((battle.get("camp1") or {}).get("team_id") or "camp1")
            camp2_team = str((battle.get("camp2") or {}).get("team_id") or "camp2")
            used.setdefault(camp1_team, set())
            used.setdefault(camp2_team, set())
            by_camp: dict[int, list[str]] = {1: [], 2: []}
            for p in battle.get("battle_player_list") or []:
                camp = int(p.get("camp", 0))
                raw = str(p.get("actual_player_name") or "")
                name = raw.split(".")[-1] if "." in raw else raw
                if name:
                    by_camp.setdefault(camp, []).append(name)
            have_lineups = len(by_camp[1]) == 5 and len(by_camp[2]) == 5

            def pack(camp: int):
                names = by_camp[camp][:5]
                ids = [vocab.get(n, 0) for n in names] + [0] * (5 - len(names))
                roles = [role_map.get(n, i) for i, n in enumerate(names)]
                roles = roles + [0] * (5 - len(roles))
                return torch.tensor(ids, dtype=torch.long), torch.tensor(roles, dtype=torch.long)

            b_ids, b_roles = pack(1)
            r_ids, r_roles = pack(2)
            runtime.blue_ids, runtime.blue_roles = b_ids, b_roles
            runtime.red_ids, runtime.red_roles = r_ids, r_roles
            runtime.current_date = match_date
            for assist in assists.values():
                assist.set_team_context(camp1_team, camp2_team, match_date)

            state = DraftState(
                hero_table=table, rules_ban_count=5, fearless=True,
                sequence_template="kpl", bo=int(match.get("bo", 7)),
                game_index=int(battle.get("battle_seq", 1)),
                series_score_blue=score.get(camp1_team, 0),
                series_score_red=score.get(camp2_team, 0),
                blue_used=set(used[camp1_team]), red_used=set(used[camp2_team]),
            )
            for step, act in enumerate(battle["bp_list"]):
                kind = "pick" if int(act.get("is_ban_or_pick", 0)) == 1 else "ban"
                side_camp = int(act.get("camp", 0))
                side = "blue" if side_camp == 1 else "red"
                if (kind, side) != (state.current_action, state.current_side):
                    print(f"[skip] {battle['battle_id']} step {step}: order mismatch")
                    break
                hid = int(act["hero_id"])
                if not state.is_legal_hero_id(hid):
                    print(f"[skip] {battle['battle_id']} step {step}: illegal {hid}")
                    break
                phase = "ban" if kind == "ban" else "pick"
                expert_pos = pos_of.get(hid)
                if expert_pos is None:
                    state.apply_hero_id(hid)
                    continue
                s = stats[phase]
                s["n"] += 1
                out = assists[phase].topk(state, k=3) if phase in assists else None
                if out is not None:
                    base_ids = [int(x["hero_id"]) for x in out["base"]]
                    sel_ids = [int(x["hero_id"]) for x in out["selector"]] if out.get("selector") else []
                    s["b1"] += int(base_ids[0] == hid)
                    s["b3"] += int(hid in base_ids)
                    if sel_ids:
                        s["s1"] += int(sel_ids[0] == hid)
                        s["s3"] += int(hid in sel_ids)
                    if args.pool and phase in assists:
                        pm = assists[phase].pool_membership(state, expert_pos)
                        s["pool"] += int(pm["in_pool"])
                rows.append({"match": mp.stem, "battle": battle["battle_id"], "step": step,
                             "kind": kind, "expert": hid, "sel": sel_ids if out else []})
                state.apply_hero_id(hid)
            win = int(battle.get("win_camp", 0))
            if win in (1, 2):
                score[camp1_team if win == 1 else camp2_team] = \
                    score.get(camp1_team if win == 1 else camp2_team, 0) + 1
            used[camp1_team].update(int(x) for x in state.picks("blue"))
            used[camp2_team].update(int(x) for x in state.picks("red"))
        print(f"[done] {mp.stem}", flush=True)

    summary = {}
    for p, s in stats.items():
        nn = max(s["n"], 1)
        summary[p] = {
            "n": s["n"],
            "base_top1": s["b1"] / nn, "base_top3": s["b3"] / nn,
            "selector_top1": s["s1"] / nn, "selector_top3": s["s3"] / nn,
            "pool_membership": s["pool"] / nn,
        }
    tot_n = sum(s["n"] for s in stats.values())
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"total decisions: {tot_n}")
    args.out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
