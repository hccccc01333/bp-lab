"""Verify the serve-time SelectorAssist against the offline October numbers.

Replays every 2026-10 decision through the live path (DraftState ->
SeqBlendRuntime -> SelectorAssist) and reports per-phase Top-1/Top-3 for the
base logits and the frozen seed ensemble.  Compares against the offline
freeze report (reports/selector_v25_ensemble.json).

Expected deviations (documented in selector_runtime.py): relation/ban-relation
priors are normalised with frozen constants instead of the per-split z-score,
and raw relation scores are clipped to ±3.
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
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from kplbp.rl.seq_policy import SeqDraftPolicy  # noqa: E402
from kplbp.rl.seq_runtime import SeqBlendRuntime  # noqa: E402
from kplbp.rl.selector_runtime import BLEND_W, load_selector_assist  # noqa: E402
from evaluate_camp_relation_prior import load_relation_matrices  # noqa: E402
from evaluate_oct_holdout import load_data  # noqa: E402
import train_bc_seq as seq  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, default=Path("runs/agent_kpl_v12_patch"))
    ap.add_argument("--relations", type=Path, default=Path("data/processed/camp_hero_relations_ui.jsonl"))
    ap.add_argument("--meta-prior", type=Path, default=Path("data/processed/91m/meta_prior.npz"))
    ap.add_argument("--ranked-meta", type=Path, default=Path("data/processed/camp_ranked_meta.npz"))
    ap.add_argument("--selector-ban", type=Path, default=Path("runs/selector_v25_ens_ban.pt"))
    ap.add_argument("--selector-pick", type=Path, default=Path("runs/selector_v25_ens_pick.pt"))
    ap.add_argument("--raw-games", type=Path, default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    ap.add_argument("--max-rows", type=int, default=0, help="0 = all October decisions")
    ap.add_argument("--logit-diff", type=int, default=0,
                    help="compare serve vs offline logits for the first N decisions")
    ap.add_argument("--cache", type=Path, default=Path("runs/selector_v25_cache.pt"))
    ap.add_argument("--dump-features", type=Path, default=None,
                    help="write per-decision candidate feature matrices as JSONL")
    ap.add_argument("--out", type=Path, default=Path("reports/verify_selector_runtime.json"))
    args = ap.parse_args()

    torch.set_num_threads(1)
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    table = HeroTable.from_frame(heroes, hero_ids)
    apply_meta_override(table, args.model_dir / "hero_meta.npz")
    ppo = DraftPolicy.load(args.model_dir / "policy_ppo.pt")
    s1 = SeqDraftPolicy.load(args.model_dir / "policy_seq.pt")
    s2 = SeqDraftPolicy.load(args.model_dir / "policy_seq_s43.pt")
    runtime = SeqBlendRuntime(ppo=ppo, seq=s1, seq2=s2, table=table, seq_weights=BLEND_W, temperature=1.0)

    name_to_id = dict(zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int)))
    counter, duo, trio, _stats = load_relation_matrices(args.relations, table.hero_ids, name_to_id)
    rel_ids = tuple(int(h) for h in table.hero_ids)  # matrices are indexed by table heroes
    # relation alphas stay 0: the selector boosts the z-scored prior itself
    # (_boosted_logits) in the offline convention
    runtime.set_relation_prior(
        counter=counter, duo=duo, trio=trio, hero_ids=rel_ids,
        alpha_pick=0.0, alpha_ban=0.0, w_duo_pick=0.5, w_duo_ban=1.0,
    )
    meta = np.load(args.meta_prior)
    runtime.set_meta_prior(
        dates=tuple(str(x) for x in meta["dates"].tolist()),
        matrix=meta["prior"],
        hero_ids=tuple(int(x) for x in meta["hero_ids"].tolist()),
        alpha=0.40,
    )
    lineups, vocab, pool, form_map = seq.build_player_context(args.raw_games, table, "2026-07-01")
    runtime.player_pool = torch.as_tensor(pool, dtype=torch.float32)
    patch_desc = seq.load_patch_descriptors(Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"))

    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2024-10-01")].copy()
    games = games.sort_values(["match_id", "game_no"])
    oct_ = games[(games["date"] >= "2026-10-01") & (games["date"] < "2026-11-01")].copy()

    assists = {}
    for phase, path in (("ban", args.selector_ban), ("pick", args.selector_pick)):
        if Path(path).exists():
            assists[phase] = load_selector_assist(
                base=runtime,
                v9_paths=[Path("runs/bc_seq_v9a42") / "policy_seq.pt", Path("runs/bc_seq_v9a43") / "policy_seq.pt"],
                selector_path=path, counter=counter, duo=duo,
                rel_hero_ids=tuple(int(x) for x in rel_ids),
                ranked_meta_path=args.ranked_meta,
            )
        else:
            print(f"[warn] {path} missing, {phase} falls back to base", flush=True)

    holder = {"side": "blue", "bf": None, "rf": None}

    def form_fn(_own_ids, _opp_ids):
        if holder["side"] == "blue":
            return holder["bf"], holder["rf"]
        return holder["rf"], holder["bf"]

    for a in assists.values():
        a.form_fn = form_fn

    stats = {
        p: {"n": 0, "base1": 0, "base3": 0, "sel1": 0, "sel3": 0, "cov": 0}
        for p in ("ban", "pick")
    }
    budget = args.max_rows if args.max_rows > 0 else 10**9
    done = 0
    logit_diff = args.logit_diff
    dump_features = args.dump_features.open("w", encoding="utf-8") if args.dump_features else None
    serve_logits: list[torch.Tensor] = []
    serve_meta: list[int] = []
    serve_phases: list[int] = []

    def line_arrays(team, key, gid):
        lu = lineups.get((str(key), int(gid)), {}).get(str(team), [])
        ids = [-1] * 5
        roles = [-1] * 5
        forms = np.zeros((5, 7), dtype=np.float32)
        fm = form_map.get((str(key), int(gid)), {}).get(str(team), {})
        for j, (name, role) in enumerate(lu[:5]):
            ids[j] = vocab.get(name, 0)
            roles[j] = int(role)
            if name in fm:
                forms[j] = fm[name]
        return (
            torch.tensor(ids, dtype=torch.long), torch.tensor(roles, dtype=torch.long), forms,
        )

    for match_id, series in oct_.groupby("match_id", sort=False):
        if done >= budget:
            break
        used: dict[str, set[int]] = {}
        for row in series.sort_values("game_no").itertuples(index=False):
            if done >= budget:
                break
            # as-of-date patch descriptor (offline to_data maps decision dates
            # the same way; feeding the latest descriptor was the serve skew)
            di = patch_desc["date_to_idx"].get(str(row.date)[:10]) if patch_desc else None
            if di is not None:
                runtime.patch_descriptor = torch.as_tensor(
                    patch_desc["features"][di], dtype=torch.float32
                )
            blue_bans = [int(x) for x in row.bans_blue]
            red_bans = [int(x) for x in row.bans_red]
            blue_picks = [int(x) for x in row.picks_blue]
            red_picks = [int(x) for x in row.picks_red]
            blue_team = str(row.blue_team_id)
            red_team = str(row.red_team_id)
            match_date = str(row.date)[:10]
            for assist in assists.values():
                assist.set_team_context(blue_team, red_team, match_date)
            used.setdefault(blue_team, set())
            used.setdefault(red_team, set())
            state = DraftState(
                hero_table=table, rules_ban_count=5, fearless=True,
                sequence_template="kpl", bo=int(row.bo), game_index=int(row.game_no),
                series_score_blue=int(row.series_score_blue_before or 0),
                series_score_red=int(row.series_score_red_before or 0),
                blue_used=set(used[blue_team]), red_used=set(used[red_team]),
            )
            bid = pid = rid =0
            counters = {"blue": {"ban": 0, "pick": 0}, "red": {"ban": 0, "pick": 0}}
            arrs = {("ban", "blue"): blue_bans, ("ban", "red"): red_bans,
                    ("pick", "blue"): blue_picks, ("pick", "red"): red_picks}
            assigned = []
            for action, side in state.sequence:
                arr = arrs[(action, side)]
                idx = counters[side][action]
                if idx >= len(arr):
                    assigned = None
                    break
                assigned.append(arr[idx])
                counters[side][action] = idx + 1
            if assigned is None:
                continue
            b_ids, b_roles, b_forms = line_arrays(blue_team, row.match_id, row.game_no)
            r_ids, r_roles, r_forms = line_arrays(red_team, row.match_id, row.game_no)
            runtime.blue_ids, runtime.blue_roles = b_ids, b_roles
            runtime.red_ids, runtime.red_roles = r_ids, r_roles
            runtime.lineup_form = torch.as_tensor(
                np.concatenate([b_forms, r_forms], axis=0), dtype=torch.float32
            )
            runtime.current_date = str(row.date)[:10]
            for step, (action, side) in enumerate(state.sequence):
                if done >= budget:
                    break
                holder["side"] = side
                holder["bf"], holder["rf"] = b_forms, r_forms
                hid = assigned[step]
                phase = "ban" if action == "ban" else "pick"
                out = assists[phase].topk(state, k=3) if phase in assists else None
                s = stats[phase]
                s["n"] += 1
                done += 1
                if out is not None:
                    s["base3"] += int(any(int(x["hero_id"]) == hid for x in out["base"]))
                    s["base1"] += int(int(out["base"][0]["hero_id"]) == hid)
                    if out.get("selector"):
                        s["sel3"] += int(any(int(x["hero_id"]) == hid for x in out["selector"]))
                        s["sel1"] += int(int(out["selector"][0]["hero_id"]) == hid)
                        s["cov"] += 1
                if logit_diff and done <= logit_diff:
                    a = assists[phase]
                    serve_logits.append(a.last_logits12.detach().clone())
                    serve_meta.append(int(a.base._meta_bonus(state) is not None))
                    serve_phases.append(int(state._phase_index()))
                if dump_features:
                    a = assists[phase]
                    feats = getattr(a, "last_features", None)
                    if feats is not None:
                        dump_features.write(json.dumps({
                            "match": str(match_id), "game": int(row.game_no), "step": int(step),
                            "phase": phase, "phase_index": int(state._phase_index()),
                            "cand": [int(c) for c in a.last_cand],
                            "feats": feats.numpy().round(6).tolist(),
                        }) + "\n")
                state.apply_hero_id(hid)
            used[blue_team].update(int(x) for x in state.picks("blue"))
            used[red_team].update(int(x) for x in state.picks("red"))
        if done and done % 1000 < 25:
            print(f"[replay] {done} decisions", flush=True)

    summary = {}
    for p, s in stats.items():
        nn = max(s["n"], 1)
        summary[p] = {
            "n": s["n"],
            "base_top1": s["base1"] / nn,
            "base_top3": s["base3"] / nn,
            "selector_top1": s["sel1"] / nn,
            "selector_top3": s["sel3"] / nn,
            "pool_coverage": s["cov"] / nn,
        }

    if logit_diff and serve_logits:
        blob = torch.load(args.cache, map_location="cpu", weights_only=False)
        off = blob["logits12"]["test"][: len(serve_logits)]
        srv = torch.stack(serve_logits)
        n_cmp = min(len(off), len(srv))
        off, srv = off[:n_cmp], srv[:n_cmp]
        # the cache stores -1e9 on illegal actions; comparing those against finite
        # serve values made the old mean|d| meaningless (it read ~1e9).  Compare
        # only where BOTH sides are legal, and report the masked agreement apart.
        legal = (off > -1e8) & (srv > -1e8)
        d = (off - srv)[legal]
        o_top = off.argsort(dim=-1, descending=True)[:, :5]
        s_top = srv.argsort(dim=-1, descending=True)[:, :5]
        overlap = np.mean([
            len(set(o.tolist()) & set(t.tolist())) / 5.0 for o, t in zip(o_top, s_top)
        ])
        argmax_match = float((off.argmax(dim=-1) == srv.argmax(dim=-1)).float().mean())
        # per-phase attribution of the residual mismatch
        ph_arr = np.asarray(serve_phases[:n_cmp])
        phase_match = {}
        for p in (0, 1, 2, 3):
            m = ph_arr == p
            if m.any():
                phase_match[f"phase{p}"] = float(
                    (off[m].argmax(dim=-1) == srv[m].argmax(dim=-1)).float().mean()
                )
        corr = float(np.corrcoef(
            off[legal].numpy().flatten(), srv[legal].numpy().flatten()
        )[0, 1])
        print(f"[logit-diff] n={n_cmp} legal={int(legal.sum())} corr={corr:.4f} "
              f"mean|d|={float(d.abs().mean()):.4f} "
              f"max|d|={float(d.abs().max()):.3f} top5_overlap={overlap:.3f} "
              f"argmax_match={argmax_match:.3f} meta_active={np.mean(serve_meta):.2f} "
              f"by_phase={json.dumps(phase_match)}")
        summary["logit_diff"] = {
            "n": n_cmp, "corr": corr, "mean_abs_diff": float(d.abs().mean()),
            "top5_overlap": float(overlap), "argmax_match": argmax_match,
            "argmax_match_by_phase": phase_match,
        }
    offline = json.loads(Path("reports/selector_v25_ensemble.json").read_text(encoding="utf-8"))["phases"]
    print(json.dumps(summary, indent=2))
    print("offline reference:", json.dumps(
        {p: {"ens_top3": offline[p]["ens_top3"], "base_top3": offline[p]["base_top3"]} for p in offline}, indent=2,
    ))
    args.out.write_text(json.dumps({"serve": summary, "offline": offline}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
