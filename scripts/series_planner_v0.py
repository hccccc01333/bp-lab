"""Series planner v0: series-aware action scoring on top of the base runtime.

Two modules on top of the series-blind v12 blend:

1.  cross-game denial (ban phases, game >= 2): boost heroes the OPPONENT
    used earlier in the series (+ extra if they won with them);
2.  own remaining comfort (pick phases, game >= 2): boost heroes that are
    still legal and high-mastery for our lineup (player_pool rows).

Calibration: alpha/beta swept on October series (parquet replay, series-blind
base logits from the v25 cache); the picked pair is then applied unchanged to
the November official match JSONs (clean OOS).  Metrics: coach-action rank of
the base scorer vs the series-aware scorer (paired), plus the HeroValueModel
value margin of the resulting draft at game end.

Run:
    python scripts/series_planner_v0.py --mode calibrate
    python scripts/series_planner_v0.py --mode forward \
      --history "${KPL_SOURCE_ROOT}/data/history"
"""

from __future__ import annotations
import os

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kplbp.env.draft import DraftState, HeroTable, apply_meta_override  # noqa: E402
from kplbp.env.value import HeroValueModel  # noqa: E402
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from kplbp.rl.seq_policy import SeqDraftPolicy  # noqa: E402
from kplbp.rl.seq_runtime import SeqBlendRuntime  # noqa: E402
from evaluate_camp_relation_prior import load_relation_matrices  # noqa: E402
import train_bc_seq as seq  # noqa: E402


def build_runtime(model_dir: Path, raw_games: Path):
    torch.set_num_threads(1)
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(
        Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    table = HeroTable.from_frame(heroes, hero_ids)
    apply_meta_override(table, model_dir / "hero_meta.npz")
    ppo = DraftPolicy.load(model_dir / "policy_ppo.pt")
    s1 = SeqDraftPolicy.load(model_dir / "policy_seq.pt")
    s2 = SeqDraftPolicy.load(model_dir / "policy_seq_s43.pt")
    runtime = SeqBlendRuntime(ppo=ppo, seq=s1, seq2=s2, table=table,
                              seq_weights=(0.9, 0.9, 1.0, 0.6), temperature=1.0)
    name_to_id = dict(zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int)))
    counter, duo, trio, _ = load_relation_matrices(
        Path("data/processed/camp_hero_relations_ui.jsonl"), table.hero_ids, name_to_id)
    rel_ids = tuple(int(h) for h in table.hero_ids)
    runtime.set_relation_prior(counter=counter, duo=duo, trio=trio, hero_ids=rel_ids,
                               alpha_pick=0.16, alpha_ban=0.08, w_duo_pick=0.5, w_duo_ban=1.0)
    meta = np.load(Path("data/processed/91m/meta_prior.npz"))
    runtime.set_meta_prior(dates=tuple(str(x) for x in meta["dates"].tolist()),
                           matrix=meta["prior"],
                           hero_ids=tuple(int(x) for x in meta["hero_ids"].tolist()), alpha=0.40)
    lineups, vocab, pool, form_map = seq.build_player_context(raw_games, table, "2026-07-01")
    runtime.player_pool = torch.as_tensor(pool, dtype=torch.float32)
    desc = seq.load_patch_descriptors(model_dir / "patch_descriptors.npz")
    return runtime, table, desc, lineups, vocab, form_map


def calibrate(runtime, table, desc, lineups, vocab, form_map, games: pd.DataFrame, alphas, betas):
    """Sweep alpha/beta on October series; base logits come from the cache."""
    blob = torch.load(Path("runs/selector_v25_cache.pt"), map_location="cpu", weights_only=False)
    d = blob["logits12"]["test"]
    pos_of = {hid: i for i, hid in enumerate(table.hero_ids)}
    role_map = {}
    for teams in lineups.values():
        for lineup in teams.values():
            for name, role in lineup:
                role_map.setdefault(name, int(role))

    # series usage reconstruction over ALL series (for used/won pools)
    used: dict[str, set[int]] = defaultdict(set)
    won: dict[str, set[int]] = defaultdict(set)
    series_of = {}
    for mid, grp in games.groupby("match_id", sort=False):
        for row in grp.sort_values("game_no").itertuples(index=False):
            bw = int(row.blue_win) == 1
            for side, picks in (("blue", [int(x) for x in row.picks_blue]),
                                ("red", [int(x) for x in row.picks_red])):
                key = f"{mid}:{side}"
                series_of[(str(row.match_id), int(row.game_no), side)] = key
                if bw == (side == "blue"):
                    won[key].update(picks)
                used[key].update(picks)

    oct_ = games[(games["date"] >= "2026-10-01") & (games["date"] < "2026-11-01")]
    # per-decision: (row, kind, side, step, hero_id) via template replay; base
    # rank from the cache positionally (load_data order == game/template order)
    decisions = []
    for row in oct_.itertuples(index=False):
        if any(pos_of.get(int(h)) is None
               for arr in (row.bans_blue, row.bans_red, row.picks_blue, row.picks_red) for h in arr):
            continue
        arrs = {("ban", "blue"): [int(x) for x in row.bans_blue],
                ("ban", "red"): [int(x) for x in row.bans_red],
                ("pick", "blue"): [int(x) for x in row.picks_blue],
                ("pick", "red"): [int(x) for x in row.picks_red]}
        bs, rs = int(row.series_score_blue_before or 0), int(row.series_score_red_before or 0)
        skey = series_of.get((str(row.match_id), int(row.game_no), "blue"))
        counters = {"blue": {"ban": 0, "pick": 0}, "red": {"ban": 0, "pick": 0}}
        for kind, side in kpl_sequence(table, int(row.bo), int(row.game_no), bs, rs):
            arr = arrs[(kind, side)]
            i = counters[side][kind]
            if i >= len(arr):
                break
            hid = arr[i]
            counters[side][kind] = i + 1
            decisions.append((kind, side, hid, skey, int(row.game_no)))
    n = min(len(decisions), d.shape[0])
    order = d.argsort(dim=-1, descending=True)
    pos_act = torch.as_tensor([pos_of[t[2]] for t in decisions[:n]])

    results = {}
    for alpha in alphas:
        for beta in betas:
            h1 = h3 = base1 = base3 = 0
            n_ban = 0
            for i in range(n):
                kind, side, hid, skey, game_no = decisions[i]
                if kind != "ban" or game_no < 2:
                    continue  # alpha only touches series bans; report that subset
                n_ban += 1
                row_logits = d[i]
                adj = torch.zeros_like(row_logits)
                if skey is not None:
                    opp = f"{skey.rsplit(':', 1)[0]}:{'red' if side == 'blue' else 'blue'}"
                    for h in used.get(opp, ()):  # cross-game denial
                        p = pos_of.get(h)
                        if p is not None:
                            adj[p] += alpha * (1.5 if h in won.get(opp, ()) else 1.0)
                lg = row_logits + adj
                o = lg.argsort(descending=True)
                p_act = pos_act[i]
                base_rank = int((order[i] == p_act).nonzero()[0, 0]) + 1
                new_rank = int((o == p_act).nonzero()[0, 0]) + 1
                base1 += base_rank == 1
                base3 += base_rank <= 3
                h1 += new_rank == 1
                h3 += new_rank <= 3
            nb = max(n_ban, 1)
            results[f"a{alpha}_b{beta}"] = {
                "n_bans": n_ban,
                "base_top1": base1 / nb, "base_top3": base3 / nb,
                "series_top1": h1 / nb, "series_top3": h3 / nb,
            }
    return results


def kpl_sequence(table, bo, game_no, sb, sr):
    st = DraftState(hero_table=table, rules_ban_count=5, fearless=True,
                    sequence_template="kpl", bo=bo, game_index=game_no,
                    series_score_blue=sb, series_score_red=sr)
    return list(st.sequence)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["calibrate", "forward"], default="calibrate")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.15, 0.3, 0.5, 0.8])
    ap.add_argument("--betas", type=float, nargs="+", default=[0.0])
    ap.add_argument("--history", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("reports/series_planner_v0.json"))
    args = ap.parse_args()

    model_dir = Path("runs/agent_kpl_v12_patch")
    raw = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"
    runtime, table, desc, lineups, vocab, form_map = build_runtime(model_dir, raw)

    if args.mode == "calibrate":
        games = pd.read_parquet(GAMES_PARQUET)
        games = games[(games["ban_count"] == 5) & (games["date"] >= "2024-10-01")].copy()
        games = games.sort_values(["match_id", "game_no"])
        res = calibrate(runtime, table, desc, lineups, vocab, form_map, games, args.alphas, args.betas)
        args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        print(f"[out] {args.out}")
        return

    # forward mode: apply a fixed (alpha, beta) to November match JSONs
    raise SystemExit("forward mode: run scripts/forward_nov.py style replay (next step)")


if __name__ == "__main__":
    main()
