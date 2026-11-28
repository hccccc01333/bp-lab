"""预注册实验：selector 训练窗口结论在 2026-11 OOS 上的 forward 复验。

协议：docs/selector_forward_oos_protocol.md（先于任何结果数字写定）。
固定 test = 2026-11 的 8 个大场，由 bo7_blind_states_oos.json 的逐 step 状态重建为
合成 games 行；train/val 仍用 games.parquet。base logits：train/val 复用冻结
fullhist cache；test（11 月）用同一组冻结策略在合成 11 月 data 上逐行重新计算
（cache 不含 11 月）。唯一变量 = 训练窗口起点（M1 vs FULL）。

用法：
  $env:PY_SITE_PACKAGES='${PYTHON_SITE_PACKAGES}'
  .venv_llm\\Scripts\\python.exe scripts/experiment_selector_forward_oos.py --phases pick
产物：reports/selector_forward_oos_results.md / .json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
_site = os.environ.get("PY_SITE_PACKAGES")
if _site:
    sys.path.insert(0, _site)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_selector_v27 as v27  # noqa: E402
import evaluate_selector_v25 as v25  # noqa: E402
from evaluate_selector_v28 import append_composition  # noqa: E402
from evaluate_oct_holdout import build_table, load_data  # noqa: E402
from evaluate_candidate_fusion import (  # noqa: E402
    ListwiseSelector, model_logits, phase_blend, topk_hits,
)
from evaluate_camp_relation_prior import (  # noqa: E402
    ban_relation_prior, load_relation_matrices, relation_prior,
)
from evaluate_91m_meta_prior import feature_prior, load_daily, rolling_zscores  # noqa: E402
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, LEAGUES_PARQUET  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from tune_blend import logits_for as ppo_logits_for  # noqa: E402
import train_bc_seq as seq  # noqa: E402

PHASES = {"ban": {0, 2}, "pick": {1, 3}}
# 主对比：M1 - FULL（直接复验「短窗口优于全历史」）
ARMS = {
    "M1": ("2026-07-01", "2026-08-01"),
    "FULL": ("2024-10-01", "2026-08-01"),
}
CACHE = "runs/selector_v25_cache_fullhist.pt"
STATES = "reports/bo7_blind_states_oos.json"
META_NAMES = ["evt_win_30d", "evt_pick_30d", "evt_ban_30d"]


# --------------------------------------------------------------------------- #
# args (mirror the fullhist cache construction + sweep hyperparams)
# --------------------------------------------------------------------------- #
def make_args(raw_games: Path | None = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path(CACHE))
    ap.add_argument("--v12-dir", type=Path, default=Path("runs/bc_seq_v12a42"))
    ap.add_argument("--v12-dir2", type=Path, default=Path("runs/bc_seq_v12a43"))
    ap.add_argument("--v12-ppo", type=Path, default=Path("runs/agent_kpl_v12_patch/policy_ppo.pt"))
    ap.add_argument("--v9-dir", type=Path, default=Path("runs/bc_seq_v9a42"))
    ap.add_argument("--v9-dir2", type=Path, default=Path("runs/bc_seq_v9a43"))
    ap.add_argument("--meta", type=Path, default=Path("runs/agent_kpl_v12_patch/hero_meta.npz"))
    ap.add_argument("--patch-descriptors", type=Path, default=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"))
    ap.add_argument("--ranked-meta", type=Path, default=Path("data/processed/camp_ranked_meta.npz"))
    ap.add_argument("--relations", type=Path, default=Path("data/processed/camp_hero_relations_ui.jsonl"))
    ap.add_argument("--daily", type=Path, default=Path("data/processed/91m/hero_daily.parquet"))
    ap.add_argument("--raw-games", type=Path,
                    default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    ap.add_argument("--train-start", default="2024-10-01")
    ap.add_argument("--train-end", default="2026-08-01")
    ap.add_argument("--val-start", default="2026-09-01")
    ap.add_argument("--val-end", default="2026-10-01")
    ap.add_argument("--test-start", default="2026-11-01")
    ap.add_argument("--test-end", default="2026-12-01")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--sample-min-hits", type=int, default=2)
    ap.add_argument("--temps", type=float, nargs="+", default=[1.0, 1.25])
    ap.add_argument("--draws", type=int, default=32)
    a = ap.parse_args([])
    if raw_games is not None:
        a.raw_games = raw_games
    return a


# --------------------------------------------------------------------------- #
# reconstruct synthetic November games rows from per-step OOS states
# --------------------------------------------------------------------------- #
def build_nov_games(states_path: Path) -> tuple[pd.DataFrame, list[int], dict]:
    """Return (synthetic games DataFrame, expected action hero-ids in extract order, meta)."""
    states = json.loads(states_path.read_text(encoding="utf-8"))
    name2id = dict(zip(
        pd.read_parquet(HEROES_PARQUET)["hero_name"].astype(str),
        pd.read_parquet(HEROES_PARQUET)["hero_id"].astype(int),
    ))
    rows = []
    expected: list[int] = []          # action hero_id per decision, in extract order
    detail = []
    for match in states:
        mid = str(match["match_id"])
        date = f"{mid[:4]}-{mid[4:6]}-{mid[6:8]}"   # 2026110101 -> 2026-11-01
        blue_team = f"{mid}_B"
        red_team = f"{mid}_R"
        for game in sorted(match["games"], key=lambda g: int(g["game"])):
            gno = int(game["game"])
            steps = sorted(game["rows"], key=lambda r: int(r["step"]))
            if len(steps) != 20:
                raise RuntimeError(f"{mid} game {gno}: expected 20 steps, got {len(steps)}")
            bans_b, bans_r, picks_b, picks_r = [], [], [], []
            game_actions = []
            for r in steps:
                hid = int(name2id[str(r["actual"])])
                game_actions.append(hid)
                if r["type"] == "ban":
                    (bans_b if r["side"] == "blue" else bans_r).append(hid)
                elif r["type"] == "pick":
                    (picks_b if r["side"] == "blue" else picks_r).append(hid)
                else:
                    raise RuntimeError(f"unknown step type {r['type']!r}")
            if not (len(bans_b) == len(bans_r) == len(picks_b) == len(picks_r) == 5):
                raise RuntimeError(f"{mid} game {gno}: bad counts "
                                   f"{len(bans_b)}/{len(bans_r)}/{len(picks_b)}/{len(picks_r)}")
            score = steps[0]["_score"]
            rows.append({
                "battle_id": f"{mid}_{gno}",
                "match_id": mid,
                "date": pd.Timestamp(date),
                "year": 2026,
                "league_id": "OOS2026",
                "stage": "oos",
                "bo": 7,
                "game_no": gno,
                "game_index": gno,
                "series_score1_before": int(score[0]),
                "series_score2_before": int(score[1]),
                "series_score_blue_before": int(score[0]),
                "series_score_red_before": int(score[1]),
                "prev_game_win1": float("nan"),
                "team1_id": blue_team, "team1": blue_team,
                "team2_id": red_team, "team2": red_team,
                "team1_win": 1, "blue_win": 1,
                "blue_is_team1": True,
                "blue_team_id": blue_team, "blue_team": blue_team,
                "red_team_id": red_team, "red_team": red_team,
                "first_pick_team1": True, "last_pick_team1": False,
                "blue_has_first_pick": True,
                "ban_count": 5,
                "picks_blue": picks_b, "picks_red": picks_r,
                "picks_blue_names": [], "picks_red_names": [],
                "bans_blue": bans_b, "bans_red": bans_r,
                "bans_blue_names": [], "bans_red_names": [],
                "winner_id": blue_team,
                "elo1_pre": 1500.0, "elo2_pre": 1500.0, "elo_diff": 0.0,
                "games_team1_wins": int(score[0]), "games_team2_wins": int(score[1]),
                "decided_on_game7": False,
                "elo_blue": 1500.0, "elo_red": 1500.0, "elo_diff_blue": 0.0,
                "blue_is_favorite": 0,
            })
            expected.extend(game_actions)
            detail.append({"match_id": mid, "game_no": gno, "n_steps": len(game_actions)})
    df = pd.DataFrame(rows)
    meta = {"n_matches": df["match_id"].nunique(), "n_games": len(df),
            "n_decisions": len(expected), "per_game": detail}
    return df, expected, meta


# --------------------------------------------------------------------------- #
# faithful reconstruction when OOS states violate the KPL cross-game rules
# --------------------------------------------------------------------------- #
def rebuild_seq_state_nov(series, table, hero_pos, max_steps=20, series_context=False,
                          lineups_map=None, player_vocab=None, form_map=None,
                          ban_count=5, block_seed=None):
    """Copy of seq.rebuild_seq_state, but the legality mask only enforces
    *within-game* availability.

    The blind OOS replay that produced bo7_blind_states_oos.json allowed
    cross-game opponent bans (KPL rule 6.2) and fearless-pick repeats, which the
    standard DraftState.legal_mask forbids.  We keep the real per-side used sets
    in the observation features (feats[:,5:7], global len(own/opp_used)) so the
    reconstructed states stay faithful to the OOS snapshot, and only relax the
    action mask to the current game's picks/bans so every recorded action is
    reachable.  Everything else (sequence, observation, samples) is identical
    to seq.rebuild_seq_state.
    """
    from kplbp.env.draft import DraftState
    from train_bc_seq import SeqSample

    def _within_game_mask(self):
        H = self.n_heroes
        used_current = (set(self.blue_picks) | set(self.red_picks)
                        | set(self.blue_bans) | set(self.red_bans))
        blocked_pos = {self._hero_pos[h] for h in used_current if h in self._hero_pos}
        mask = np.ones(H, dtype=bool)
        if blocked_pos:
            mask[list(blocked_pos)] = False
        return mask

    used: dict[str, set[int]] = {}
    out: list[SeqSample] = []
    carry_h: list[int] = []
    carry_k: list[int] = []
    carry_s: list[int] = []
    for row in series.sort_values("game_no").itertuples(index=False):
        blue_bans = [int(x) for x in row.bans_blue]
        red_bans = [int(x) for x in row.bans_red]
        blue_picks = [int(x) for x in row.picks_blue]
        red_picks = [int(x) for x in row.picks_red]
        try:
            blue_win = float(getattr(row, "blue_win", 0.5))
        except (TypeError, ValueError):
            blue_win = 0.5
        if not np.isfinite(blue_win):
            blue_win = 0.5
        if len(blue_bans) < ban_count or len(red_bans) < ban_count:
            return [], "short_bans"
        blue_team = str(row.blue_team_id)
        red_team = str(row.red_team_id)
        bs = getattr(row, "series_score_blue_before", 0)
        rs = getattr(row, "series_score_red_before", 0)
        state = DraftState(
            hero_table=table, rules_ban_count=ban_count, fearless=True,
            sequence_template="kpl", bo=int(row.bo) if hasattr(row, "bo") else 7,
            game_index=int(row.game_no),
            series_score_blue=0 if pd.isna(bs) else int(bs),
            series_score_red=0 if pd.isna(rs) else int(rs),
            blue_used=set(used.get(blue_team, set())),
            red_used=set(used.get(red_team, set())),
        )
        state.legal_mask = lambda: _within_game_mask(state)  # noqa: E731 - instance override
        bids = {"blue": 0, "red": 0}
        pids = {"blue": 0, "red": 0}
        assigned: list[int] = []
        for action, side in state.sequence:
            arr = (blue_bans if side == "blue" else red_bans) if action == "ban" else (blue_picks if side == "blue" else red_picks)
            idx = bids if action == "ban" else pids
            if idx[side] >= len(arr):
                return [], f"missing_{action}_{side}"
            assigned.append(int(arr[idx[side]]))
            idx[side] += 1
        teams = lineups_map.get((str(row.match_id), int(row.game_no)), {}) if lineups_map else {}
        base_ids = [[-1] * 5, [-1] * 5]
        base_roles = [[-1] * 5, [-1] * 5]
        base_form = [np.zeros((5, 7), dtype=np.float32), np.zeros((5, 7), dtype=np.float32)]
        sides = {"blue": 0, "red": 1}
        for side in ("blue", "red"):
            team_id = blue_team if side == "blue" else red_team
            lineup = teams.get(team_id, [])
            forms = form_map.get((str(row.match_id), int(row.game_no)), {}).get(team_id, {}) if form_map else {}
            for j, (name, role) in enumerate(lineup[:5]):
                base_ids[sides[side]][j] = player_vocab.get(name, 0) if player_vocab else 0
                base_roles[sides[side]][j] = role
                if name in forms:
                    base_form[sides[side]][j] = forms[name]
        prefixes_h: list[int] = []
        prefixes_k: list[int] = []
        prefixes_s: list[int] = []
        game_samples: list[SeqSample] = []
        for step, (action, side) in enumerate(state.sequence):
            hid = assigned[step]
            pos = hero_pos.get(hid)
            if pos is None or not state.is_legal(pos):
                return [], "illegal_or_global_bp"
            obs = state.observe()
            hf = obs.hero_features
            binary = np.concatenate([hf[:, :7], hf[:, 9:15]], axis=1).T.astype(np.uint8)
            ph = np.full(max_steps, -1, dtype=np.int16)
            pk = np.zeros(max_steps, dtype=np.uint8)
            ps = np.zeros(max_steps, dtype=np.uint8)
            history_h = (carry_h + prefixes_h) if series_context else prefixes_h
            history_k = (carry_k + prefixes_k) if series_context else prefixes_k
            history_s = (carry_s + prefixes_s) if series_context else prefixes_s
            if len(history_h) > max_steps:
                history_h = history_h[-max_steps:]
                history_k = history_k[-max_steps:]
                history_s = history_s[-max_steps:]
            n = len(history_h)
            if n:
                ph[:n] = history_h
                pk[:n] = history_k
                ps[:n] = history_s
            game_samples.append(SeqSample(
                binary=binary, gf=obs.global_features.astype(np.float16),
                mask=obs.mask.astype(bool), action=pos, kind=action,
                phase=state._phase_index(), prefix_heroes=ph, prefix_kind=pk,
                prefix_side=ps, seq_len=n,
                own_team_id=str(row.blue_team_id if side == "blue" else row.red_team_id),
                opp_team_id=str(row.red_team_id if side == "blue" else row.blue_team_id),
                series_id=str(row.match_id), game_no=int(row.game_no),
                date=str(getattr(row, "date", "")), side=0 if side == "blue" else 1,
                lineup_ids=np.asarray(base_ids[0 if side == "blue" else 1] + base_ids[1 if side == "blue" else 0], dtype=np.int16),
                lineup_roles=np.asarray(base_roles[0 if side == "blue" else 1] + base_roles[1 if side == "blue" else 0], dtype=np.int16),
                lineup_form=np.concatenate([base_form[0 if side == "blue" else 1], base_form[1 if side == "blue" else 0]], axis=0),
                outcome=blue_win if side == "blue" else 1.0 - blue_win,
            ))
            prefixes_h.append(pos)
            prefixes_k.append(0 if action == "ban" else 1)
            prefixes_s.append(0 if side == "blue" else 1)
            state.apply(pos)
        if not state.done:
            return [], "incomplete"
        out.extend(game_samples)
        used.setdefault(blue_team, set()).update(blue_picks)
        used.setdefault(red_team, set()).update(red_picks)
        if series_context:
            carry_h.extend(prefixes_h)
            carry_k.extend(prefixes_k)
            carry_s.extend(prefixes_s)
    return out, None


# --------------------------------------------------------------------------- #
# splits, table, rows
# --------------------------------------------------------------------------- #
def load_splits_nov(args, nov_games: pd.DataFrame):
    """v27.load_splits logic, but test split = synthetic November games."""
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2024-10-01")].copy()
    leagues = pd.read_parquet(LEAGUES_PARQUET)
    if "league_name" in leagues.columns:
        games = games.merge(leagues[["league_id", "league_name"]], on="league_id", how="left")
        nov_games = nov_games.copy()
        nov_games["league_name"] = "OOS"
    games = games.sort_values(["match_id", "game_no"])
    splits = {
        "train": games[(games["date"] >= args.train_start) & (games["date"] < args.train_end)].copy(),
        "val": games[(games["date"] >= args.val_start) & (games["date"] < args.val_end)].copy(),
        "test": nov_games.copy(),
    }
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(
        (ROOT / "data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    # 11 月 OOS 不参与建表：cutoff=test_start -> 全部历史止于 10 月
    table = build_table(games, args.test_start, 42, heroes, hero_ids, args.meta)
    lineups_map, player_vocab, player_pool, form_map = seq.build_player_context(
        args.raw_games, table, "2026-07-01")
    patch_desc = seq.load_patch_descriptors(args.patch_descriptors)
    data = {}
    for k, v in splits.items():
        if k == "test":
            # Only the OOS split needs the relaxed within-game mask; train/val
            # stay on the exact original reconstruction.
            orig = seq.rebuild_seq_state
            seq.rebuild_seq_state = rebuild_seq_state_nov
            try:
                data[k] = load_data(v, table, 20, lineups_map, player_vocab, player_pool,
                                    form_map, patch_descriptors=patch_desc)[0]
            finally:
                seq.rebuild_seq_state = orig
        else:
            data[k] = load_data(v, table, 20, lineups_map, player_vocab, player_pool,
                                form_map, patch_descriptors=patch_desc)[0]
    print("[data] " + " ".join(f"{k}={len(v['actions'])}" for k, v in data.items()), flush=True)
    return data, table, hero_ids


# --------------------------------------------------------------------------- #
# base logits for November rows (frozen policies; cache has no November)
# --------------------------------------------------------------------------- #
def build_nov_cache(args, data_nov: dict, table, name_to_id: dict, nov_dates) -> dict:
    ppo = DraftPolicy.load(args.v12_ppo)

    def v12_logits(d):
        return phase_blend(ppo_logits_for(ppo, d),
                           model_logits([args.v12_dir, args.v12_dir2], d), d)

    counter, duo, trio, _ = load_relation_matrices(args.relations, table.hero_ids, name_to_id)
    logits12 = v12_logits(data_nov)
    logits9 = model_logits([args.v9_dir, args.v9_dir2], data_nov)
    rel = relation_prior(data_nov, counter, duo, trio, 0.5, 0.0)
    banrel = ban_relation_prior(data_nov, counter, duo, 1.0)
    daily = load_daily(args.daily)
    # rolling_zscores indexes its frame by the given dates; passing per-decision
    # dates (with many duplicates) makes frame.loc[date] return a 2-D slice.
    unique_dates = sorted(set(pd.Timestamp(d) for d in nov_dates))
    feats = rolling_zscores(daily, unique_dates, 30, table.hero_ids)
    meta = feature_prior(data_nov, feats, META_NAMES)

    ph = torch.as_tensor(data_nov["phases"], dtype=torch.long)

    def add_prior(logits, prior, alpha, phases_):
        m = torch.zeros_like(ph, dtype=torch.bool)
        for p in phases_:
            m |= ph == p
        return logits + alpha * torch.where(m.unsqueeze(1), prior, torch.zeros_like(prior))

    logits12 = add_prior(logits12, rel, 0.16, (1, 3))
    logits12 = add_prior(logits12, banrel, 0.08, (2,))
    logits12 = add_prior(logits12, meta, 0.40, (1, 2, 3))
    mask = torch.as_tensor(data_nov["mask"], dtype=torch.bool)
    hits12 = v25.sample_hits(logits12, mask, args.temps, args.draws, 4200)
    hits9 = v25.sample_hits(logits9, mask, args.temps, args.draws, 9200)
    return {"logits12": logits12, "logits9": logits9, "meta": meta,
            "rel": rel, "banrel": banrel, "hits12": hits12, "hits9": hits9}


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phases", nargs="+", default=["pick"], choices=["ban", "pick"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ap.add_argument("--states", type=Path, default=Path(STATES))
    ap.add_argument("--raw-games", type=Path, default=None,
                    help="empty jsonl placeholder; v29np drops player dims so context is irrelevant")
    ap.add_argument("--out", type=Path, default=Path("reports/selector_forward_oos_results.json"))
    cli = ap.parse_args()

    torch.set_num_threads(4)
    args = make_args(cli.raw_games)
    args.seeds = cli.seeds

    # 1) reconstruct November games + verify action labels
    nov_games, expected_actions, nov_meta = build_nov_games(cli.states)
    data, table, hero_ids = load_splits_nov(args, nov_games)
    hero_pos = {int(h): i for i, h in enumerate(table.hero_ids)}
    expected_positions = [hero_pos[h] for h in expected_actions]
    got_actions = data["test"]["actions"].tolist()
    if got_actions != expected_positions:
        bad = [i for i, (a, b) in enumerate(zip(got_actions, expected_positions)) if a != b]
        raise RuntimeError(f"action-label verification FAILED at {len(bad)} decisions "
                           f"(first idx {bad[:5]}); got {got_actions[:3]} vs exp {expected_positions[:3]}")
    print(f"[verify] action labels match state 'actual' on all {len(got_actions)} test decisions", flush=True)

    # 2) assemble combined cache: train/val from frozen fullhist, test from frozen policies
    frozen = torch.load(args.cache, map_location="cpu", weights_only=False)
    nov_cache = build_nov_cache(args, data["test"], table,
                                dict(zip(pd.read_parquet(HEROES_PARQUET)["hero_name"].astype(str),
                                         pd.read_parquet(HEROES_PARQUET)["hero_id"].astype(int))),
                                pd.to_datetime(data["test"]["dates"]).normalize())
    cache = {}
    for key in ("logits12", "logits9", "meta", "rel", "banrel", "hits12", "hits9"):
        cache[key] = {
            "train": frozen[key]["train"],
            "val": frozen[key]["val"],
            "test": nov_cache[key],
        }
    # sanity: shapes must align with the data splits
    for k in ("train", "val", "test"):
        assert cache["logits12"][k].shape[0] == len(data[k]["actions"]), (k, "logits len mismatch")

    camp_ban, camp_pick = v27.camp_vectors(args, table)
    # train/val rows are identical to the sweep (same cache, same wide+composition+
    # drop_player pipeline) and are reusable; only the November test rows are new.
    SWEEP_ROWS = ROOT / "runs/_window_sweep_rows.pt"
    rows_all = {}
    if SWEEP_ROWS.exists():
        blob = torch.load(SWEEP_ROWS, map_location="cpu", weights_only=False)
        if blob.get("cache") == CACHE and {"train", "val"} <= set(blob.get("rows", {})):
            rows_all["train"] = blob["rows"]["train"]
            rows_all["val"] = blob["rows"]["val"]
            print("[rows] reused train/val from", SWEEP_ROWS, flush=True)
    if not rows_all:
        rows_all = v27.build_rows_for_pool("wide", data, table, cache, camp_ban, camp_pick, args)
        rows_all = {k: append_composition(v, data[k], table) for k, v in rows_all.items()}
        rows_all = {k: v27.drop_player(v, 6) for k, v in rows_all.items()}
    else:
        # build ONLY the new 11月 test split rows (passing all splits would
        # needlessly rebuild the 61k train rows we just reused)
        test_data = {"test": data["test"]}
        test_cache = {k: {"test": v["test"]} for k, v in cache.items()}
        test_rows = v27.build_rows_for_pool("wide", test_data, table, test_cache,
                                            camp_ban, camp_pick, args)["test"]
        rows_all["test"] = v27.drop_player(append_composition(test_rows, data["test"], table), 6)
    days = [str(x)[:10] for x in data["train"]["dates"]]
    print(f"[rows] train={len(rows_all['train'])} val={len(rows_all['val'])} test={len(rows_all['test'])}", flush=True)

    out = {
        "protocol": "docs/selector_forward_oos_protocol.md",
        "cache": CACHE,
        "states": str(cli.states),
        "arms": ARMS,
        "primary_contrast": "M1 - FULL",
        "seeds": cli.seeds,
        "nov_data": nov_meta,
        "decision_rule": "pick Top-3: delta(M1-FULL)>0 AND paired-bootstrap CI lower bound>0",
        "phases": {},
    }

    for phase in cli.phases:
        ps = PHASES[phase]
        all_train = [r for r in rows_all["train"] if r["ph"] in ps]
        dated = [(r, days[r["di"]]) for r in all_train]
        va = [r for r in rows_all["val"] if r["ph"] in ps]
        te = [r for r in rows_all["test"] if r["ph"] in ps]
        arch = "attn" if phase == "ban" else "mlp"
        p = {"arch": arch, "n_test": len(te), "arms": {}}
        for name, (lo, hi) in ARMS.items():
            tr = [r for r, day in dated if lo <= day < hi]
            seed_hits = []
            seed_probs = []
            for sd in cli.seeds:
                torch.manual_seed(sd * 100 + v27.PHASE_SEED_OFFSET[phase])
                np.random.seed(sd)
                m = v27.SetAttentionRanker(tr[0]["x"].shape[1]) if arch == "attn" else v27.MaskedMLP(tr[0]["x"].shape[1])
                m = v27.fit_torch(m, tr, va, args)
                sc = v27.score_rows("torch", m, te)
                h1, h3 = v27.rank_metrics(te, sc)
                seed_hits.append((h1, h3))
                # probability vector per row (for cross-seed probability ensemble)
                probs = []
                for s in sc:
                    v = np.asarray(s, dtype=np.float64)
                    e = np.exp(v - v.max())
                    probs.append(e / e.sum())
                seed_probs.append(probs)
                print(f"  [{phase}/{name}] seed {sd} top1={h1.mean():.4f} top3={h3.mean():.4f}", flush=True)
            # probability ensemble: average per-row softmax probabilities across seeds
            ens_prob = [np.mean([sp[i] for sp in seed_probs], axis=0) for i in range(len(te))]
            e1, e3 = v27.rank_metrics(te, ens_prob)
            # sweep-consistent hit-mean ensemble (reference, same method as sweep script)
            ens1 = np.mean([s[0] for s in seed_hits], axis=0)
            ens3 = np.mean([s[1] for s in seed_hits], axis=0)
            p["arms"][name] = {
                "n_train": len(tr),
                "top1": round(float(e1.mean()), 4),
                "top3": round(float(e3.mean()), 4),
                "hitmean_top1": round(float(ens1.mean()), 4),
                "hitmean_top3": round(float(ens3.mean()), 4),
                "_hits1": e1, "_hits3": e3,
            }
            print(f"  [{phase}/{name}] PROB-ENS top3={e3.mean():.4f} "
                  f"| hit-mean top3={ens3.mean():.4f} n_train={len(tr)}", flush=True)

        # primary paired contrast M1 - FULL
        m1 = p["arms"]["M1"]["_hits3"]
        full = p["arms"]["FULL"]["_hits3"]
        pd_ = v27.paired_delta(full, m1)   # after=M1, base=FULL -> delta = M1-FULL
        p["paired_M1_minus_FULL_top3"] = pd_
        if "pick" in cli.phases and phase == "pick":
            p["primary_verdict"] = ("POSITIVE_REPLICATION" if pd_["delta"] > 0 and pd_["ci95"][0] > 0
                                    else "NOT_REPLICATED")
        for arm in p["arms"].values():
            arm.pop("_hits1", None)
            arm.pop("_hits3", None)
        out["phases"][phase] = p

    out_path = ROOT / cli.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[out]", out_path, flush=True)

    # markdown report
    md = ["# Selector forward OOS 复验结果（2026-11）", "",
          f"- 协议：`docs/selector_forward_oos_protocol.md`（先于结果写定）",
          f"- test：{nov_meta['n_matches']} 个大场 / {nov_meta['n_games']} 局 / {nov_meta['n_decisions']} 个决策，"
          "由 `bo7_blind_states_oos.json` 逐 step 状态重建；动作标签逐决策校验通过。",
          f"- 冻结 cache：`{CACHE}`（train/val）；11 月 base logits 用同一组冻结策略逐行重算。",
          f"- seeds：{cli.seeds}（概率集成，另附 hit-mean 参考）；唯一变量 = 训练窗口起点。",
          "- ban 阶段：本次未运行（时间成本；按协议 §4.5 为可选项，不参与主判定）。", ""]
    for phase, p in out["phases"].items():
        md.append(f"## {phase} 阶段")
        md.append("")
        md.append("| 臂 | 训练窗口 | n_train | Top-1 | Top-3 |")
        md.append("|---|---|---:|---:|---:|")
        for name, (lo, hi) in ARMS.items():
            a = p["arms"][name]
            md.append(f"| {name} | {lo}..{hi} | {a['n_train']} | {a['top1']:.4f} | {a['top3']:.4f} |")
        md.append("")
        d = p["paired_M1_minus_FULL_top3"]
        md.append(f"- 主对比 M1−FULL Top-3：Δ={d['delta']:+.4f}，"
                  f"95% CI=[{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]（决策级配对 bootstrap）。")
        if "primary_verdict" in p:
            verdict = {"POSITIVE_REPLICATION": "正向复验（Δ>0 且 CI 下界>0）",
                       "NOT_REPLICATED": "未复验正向增益"}[p["primary_verdict"]]
            md.append(f"- **判定：{verdict}**。")
        md.append("")
    md.append("## 边界")
    md.append("")
    md.append("- 单评委（selector）/ 单月（2026-11）/ 8 个大场；配对 bootstrap 为决策级，未做 series 聚类，CI 可能偏窄。")
    md.append("- 11 月比赛行由动作前状态重建（末步 pick 已并入）；胜负为占位值；11 月 meta 先验可能因 daily 不覆盖而为 0（两臂一致）。")
    md.append("")
    md_path = ROOT / "reports/selector_forward_oos_results.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(md), encoding="utf-8")
    print("[out]", md_path, flush=True)


if __name__ == "__main__":
    main()
