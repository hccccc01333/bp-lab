"""Behavior cloning with a sequence Transformer on KPL 5-ban drafts.

Compares against the set-based BC on the same temporal hold-out.  Prefix
actions (hero, ban/pick, side) are encoded by a small Transformer; candidate
heroes are scored with the current state's hero features.

Usage:
    python scripts/train_bc_seq.py --epochs 15
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kplbp.env.draft import DraftState, HeroTable  # noqa: E402
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, LEAGUES_PARQUET, REPORTS_DIR, RUNS_DIR  # noqa: E402
from kplbp.rl.seq_policy import SeqDraftPolicy, SeqPolicyConfig  # noqa: E402
import train_bc_kpl as bc  # noqa: E402

MAX_STEPS = 20


@dataclass
class SeqSample:
    binary: np.ndarray
    gf: np.ndarray
    mask: np.ndarray
    action: int
    kind: str
    phase: int
    prefix_heroes: np.ndarray
    prefix_kind: np.ndarray
    prefix_side: np.ndarray
    seq_len: int
    own_team_id: str
    opp_team_id: str
    series_id: str
    game_no: int
    date: str = ""
    side: int = 0
    lineup_ids: np.ndarray | None = None
    lineup_roles: np.ndarray | None = None
    lineup_form: np.ndarray | None = None
    outcome: float = 0.5


def build_player_context(
    raw_path: Path,
    table: HeroTable,
    pool_cutoff: str,
) -> tuple[
    dict[tuple[str, int], dict[str, list[tuple[str, int]]]],
    dict[str, int],
    np.ndarray,
    dict[tuple[str, int], dict[str, dict[str, np.ndarray]]],
]:
    """Build portfolio pools, lineups, and as-of-date recent form.

    Lineups are known before the draft; player hero pools only use games
    before ``pool_cutoff``.  Recent-form vectors are computed from each
    player's previous 20 games, so they are point-in-time by construction.
    """
    hero_pos = {hid: i for i, hid in enumerate(table.hero_ids)}
    cutoff = pd.Timestamp(pool_cutoff)
    counts: dict[str, Counter] = defaultdict(Counter)
    lineups: dict[tuple[str, int], dict[str, list[tuple[str, int]]]] = {}
    form_map: dict[tuple[str, int], dict[str, dict[str, np.ndarray]]] = {}
    history: dict[str, list[tuple]] = defaultdict(list)
    records = []
    with raw_path.open(encoding="utf-8") as fh:
        for line in fh:
            records.append(json.loads(line))
    records.sort(key=lambda g: (str(g.get("date", "")), str(g.get("match_id", "")), int(g.get("game_no", 0))))

    def form_vector(player: str, n_heroes: int) -> np.ndarray:
        hist = history.get(player, [])[-20:]
        if not hist:
            return np.zeros(7, dtype=np.float32)
        n = len(hist)
        wins = sum(x[0] for x in hist)
        kda = np.mean([(x[1] + x[2]) / max(x[3], 1) for x in hist])
        dmg = np.mean([x[4] for x in hist])
        gold = np.mean([x[5] for x in hist])
        heroes = Counter(x[6] for x in hist)
        probs = np.array(list(heroes.values()), dtype=np.float64) / n
        entropy = float(-(probs * np.log(probs + 1e-9)).sum() / np.log(max(n_heroes, 2)))
        uniq = len(heroes) / max(n, 1)
        return np.asarray(
            [
                (wins + 1.0) / (n + 2.0),
                np.clip(kda / 8.0, 0.0, 2.0),
                dmg,
                gold,
                entropy,
                uniq,
                min(n, 20) / 20.0,
            ],
            dtype=np.float32,
        )

    for g in records:
        key = (str(g.get("match_id")), int(g.get("game_no", 0)))
        date = pd.Timestamp(str(g.get("date", "")))
        teams = {}
        current = []
        y = g.get("y")
        y = float(y) if y is not None else 0.5
        for side, team_id, players in (
            (1, g.get("team1_id"), g.get("players1")),
            (2, g.get("team2_id"), g.get("players2")),
        ):
            if team_id is None or not players:
                continue
            total_gold = sum(float(p.get("gold") or 0.0) for p in players) or 1.0
            lineup = []
            team_form = {}
            for j, p in enumerate(players[:5]):
                name = str(p.get("name") or "")
                if not name:
                    continue
                try:
                    role = int(p.get("position", j))
                except (TypeError, ValueError):
                    role = 5
                lineup.append((name, max(0, min(5, role))))
                team_form[name] = form_vector(name, len(table.hero_ids))
                hid = p.get("hero_id")
                if date < cutoff and hid is not None:
                    pos = hero_pos.get(int(hid))
                    if pos is not None:
                        counts[name][pos] += 1
                current.append(
                    (
                        name,
                        side,
                        int(p.get("hero_id") or 0),
                        y if side == 1 else 1.0 - y,
                        float(p.get("kill_num") or 0.0),
                        float(p.get("assist_num") or 0.0),
                        float(p.get("death_num") or 0.0),
                        float(p.get("hurt_to_hero_total_rate") or 0.0),
                        float(p.get("gold") or 0.0) / total_gold,
                    )
                )
            if len(lineup) == 5:
                teams[str(team_id)] = lineup
                form_map.setdefault(key, {})[str(team_id)] = team_form
        if teams:
            lineups[key] = teams
        for name, _side, hero, won, k, a, d, dmg, gold in current:
            pos = hero_pos.get(int(hero)) if hero else None
            history[name].append((won, k, a, d, dmg, gold, pos if pos is not None else -1))

    names = sorted({name for teams in lineups.values() for lineup in teams.values() for name, _ in lineup})
    vocab = {name: i + 1 for i, name in enumerate(names)}
    pool = np.zeros((len(vocab) + 1, len(table.hero_ids)), dtype=np.float32)
    for name, c in counts.items():
        idx = vocab.get(name)
        if idx is None or not c:
            continue
        total = float(sum(c.values()))
        for hid, n in c.items():
            pool[idx, hid] = n / total
    return lineups, vocab, pool, form_map


def load_hero_versions(path: Path) -> dict:
    payload = np.load(path, allow_pickle=False)
    dates = [str(x) for x in payload["dates"].tolist()]
    hero_ids = [int(x) for x in payload["hero_ids"].tolist()]
    feats = payload["features"].astype(np.float16)
    return {
        "date_to_idx": {d: i for i, d in enumerate(dates)},
        "hero_ids": hero_ids,
        "features": feats,
    }


def rebuild_seq_state(
    series: pd.DataFrame,
    table: HeroTable,
    hero_pos: dict[int, int],
    max_steps: int = MAX_STEPS,
    series_context: bool = False,
    lineups_map: dict[tuple[str, int], dict[str, list[tuple[str, int]]]] | None = None,
    player_vocab: dict[str, int] | None = None,
    form_map: dict[tuple[str, int], dict[str, dict[str, np.ndarray]]] | None = None,
    ban_count: int = 5,
    block_seed: int | None = None,
) -> tuple[list[SeqSample], str | None]:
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
            hero_table=table,
            rules_ban_count=ban_count,
            fearless=True,
            sequence_template="kpl",
            bo=int(row.bo) if hasattr(row, "bo") else 7,
            game_index=int(row.game_no),
            series_score_blue=0 if pd.isna(bs) else int(bs),
            series_score_red=0 if pd.isna(rs) else int(rs),
            blue_used=set(used.get(blue_team, set())),
            red_used=set(used.get(red_team, set())),
        )
        # Assign hero ids to the canonical sequence first.  Then optionally
        # shuffle each same-team consecutive pick block: the archive only
        # preserves the set of the two picks, not their internal order.
        bids = {"blue": 0, "red": 0}
        pids = {"blue": 0, "red": 0}
        assigned: list[int] = []
        for action, side in state.sequence:
            if action == "ban":
                arr = blue_bans if side == "blue" else red_bans
                idx = bids
            else:
                arr = blue_picks if side == "blue" else red_picks
                idx = pids
            if idx[side] >= len(arr):
                return [], f"missing_{action}_{side}"
            assigned.append(int(arr[idx[side]]))
            idx[side] += 1
        if block_seed is not None:
            rng = np.random.default_rng(block_seed + int(row.game_no))
            i = 0
            while i < len(state.sequence):
                if state.sequence[i][0] == "pick":
                    j = i
                    while j < len(state.sequence) and state.sequence[j] == state.sequence[i]:
                        j += 1
                    if j - i > 1:
                        block = assigned[i:j]
                        rng.shuffle(block)
                        assigned[i:j] = block
                    i = j
                else:
                    i += 1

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
            game_samples.append(
                SeqSample(
                    binary=binary,
                    gf=obs.global_features.astype(np.float16),
                    mask=obs.mask.astype(bool),
                    action=pos,
                    kind=action,
                    phase=state._phase_index(),
                    prefix_heroes=ph,
                    prefix_kind=pk,
                    prefix_side=ps,
                    seq_len=n,
                    own_team_id=str(row.blue_team_id if side == "blue" else row.red_team_id),
                    opp_team_id=str(row.red_team_id if side == "blue" else row.blue_team_id),
                    series_id=str(row.match_id),
                    game_no=int(row.game_no),
                    date=str(getattr(row, "date", "")),
                    side=0 if side == "blue" else 1,
                    lineup_ids=np.asarray(
                        base_ids[0 if side == "blue" else 1]
                        + base_ids[1 if side == "blue" else 0],
                        dtype=np.int16,
                    ),
                    lineup_roles=np.asarray(
                        base_roles[0 if side == "blue" else 1]
                        + base_roles[1 if side == "blue" else 0],
                        dtype=np.int16,
                    ),
                    lineup_form=np.concatenate(
                        [
                            base_form[0 if side == "blue" else 1],
                            base_form[1 if side == "blue" else 0],
                        ],
                        axis=0,
                    ),
                    outcome=blue_win if side == "blue" else 1.0 - blue_win,
                )
            )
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


def extract(
    games: pd.DataFrame,
    table: HeroTable,
    max_steps: int = MAX_STEPS,
    series_context: bool = False,
    lineups_map: dict[tuple[str, int], dict[str, list[tuple[str, int]]]] | None = None,
    player_vocab: dict[str, int] | None = None,
    form_map: dict[tuple[str, int], dict[str, dict[str, np.ndarray]]] | None = None,
    ban_count: int = 5,
    block_seed: int | None = None,
) -> tuple[list[SeqSample], dict]:
    hero_pos = {hid: i for i, hid in enumerate(table.hero_ids)}
    samples: list[SeqSample] = []
    issues: dict[str, int] = {}
    ok = 0
    for _, series in games.groupby("match_id", sort=False):
        seq, err = rebuild_seq_state(
            series,
            table,
            hero_pos,
            max_steps,
            series_context,
            lineups_map,
            player_vocab,
            form_map,
            ban_count,
            block_seed,
        )
        if err:
            issues[err] = issues.get(err, 0) + 1
            continue
        ok += 1
        samples.extend(seq)
    return samples, {"series": int(games["match_id"].nunique()), "series_ok": ok, "samples": len(samples), "issues": issues}


def load_patch_calendar(path: Path) -> dict:
    payload = np.load(path, allow_pickle=False)
    dates = [str(x) for x in payload["dates"].tolist()]
    patch_id = payload["patch_id"].tolist()
    return {"date_to_patch": {d: int(p) for d, p in zip(dates, patch_id)}}


def load_patch_descriptors(path: Path) -> dict:
    payload = np.load(path, allow_pickle=False)
    dates = [str(x) for x in payload["dates"].tolist()]
    return {
        "date_to_idx": {d: i for i, d in enumerate(dates)},
        "features": payload["descriptors"].astype(np.float32),
    }


def load_meta_prior(path: Path) -> dict:
    payload = np.load(path, allow_pickle=False)
    dates = [str(x) for x in payload["dates"].tolist()]
    return {
        "date_to_idx": {d: i for i, d in enumerate(dates)},
        "prior": payload["prior"].astype(np.float32),
    }


def to_data(
    samples: list[SeqSample],
    table: HeroTable,
    team_to_idx: dict[str, int] | None = None,
    player_pool: np.ndarray | None = None,
    hero_versions: dict | None = None,
    patch_calendar: dict | None = None,
    max_patch: int | None = None,
    patch_descriptors: dict | None = None,
    meta_prior: dict | None = None,
) -> dict:
    max_steps = len(samples[0].prefix_heroes) if samples else MAX_STEPS
    team_to_idx = team_to_idx or {}
    dates = np.asarray([s.date for s in samples], dtype="datetime64[D]") if samples else np.asarray([], dtype="datetime64[D]")
    if len(dates):
        days = (dates - np.datetime64("2024-10-01")).astype("timedelta64[D]").astype(np.float32)
        months = dates.astype("datetime64[M]").astype(np.int64) % 12
        time_features = np.stack(
            [days / 730.0, np.sin(2 * np.pi * months / 12.0), np.cos(2 * np.pi * months / 12.0)],
            axis=1,
        ).astype(np.float32)
    else:
        time_features = np.zeros((0, 3), dtype=np.float32)
    data = {
        "binary": torch.as_tensor(np.stack([s.binary for s in samples]), dtype=torch.uint8),
        "gf": torch.as_tensor(np.stack([s.gf for s in samples]), dtype=torch.float16),
        "mask": torch.as_tensor(np.stack([s.mask for s in samples]), dtype=torch.bool),
        "actions": torch.as_tensor([s.action for s in samples], dtype=torch.long),
        "outcome": torch.as_tensor([s.outcome for s in samples], dtype=torch.float32),
        "prefix_heroes": torch.as_tensor(np.stack([s.prefix_heroes for s in samples]), dtype=torch.long),
        "prefix_kind": torch.as_tensor(np.stack([s.prefix_kind for s in samples]), dtype=torch.long),
        "prefix_side": torch.as_tensor(np.stack([s.prefix_side for s in samples]), dtype=torch.long),
        "seq_len": torch.as_tensor([s.seq_len for s in samples], dtype=torch.long),
        "series_ids": [s.series_id for s in samples],
        "game_nos": [s.game_no for s in samples],
        "dates": np.asarray([s.date for s in samples], dtype="datetime64[ns]"),
        "sides": torch.as_tensor([s.side for s in samples], dtype=torch.long),
        "team_id": torch.as_tensor([team_to_idx.get(str(s.own_team_id), 0) for s in samples], dtype=torch.long),
        "opp_team_id": torch.as_tensor([team_to_idx.get(str(s.opp_team_id), 0) for s in samples], dtype=torch.long),
        "kinds": [s.kind for s in samples],
        "phases": [s.phase for s in samples],
        "meta_pick": torch.as_tensor(table.meta_pick_rate, dtype=torch.float32),
        "meta_ban": torch.as_tensor(table.meta_ban_rate, dtype=torch.float32),
        "roles": torch.as_tensor(table.role_onehot, dtype=torch.float32),
        "time_features": torch.as_tensor(time_features, dtype=torch.float32),
    }
    if samples and samples[0].lineup_ids is not None and player_pool is not None:
        data["lineup_ids"] = torch.as_tensor(np.stack([s.lineup_ids for s in samples]), dtype=torch.long)
        data["lineup_roles"] = torch.as_tensor(np.stack([s.lineup_roles for s in samples]), dtype=torch.long)
        if samples[0].lineup_form is not None:
            data["lineup_form"] = torch.as_tensor(np.stack([s.lineup_form for s in samples]), dtype=torch.float32)
    if player_pool is not None:
        data["player_pool"] = torch.as_tensor(player_pool, dtype=torch.float32)
    if hero_versions is not None:
        row_of = {hid: i for i, hid in enumerate(hero_versions["hero_ids"])}
        dyn = np.zeros((len(samples), table.n_heroes, 4), dtype=np.float16)
        for i, s in enumerate(samples):
            day = str(s.date)[:10]
            di = hero_versions["date_to_idx"].get(day)
            if di is None:
                continue
            for j, hid in enumerate(table.hero_ids):
                r = row_of.get(int(hid))
                if r is not None:
                    dyn[i, j] = hero_versions["features"][di, r]
        data["dynamic_hero_features"] = torch.as_tensor(dyn, dtype=torch.float16)
    if patch_calendar is not None:
        pids = []
        for s in samples:
            p = patch_calendar["date_to_patch"].get(str(s.date)[:10], 0)
            if max_patch is not None and p > max_patch:
                p = 0
            pids.append(p)
        data["patch_id"] = torch.as_tensor(pids, dtype=torch.long)
    if patch_descriptors is not None:
        dim = patch_descriptors["features"].shape[1]
        desc = np.zeros((len(samples), dim), dtype=np.float32)
        for i, s in enumerate(samples):
            di = patch_descriptors["date_to_idx"].get(str(s.date)[:10])
            if di is not None:
                desc[i] = patch_descriptors["features"][di]
        data["patch_descriptor"] = torch.as_tensor(desc, dtype=torch.float32)
    if meta_prior is not None:
        dim = meta_prior["prior"].shape[1]
        feats = np.zeros((len(samples), dim), dtype=np.float32)
        for i, s in enumerate(samples):
            di = meta_prior["date_to_idx"].get(str(s.date)[:10])
            if di is not None:
                feats[i] = meta_prior["prior"][di]
        data["meta_features"] = torch.as_tensor(feats, dtype=torch.float32)
    return data


def batch(data: dict, idx: torch.Tensor) -> tuple:
    hf, gf, mask = bc.batch_features(data, idx)
    base = (
        data["prefix_heroes"][idx],
        data["prefix_kind"][idx],
        data["prefix_side"][idx],
        data["seq_len"][idx],
        hf,
        gf,
        mask,
        data["team_id"][idx],
        data["opp_team_id"][idx],
    )
    dyn = data["dynamic_hero_features"][idx] if "dynamic_hero_features" in data else None
    patch = data["patch_id"][idx] if "patch_id" in data else None
    desc = data["patch_descriptor"][idx] if "patch_descriptor" in data else None
    meta = data["meta_features"][idx] if "meta_features" in data else None
    if "lineup_ids" in data:
        ids = data["lineup_ids"][idx]
        roles = data["lineup_roles"][idx]
        pool = data["player_pool"][ids.clamp(min=0)]
        form = data["lineup_form"][idx] if "lineup_form" in data else None
        return base + (ids, roles, pool, form, data["time_features"][idx], dyn, patch, desc, meta)
    return base + (None, None, None, None, data["time_features"][idx], dyn, patch, desc, meta)


def train_model(
    train_data: dict,
    val_data: dict,
    n_heroes: int,
    args,
    init_path: Path | None = None,
    n_teams: int = 0,
    n_players: int = 0,
    n_lineup_features: int = 0,
    n_lineup_form_features: int = 0,
    n_time_features: int = 0,
    n_dynamic_hero_features: int = 0,
    n_patches: int = 0,
    n_patch_desc_features: int = 0,
    n_meta_features: int = 0,
    n_affinity_features: int = 0,
    use_affinity_bias: bool = False,
) -> tuple[SeqDraftPolicy, dict]:
    torch.manual_seed(args.seed)
    model = SeqDraftPolicy(
        SeqPolicyConfig(
            n_heroes=n_heroes,
            d_model=args.d_model,
            n_heads=args.heads,
            n_layers=args.layers,
            dropout=args.dropout,
            max_steps=args.max_steps,
            n_teams=n_teams,
            n_players=n_players,
            n_lineup_features=n_lineup_features,
            n_lineup_form_features=n_lineup_form_features,
            n_time_features=n_time_features,
            n_dynamic_hero_features=n_dynamic_hero_features,
            n_patches=n_patches,
            n_patch_desc_features=n_patch_desc_features,
            n_meta_features=n_meta_features,
            n_affinity_features=n_affinity_features,
            use_affinity_bias=use_affinity_bias,
            use_q_head=float(getattr(args, "q_coef", 0.0)) > 0,
        )
    )
    if init_path is not None and init_path.exists():
        payload = torch.load(init_path, map_location="cpu", weights_only=True)
        current = model.state_dict()
        compatible = {
            k: v
            for k, v in payload["state_dict"].items()
            if k in current and current[k].shape == v.shape
        }
        skipped = len(payload["state_dict"]) - len(compatible)
        model.load_state_dict(compatible, strict=False)
        print(f"[seq] initialized from {init_path} (compatible={len(compatible)} skipped={skipped})", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    n = len(train_data["actions"])
    sample_w = None
    if args.recency_half_life > 0:
        cutoff = np.datetime64(pd.Timestamp(args.test_start))
        ages = (cutoff - train_data["dates"]).astype("timedelta64[D]").astype(np.float64)
        w = 0.5 ** (np.maximum(ages, 0) / float(args.recency_half_life))
        sample_w = torch.as_tensor(w / w.mean(), dtype=torch.float32)
        print(f"[seq] recency weighting: half_life={args.recency_half_life}d min={w.min():.3f} max={w.max():.3f}", flush=True)
    if getattr(args, "group_balance", False):
        labels = np.asarray([str(g) for g in train_data["groups"]])
        uniq, inv = np.unique(labels, return_inverse=True)
        counts = np.bincount(inv)
        w = len(labels) / (len(uniq) * counts[inv])
        sample_w = torch.as_tensor(w / w.mean(), dtype=torch.float32)
        print(f"[seq] group balance: {len(uniq)} tournaments min={w.min():.3f} max={w.max():.3f}", flush=True)
    best = {"val_loss": float("inf"), "epoch": 0, "state": None}
    history = []
    bad = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for start in range(0, n, args.batch_size):
            idx = perm[start : start + args.batch_size]
            inputs = batch(train_data, idx)
            out = model(*inputs, return_q=model.q_head is not None)
            logits = out[0]
            q_logits = out[2] if len(out) > 2 else None
            ce = F.cross_entropy(logits, train_data["actions"][idx], reduction="none")
            rank_loss = torch.zeros_like(ce)
            if args.rank_coef > 0:
                with torch.no_grad():
                    if args.hard_neg_k > 0:
                        neg_logits = logits.detach().clone()
                        neg_logits.scatter_(1, train_data["actions"][idx].unsqueeze(1), -1e9)
                        k = min(int(args.hard_neg_k), neg_logits.shape[1] - 1)
                        _, hard = neg_logits.topk(k, dim=1)
                        pick = torch.randint(0, k, (len(idx),), device=hard.device)
                        neg = hard.gather(1, pick.unsqueeze(1)).squeeze(1)
                    else:
                        probs = F.softmax(logits.detach(), dim=-1)
                        neg = torch.multinomial(probs, 1).squeeze(1)
                pos_logit = logits.gather(1, train_data["actions"][idx].unsqueeze(1)).squeeze(1)
                neg_logit = logits.gather(1, neg.unsqueeze(1)).squeeze(1)
                rank_loss = -F.logsigmoid(pos_logit - neg_logit)
            loss_vec = ce + args.rank_coef * rank_loss
            if q_logits is not None and args.q_coef > 0:
                q_action = q_logits.gather(
                    1, train_data["actions"][idx].unsqueeze(1)
                ).squeeze(1)
                q_loss = F.binary_cross_entropy_with_logits(
                    q_action, train_data["outcome"][idx], reduction="none"
                )
                loss_vec = loss_vec + args.q_coef * q_loss
            if sample_w is not None:
                ww = sample_w[idx]
                loss = (loss_vec * ww).sum() / ww.sum()
            else:
                loss = loss_vec.mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss.detach()) * len(idx)
        model.eval()
        with torch.no_grad():
            vtotal = 0.0
            vcorrect = 0
            for start in range(0, len(val_data["actions"]), 128):
                idx = torch.arange(start, min(start + 128, len(val_data["actions"])))
                logits = model(*batch(val_data, idx))[0]
                vtotal += float(F.cross_entropy(logits, val_data["actions"][idx])) * len(idx)
                vcorrect += int((logits.argmax(-1) == val_data["actions"][idx]).sum())
            vloss = vtotal / len(val_data["actions"])
            vtop1 = vcorrect / len(val_data["actions"])
        if epoch % 5 == 0 or epoch == 1:
            print(f"[seq] epoch {epoch:3d} train={total/n:.4f} val={vloss:.4f} top1={vtop1:.3f}", flush=True)
        history.append({"epoch": epoch, "train_loss": total / n, "val_loss": vloss, "val_top1": vtop1})
        if vloss < best["val_loss"] - 1e-5:
            best = {"val_loss": vloss, "epoch": epoch, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    model.eval()
    return model, {"best_epoch": best["epoch"], "best_val_loss": best["val_loss"], "history": history}


def _rank_only(scores: torch.Tensor, actions: torch.Tensor) -> dict:
    order = scores.argsort(dim=-1, descending=True)
    rank = (order == actions.unsqueeze(1)).float().argmax(dim=1) + 1
    return {
        "n": int(len(actions)),
        "top1": float((rank <= 1).float().mean()),
        "top3": float((rank <= 3).float().mean()),
        "mrr": float((1.0 / rank.float()).mean()),
    }


def evaluate(model: SeqDraftPolicy, data: dict, train_games: pd.DataFrame, hero_ids: list[int]) -> dict:
    logps = []
    base_logits = []
    q_logits = []
    with torch.no_grad():
        for start in range(0, len(data["actions"]), 128):
            idx = torch.arange(start, min(start + 128, len(data["actions"])))
            out = model(*batch(data, idx), return_q=model.q_head is not None)
            logits = out[0]
            logps.append(F.log_softmax(logits, -1))
            base_logits.append(logits)
            if len(out) > 2:
                q_logits.append(out[2])
    logp = torch.cat(logps, 0)
    out = {
        "overall": bc.rank_metrics(logp, data["actions"]),
        "pick": bc.subset_metrics(logp, data, "kinds", "pick"),
        "ban": bc.subset_metrics(logp, data, "kinds", "ban"),
        "ban1": bc.subset_metrics(logp, data, "phases", 0),
        "pick1": bc.subset_metrics(logp, data, "phases", 1),
        "ban2": bc.subset_metrics(logp, data, "phases", 2),
        "pick2": bc.subset_metrics(logp, data, "phases", 3),
        "random": bc.random_metrics(data["mask"]),
        "frequency": bc.frequency_metrics(train_games, hero_ids, data),
        "meta": bc.meta_metrics(data),
    }
    if q_logits:
        q = torch.cat(q_logits, 0)
        mask = data["mask"]
        signed_q = q  # q_head predicts the acting side's win probability
        out["q"] = {**(_rank_only(q, data["actions"])), "log_loss": None}
        # blend policy logits and signed Q after per-row z-scoring over legal heroes
        base = torch.cat(base_logits, 0)
        def z(x):
            x = torch.where(mask, x, torch.zeros_like(x))
            m = x.mean(dim=1, keepdim=True)
            s = x.std(dim=1, keepdim=True).clamp_min(1e-6)
            return torch.where(mask, (x - m) / s, torch.full_like(x, -1e9))
        for beta in (0.25, 0.5, 1.0):
            blended = z(base) + beta * z(signed_q)
            out[f"q_blend_{beta}"] = _rank_only(blended, data["actions"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=Path, default=GAMES_PARQUET)
    parser.add_argument("--heroes", type=Path, default=HEROES_PARQUET)
    parser.add_argument("--leagues", type=Path, default=LEAGUES_PARQUET)
    parser.add_argument("--test-year", type=int, default=2026)
    parser.add_argument("--test-start", default="2026-01-01", help="rolling-origin cut-off date")
    parser.add_argument("--date-start", default="2024-10-01", help="earliest game date")
    parser.add_argument("--ban-count", type=int, choices=[4, 5], default=5)
    parser.add_argument("--block-augment", type=int, default=0, help="extra training copies with shuffled same-team pick blocks")
    parser.add_argument("--exclude-league-ids", default="", help="comma-separated league ids to drop")
    parser.add_argument("--extra-league-ids", default="", help="comma-separated league ids to repeat as extra training data")
    parser.add_argument("--extra-repeat", type=int, default=0, help="extra copies for --extra-league-ids")
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--series-context", action="store_true", help="include prior games of the series")
    parser.add_argument("--team-context", action="store_true", help="condition on own/opponent team id")
    parser.add_argument("--raw-games", type=Path, default=None, help="raw KPL JSONL for lineups/player pools")
    parser.add_argument("--player-pool-cutoff", default="2026-07-01", help="only use player-hero games before this date")
    parser.add_argument("--hero-versions", type=Path, default=None, help="hero_version_features.npz")
    parser.add_argument("--patch-calendar", type=Path, default=None, help="patch_calendar.npz")
    parser.add_argument("--patch-descriptors", type=Path, default=None, help="patch_descriptors.npz")
    parser.add_argument("--meta-prior", type=Path, default=None, help="91m meta_prior.npz (date x hero as-of prior)")
    parser.add_argument("--affinity-bias", action="store_true", help="add zero-init candidate affinity bias")
    parser.add_argument("--q-coef", type=float, default=0.0, help="weight for action-value Q(s,a) BCE loss")
    parser.add_argument("--no-player-form", action="store_true", help="disable recent-form features (v10.2 version-only ablation)")
    parser.add_argument("--time-context", action="store_true", help="add date/time features for version drift")
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--rank-coef", type=float, default=0.0, help="pairwise ranking loss weight")
    parser.add_argument("--hard-neg-k", type=int, default=0, help="sample ranking negatives from model top-k instead of the full distribution")
    parser.add_argument("--recency-half-life", type=float, default=0.0, help="exponential half-life in days for training sample weights (0=off)")
    parser.add_argument("--group-balance", action="store_true",
                        help="static inverse-frequency weights by tournament (gap-2 prereg 2026-11-20)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init", type=Path, default=None, help="init from an existing seq checkpoint")
    parser.add_argument("--no-test", action="store_true", help="train/save only; skip the test replay")
    parser.add_argument("--table-all", action="store_true", help="build hero meta from all pre-cutoff games (deployment)")
    parser.add_argument("--out", type=Path, default=RUNS_DIR / "bc_seq")
    parser.add_argument("--report", type=Path, default=REPORTS_DIR / "bc_seq_metrics.json")
    args = parser.parse_args()

    torch.set_num_threads(1)
    df = pd.read_parquet(args.games)
    df = df[(df["ban_count"] == args.ban_count) & (df["date"] >= args.date_start)].copy()
    drop_leagues = {x.strip() for x in args.exclude_league_ids.split(",") if x.strip()}
    if drop_leagues:
        df = df[~df["league_id"].astype(str).isin(drop_leagues)].copy()
    leagues = pd.read_parquet(args.leagues)
    if "league_name" in leagues.columns:
        df = df.merge(leagues[["league_id", "league_name"]], on="league_id", how="left")
    df = df.sort_values(["match_id", "game_no"])
    test_start = pd.Timestamp(args.test_start)
    train_all = df[df["date"] < test_start].copy()
    test = df[df["date"] >= test_start].copy()
    hero_ids = sorted(
        int(h) for h in json.loads(Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"]
    )
    heroes = pd.read_parquet(args.heroes)

    series_ids = np.array(sorted(train_all["match_id"].astype(str).unique()))
    rng = np.random.default_rng(args.seed)
    rng.shuffle(series_ids)
    n_val = max(1, int(round(len(series_ids) * args.val_frac)))
    val_ids = set(series_ids[:n_val].tolist())
    train = train_all[~train_all["match_id"].astype(str).isin(val_ids)].copy()
    val = train_all[train_all["match_id"].astype(str).isin(val_ids)].copy()
    table = bc.build_hero_table(hero_ids, train_all if args.table_all else train, heroes)

    lineups_map = None
    player_vocab: dict[str, int] = {}
    player_pool = None
    form_map = None
    if args.raw_games is not None:
        lineups_map, player_vocab, player_pool, form_map = build_player_context(
            args.raw_games, table, args.player_pool_cutoff
        )
        print(
            f"[seq] player context: players={len(player_vocab)} pool_cutoff={args.player_pool_cutoff}",
            flush=True,
        )
    hero_versions = load_hero_versions(args.hero_versions) if args.hero_versions else None
    patch_calendar = load_patch_calendar(args.patch_calendar) if args.patch_calendar else None
    patch_descriptors = load_patch_descriptors(args.patch_descriptors) if args.patch_descriptors else None
    meta_prior = load_meta_prior(args.meta_prior) if args.meta_prior else None
    max_patch = None
    if patch_calendar is not None:
        train_days = {str(d)[:10] for d in train["date"].astype(str)}
        max_patch = max(patch_calendar["date_to_patch"].get(d, 0) for d in train_days)
        print(f"[seq] patch calendar: max_train_patch={max_patch}", flush=True)
    if args.no_player_form:
        form_map = None

    train_samples, ti = extract(
        train, table, args.max_steps, args.series_context, lineups_map, player_vocab, form_map,
        ban_count=args.ban_count,
    )
    for k in range(args.block_augment):
        extra, _ = extract(
            train, table, args.max_steps, args.series_context, lineups_map, player_vocab, form_map,
            ban_count=args.ban_count, block_seed=args.seed + 10000 + k,
        )
        train_samples.extend(extra)
    extra_leagues = {x.strip() for x in args.extra_league_ids.split(",") if x.strip()}
    if extra_leagues and args.extra_repeat > 0:
        extra_games = train[train["league_id"].astype(str).isin(extra_leagues)].copy()
        for k in range(args.extra_repeat):
            extra, _ = extract(
                extra_games, table, args.max_steps, args.series_context, lineups_map, player_vocab, form_map,
                ban_count=args.ban_count,
            )
            train_samples.extend(extra)
        print(f"[seq] extra league samples: {len(extra_games)} games x{args.extra_repeat}", flush=True)
    val_samples, vi = extract(
        val, table, args.max_steps, args.series_context, lineups_map, player_vocab, form_map,
        ban_count=args.ban_count,
    )
    print(f"[seq] replay train={ti} val={vi}", flush=True)
    team_to_idx: dict[str, int] = {}
    if args.team_context:
        train_teams = sorted(
            set(train["blue_team_id"].astype(str)) | set(train["red_team_id"].astype(str))
        )
        team_to_idx = {t: i + 1 for i, t in enumerate(train_teams)}
    train_data = to_data(train_samples, table, team_to_idx, player_pool, hero_versions, patch_calendar, max_patch, patch_descriptors, meta_prior)
    val_data = to_data(val_samples, table, team_to_idx, player_pool, hero_versions, patch_calendar, max_patch, patch_descriptors, meta_prior)
    if getattr(args, "group_balance", False):
        lg = pd.read_parquet(args.games, columns=["match_id", "league_id"])
        lid_by_series = dict(zip(lg["match_id"].astype(str), lg["league_id"].astype(str)))
        train_data["groups"] = [lid_by_series.get(str(s.series_id), "unknown") for s in train_samples]
        print(f"[seq] group labels: {len(set(train_data['groups']))} tournaments", flush=True)
    del train_samples, val_samples
    print(f"[seq] tensors train={len(train_data['actions'])} val={len(val_data['actions'])}", flush=True)

    model, info = train_model(
        train_data, val_data, len(hero_ids), args, init_path=args.init,
        n_teams=(len(team_to_idx) + 1) if args.team_context else 0,
        n_players=(len(player_vocab) + 1) if player_vocab else 0,
        n_lineup_features=len(hero_ids) if player_vocab else 0,
        n_lineup_form_features=7 if form_map is not None else 0,
        n_time_features=3 if args.time_context else 0,
        n_dynamic_hero_features=4 if hero_versions is not None else 0,
        n_patches=(max_patch + 1) if max_patch is not None else 0,
        n_patch_desc_features=patch_descriptors["features"].shape[1] if patch_descriptors is not None else 0,
        n_meta_features=meta_prior["prior"].shape[1] if meta_prior is not None else 0,
        n_affinity_features=2 if player_vocab and not args.affinity_bias else 0,
        use_affinity_bias=args.affinity_bias,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    model.save(args.out / "policy_seq.pt")
    if args.team_context:
        (args.out / "team_vocab.json").write_text(
            json.dumps(team_to_idx, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    np.savez(
        args.out / "hero_meta.npz",
        hero_ids=np.asarray(hero_ids, dtype=np.int64),
        meta_pick=table.meta_pick_rate,
        meta_ban=table.meta_ban_rate,
    )
    del train_data, val_data

    if args.no_test:
        print(f"[seq] saved {args.out} (no-test)", flush=True)
        return

    test_samples, te = extract(
        test, table, args.max_steps, args.series_context, lineups_map, player_vocab, form_map,
        ban_count=args.ban_count,
    )
    test_data = to_data(test_samples, table, team_to_idx, player_pool, hero_versions, patch_calendar, max_patch, patch_descriptors, meta_prior)
    del test_samples
    print(f"[seq] replay test={te} tensors={len(test_data['actions'])}", flush=True)
    metrics = evaluate(model, test_data, train_all, hero_ids)
    metrics["best_epoch"] = info["best_epoch"]
    metrics["best_val_loss"] = info["best_val_loss"]
    metrics["history"] = info["history"]
    metrics["replay"] = {"train": ti, "val": vi, "test": te}
    metrics["verdict"] = "weak"
    best_baseline = max(metrics["frequency"]["top1"], metrics["meta"]["top1"])
    if metrics["overall"]["top1"] > best_baseline + 0.01 and metrics["overall"]["top3"] > 0.45:
        metrics["verdict"] = "strong_prior"
    elif metrics["overall"]["top1"] > best_baseline + 0.01:
        metrics["verdict"] = "usable_prior"
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: metrics[k] for k in ("overall", "pick", "ban", "ban1", "pick1", "ban2", "pick2", "frequency", "meta", "verdict")}, ensure_ascii=False, indent=2))
    print(f"[seq] wrote {args.out / 'policy_seq.pt'} and {args.report}")


if __name__ == "__main__":
    main()
