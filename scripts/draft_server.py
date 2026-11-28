"""Local interactive draft playground for the KPL BP agent.

Serves a single-page UI plus a tiny JSON API.  The agent is the PPO policy
blended with the KPL behavior-cloning prior:

    logits = (1 - w) * ppo + w * bc

Run:
    python scripts/draft_server.py --port 8787
    # open http://127.0.0.1:8787
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import webbrowser
from datetime import datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kplbp.env.draft import (  # noqa: E402
    ROLE_INDEX,
    DraftState,
    HeroTable,
    apply_meta_override,
)
from kplbp.data.dapan import load_dapan_prior  # noqa: E402
from kplbp.explain import ExplanationRouter  # noqa: E402
from kplbp.env.blind import BlindPickState  # noqa: E402
from kplbp.env.series import SeriesState, make_series  # noqa: E402
from kplbp.env.simulator import ConstantSimulator  # noqa: E402
from kplbp.env.value import HeroValueModel  # noqa: E402
from kplbp.paths import HEROES_PARQUET, MODELS_DIR, RUNS_DIR  # noqa: E402
from kplbp.rl.policy import DraftPolicy, PhaseBlendedPolicy  # noqa: E402
from kplbp.rl.seq_policy import SeqDraftPolicy  # noqa: E402
from kplbp.rl.seq_runtime import SeqBlendRuntime  # noqa: E402
from kplbp.rl.selector_runtime import BLEND_W, load_selector_assist  # noqa: E402
from train_bc_seq import build_player_context, load_patch_descriptors  # noqa: E402


def load_selector_assists_for_server(args, ppo, table: HeroTable, runtime) -> dict:
    """Build eval-configured phase selectors sharing the server's components.

    The selector runtime always uses the October-holdout alphas (rel 0.16 /
    ban2 0.08 / meta 0.40) regardless of the server's own prior weights.
    """
    if runtime is None or not (args.selector_ban or args.selector_pick):
        return {}
    eval_rt = SeqBlendRuntime(
        ppo=ppo, seq=runtime.seq, seq2=runtime.seq2, table=table,
        seq_weights=BLEND_W, temperature=1.0,
    )
    eval_rt.player_pool = runtime.player_pool
    eval_rt.patch_descriptor = runtime.patch_descriptor
    counter = runtime.relation_counter
    duo = runtime.relation_duo
    trio = runtime.relation_trio
    rel_ids = runtime.relation_hero_ids
    if counter is None and args.relations is not None and Path(args.relations).exists():
        rel = np.load(args.relations)
        counter, duo, trio = rel["counter"], rel["duo"], rel["trio"]
        rel_ids = tuple(int(x) for x in rel["hero_ids"].tolist())
    if counter is not None:
        # alphas 0: SelectorAssist applies the z-scored boost itself
        eval_rt.set_relation_prior(
            counter=counter, duo=duo, trio=trio, hero_ids=rel_ids,
            alpha_pick=0.0, alpha_ban=0.0, w_duo_pick=0.5, w_duo_ban=1.0,
        )
    if runtime.meta_prior_matrix is not None:
        eval_rt.set_meta_prior(
            dates=runtime.meta_prior_dates, matrix=runtime.meta_prior_matrix,
            hero_ids=runtime.meta_prior_hero_ids, alpha=0.40,
        )
    eval_rt.current_date = runtime.current_date
    assists = {}
    for phase, path in (("ban", args.selector_ban), ("pick", args.selector_pick)):
        if path and Path(path).exists():
            assists[phase] = load_selector_assist(
                base=eval_rt,
                v9_paths=[Path("runs/bc_seq_v9a42") / "policy_seq.pt", Path("runs/bc_seq_v9a43") / "policy_seq.pt"],
                selector_path=Path(path), counter=counter, duo=duo,
                rel_hero_ids=rel_ids, ranked_meta_path=args.ranked_meta,
            )
    return assists

ROLE_NAMES = {v: k for k, v in ROLE_INDEX.items()}
WEB_DIR = Path(__file__).resolve().parents[1] / "web"


def _hero_name(table: HeroTable, hero_id: int) -> str:
    try:
        return table.names[table.hero_ids.index(int(hero_id))]
    except ValueError:
        return str(hero_id)


def _hero_role(table: HeroTable, hero_id: int) -> str:
    i = table.hero_ids.index(int(hero_id))
    roles = table.role_onehot[i]
    return ROLE_NAMES.get(int(np.argmax(roles)), "unknown")


def attach_reasons(suggestions: list[dict], state, explainer) -> list[dict]:
    """Add a per-hand channel reason to each recommendation for the UI."""
    if not explainer or not suggestions or state is None or state.done:
        return suggestions
    for s in suggestions:
        try:
            s["reason"] = explainer.explain(state, int(s["hero_id"]))
        except Exception as exc:  # keep the draft usable if a reason cannot be built
            print(f"[explain] skipped reason: {exc}")
            s["reason"] = None
    return suggestions


def suggestions_for(policy, obs, table: HeroTable, k: int = 3) -> list[dict]:
    hf, gf, mask = DraftPolicy._to_tensors([obs])
    with torch.no_grad():
        logits, _ = policy.forward(hf, gf, mask)
    probs = F.softmax(logits, dim=-1)[0].numpy()
    order = np.argsort(-probs)
    out = []
    for pos in order:
        if not mask[0, pos]:
            continue
        hid = int(table.hero_ids[int(pos)])
        out.append(
            {
                "hero_id": hid,
                "hero": _hero_name(table, hid),
                "role": _hero_role(table, hid),
                "prob": float(probs[int(pos)]),
            }
        )
        if len(out) >= k:
            break
    return out


class DraftSession:
    def __init__(self, table: HeroTable, value_model: HeroValueModel, policy: DraftPolicy,
                 runtime=None, explainer: ExplanationRouter | None = None):
        self.table = table
        self.value_model = value_model
        self.policy = policy
        self.runtime = runtime
        self.explainer = explainer
        self.lock = threading.Lock()
        self.state: DraftState | None = None
        self.user_side = "blue"
        self.agent_side = "red"
        self.agent_actions: list[dict] = []

    # -- lifecycle --------------------------------------------------------
    def new_game(self, user_side: str) -> dict:
        with self.lock:
            self.user_side = "red" if user_side == "red" else "blue"
            self.agent_side = "red" if self.user_side == "blue" else "blue"
            self.state = DraftState(
                hero_table=self.table,
                rules_ban_count=5,
                fearless=False,
                sequence_template="kpl",
                bo=1,
            )
            self.agent_actions = []
            self._run_agent()
            return self.payload()

    def user_action(self, hero_id: int) -> dict:
        with self.lock:
            if self.state is None or self.state.done:
                raise ValueError("game is not running")
            if self.state.current_side != self.user_side:
                raise ValueError("not your turn")
            if not self.state.is_legal_hero_id(int(hero_id)):
                raise ValueError("illegal hero")
            self.state.apply_hero_id(int(hero_id))
            self._run_agent()
            return self.payload()

    def _run_agent(self) -> None:
        assert self.state is not None
        while not self.state.done and self.state.current_side == self.agent_side:
            obs = self.state.observe()
            if self.runtime is not None:
                pos = self.runtime.act(self.state)
            else:
                action, _, _, _ = self.policy.act(obs, deterministic=True)
                pos = int(action[0])
            hid = int(self.table.hero_ids[pos])
            action_type = self.state.current_action
            self.state.apply(int(pos))
            self.agent_actions.append(
                {
                    "hero_id": hid,
                    "hero": _hero_name(self.table, hid),
                    "role": _hero_role(self.table, hid),
                    "kind": action_type,
                    "side": self.agent_side,
                }
            )

    # -- payload ----------------------------------------------------------
    def _selector_suggestions(self, state) -> list[dict] | None:
        rt = self.runtime
        assists = getattr(rt, "selector_assists", None) if rt is not None else None
        if not assists or state is None or state.done:
            return None
        phase = "ban" if state.current_action == "ban" else "pick"
        a = assists.get(phase)
        if a is None:
            return None
        a.base.blue_ids, a.base.blue_roles = rt.blue_ids, rt.blue_roles
        a.base.red_ids, a.base.red_roles = rt.red_ids, rt.red_roles
        a.base.current_date = rt.current_date
        return a.topk(state, k=3)["selector"]

    def _suggestions(self) -> list[dict]:
        if self.state is None or self.state.done:
            return []
        if self.runtime is not None:
            return self.runtime.topk(self.state)
        return suggestions_for(self.policy, self.state.observe(), self.table)

    def _side_payload(self, side: str) -> dict:
        assert self.state is not None
        picks = [
            {"hero_id": int(h), "hero": _hero_name(self.table, h), "role": _hero_role(self.table, h)}
            for h in self.state.picks(side)
        ]
        bans = [
            {"hero_id": int(h), "hero": _hero_name(self.table, h), "role": _hero_role(self.table, h)}
            for h in self.state.bans(side)
        ]
        return {"picks": picks, "bans": bans}

    def _evaluation(self) -> dict | None:
        if self.state is None or not self.state.done:
            return None
        blue = self.state.blue_picks
        red = self.state.red_picks
        return {
            "value_margin_blue": float(self.value_model.value_margin(blue, red)),
            "coverage_blue": float(self.value_model.role_coverage(blue)),
            "coverage_red": float(self.value_model.role_coverage(red)),
        }

    def payload(self) -> dict:
        assert self.state is not None
        done = self.state.done
        legal = [] if done else self.state.legal_hero_ids()
        return {
            "done": done,
            "step": int(self.state.step),
            "n_steps": int(self.state.n_steps),
            "turn": None if done else self.state.current_side,
            "action": None if done else self.state.current_action,
            "user_side": self.user_side,
            "agent_side": self.agent_side,
            "blue": self._side_payload("blue"),
            "red": self._side_payload("red"),
            "legal": [int(h) for h in legal],
            "suggestions": attach_reasons(self._suggestions(), self.state, self.explainer),
            "selector_suggestions": self._selector_suggestions(self.state),
            "agent_actions": self.agent_actions[-4:],
            "evaluation": self._evaluation(),
            "mode": "single",
        }


def recent_side_default(raw_path: Path | None, window: int = 100) -> str:
    """Recent loser side choice: blue if the last window chose blue >=50%."""
    if raw_path is None or not raw_path.exists():
        return "red"
    series = {}
    with raw_path.open(encoding="utf-8") as fh:
        for line in fh:
            g = json.loads(line)
            if str(g.get("date", "")) < "2024-10-01":
                continue
            series.setdefault(str(g.get("match_id")), []).append(g)
    vals = []
    for gs in series.values():
        gs = sorted(gs, key=lambda x: int(x.get("game_no", 0)))
        for prev, cur in zip(gs, gs[1:]):
            y = prev.get("y")
            fp = cur.get("first_pick_team1")
            if y is None or fp is None:
                continue
            t1, t2 = str(prev.get("team1_id")), str(prev.get("team2_id"))
            loser = t2 if int(y) == 1 else t1
            blue = t1 if fp else t2
            vals.append(int(blue == loser))
    if not vals:
        return "red"
    return "blue" if float(np.mean(vals[-window:])) >= 0.5 else "red"


class Bo7Session:
    """BO7 series: real global-BP pools, alternating sides, blind game 7.

    Game winners are simulated by a coin-flip simulator with a small blue
    edge; the draft is the interactive part.  The session reuses the tested
    ``SeriesState``/``BlindPickState`` environment instead of duplicating its
    rules.
    """

    def __init__(
        self,
        table: HeroTable,
        value_model: HeroValueModel,
        policy: DraftPolicy,
        runtime=None,
        loser_default_side: str = "red",
        game7_default_side: str = "blue",
        explainer: ExplanationRouter | None = None,
    ):
        self.table = table
        self.value_model = value_model
        self.policy = policy
        self.runtime = runtime
        self.explainer = explainer
        self.lock = threading.Lock()
        self.series: SeriesState | None = None
        self.user_team = "A"
        self.agent_team = "B"
        self.agent_actions: list[dict] = []
        self.loser_default_side = "blue" if loser_default_side == "blue" else "red"
        self.game7_default_side = "red" if game7_default_side == "red" else "blue"

    def new_series(self, user_side: str) -> dict:
        with self.lock:
            self.user_team = "A" if user_side != "red" else "B"
            self.agent_team = "B" if self.user_team == "A" else "A"
            self.series = make_series(
                self.table,
                ConstantSimulator(blue_edge=0.05),
                bo=7,
                ban_count=5,
                first_blue=self.user_team,
                year=2026,
                value_model=self.value_model,
                auto_side_choice=False,
            )
            self.agent_actions = []
            self._run_agent()
            return self.payload()

    def choose_side(self, side: str) -> dict:
        with self.lock:
            if self.series is None or self.series.done:
                raise ValueError("series is not running")
            if self.series.pending_side_team != self.user_team:
                raise ValueError("side choice is not yours")
            self.series.choose_side(self.user_team, "red" if side == "red" else "blue")
            self._run_agent()
            return self.payload()

    def user_action(self, hero_id: int) -> dict:
        with self.lock:
            if self.series is None or self.series.done:
                raise ValueError("series is not running")
            if self.series.pending_side_team is not None:
                raise ValueError("choose a side first")
            if self.series.current_team != self.user_team:
                raise ValueError("not your turn")
            if not self.series.legal_mask()[self.table.hero_ids.index(int(hero_id))]:
                raise ValueError("illegal hero")
            self.series.step(self.table.hero_ids.index(int(hero_id)))
            self._run_agent()
            return self.payload()

    def _run_agent(self) -> None:
        assert self.series is not None
        while not self.series.done:
            if self.series.pending_side_team is not None:
                if self.series.pending_side_team != self.agent_team:
                    return
                side = (
                    self.game7_default_side
                    if self.series.pending_side_kind == "game7"
                    else self.loser_default_side
                )
                self.series.choose_side(self.agent_team, side)
                continue
            if self.series.draft is None or self.series.current_team != self.agent_team:
                return
            obs = self.series.observe()
            if self.runtime is not None:
                pos = self.runtime.act(self.series.draft)
            else:
                action, _, _, _ = self.policy.act(obs, deterministic=True)
                pos = int(action[0])
            hid = int(self.table.hero_ids[pos])
            kind = self.series.current_action
            side = self.series.current_side
            blind = isinstance(self.series.draft, BlindPickState)
            self.series.step(pos)
            self.agent_actions.append(
                {
                    "hero_id": hid,
                    "hero": _hero_name(self.table, hid),
                    "role": _hero_role(self.table, hid),
                    "kind": kind,
                    "side": side,
                    "team": "agent",
                    "blind": blind,
                }
            )

    def _blind(self) -> bool:
        return self.series is not None and isinstance(self.series.draft, BlindPickState)

    def _side_payload(self, side: str, hide_opponent: bool) -> dict:
        assert self.series is not None
        draft = self.series.draft
        if draft is None:
            return {"picks": [], "bans": []}
        if hide_opponent:
            return {"picks": [], "bans": []}
        picks = [
            {"hero_id": int(h), "hero": _hero_name(self.table, h), "role": _hero_role(self.table, h)}
            for h in draft.picks(side)
        ]
        bans = []
        if not isinstance(draft, BlindPickState):
            bans = [
                {"hero_id": int(h), "hero": _hero_name(self.table, h), "role": _hero_role(self.table, h)}
                for h in draft.bans(side)
            ]
        return {"picks": picks, "bans": bans}

    def _last_result(self) -> dict | None:
        if self.series is None or not self.series.history:
            return None
        h = self.series.history[-1]
        winner = "user" if h["winner"] == self.user_team else "agent"
        return {
            "game_index": int(h["game_index"]),
            "winner": winner,
            "blue_won": bool(h["blue_won"]),
            "p_blue": float(h["p_blue"]),
            "blind": bool(h["blind"]),
        }

    def payload(self) -> dict:
        assert self.series is not None
        s = self.series
        done = s.done
        draft = s.draft
        pending = s.pending_side_team
        side_choice = None
        if pending is not None:
            side_choice = {
                "team": "user" if pending == self.user_team else "agent",
                "kind": s.pending_side_kind,
                "options": ["blue", "red"],
            }
        blind = self._blind()
        reveal = done or not blind or (draft is not None and draft.done)
        user_side = None if done or pending is not None else s.team_side(self.user_team)
        agent_side = None if done or pending is not None else s.team_side(self.agent_team)
        hide_blue = blind and not reveal and user_side != "blue"
        hide_red = blind and not reveal and user_side != "red"
        hidden_sides = [side for side, flag in (("blue", hide_blue), ("red", hide_red)) if flag]
        if done or draft is None:
            legal = []
        else:
            mask = draft.legal_mask()
            legal = [int(self.table.hero_ids[int(i)]) for i in np.flatnonzero(mask)]
        suggestions = []
        if not done and draft is not None:
            suggestions = (
                self.runtime.topk(draft)
                if self.runtime is not None
                else suggestions_for(self.policy, s.observe(), self.table)
            )
        actions = [
            a for a in self.agent_actions
            if reveal or not a.get("blind")
        ]
        return {
            "mode": "bo7",
            "series_over": done,
            "series_winner": None if not done else ("user" if s.series_winner == self.user_team else "agent"),
            "max_wins": 4,
            "game_index": int(s.game_index),
            "score": {"user": int(s.score[self.user_team]), "agent": int(s.score[self.agent_team])},
            "user_team": self.user_team,
            "agent_team": self.agent_team,
            "done": done,
            "step": 0 if draft is None else int(draft.step),
            "n_steps": 0 if draft is None else int(draft.n_steps),
            "turn": None if done or draft is None else draft.current_side,
            "action": None if done or draft is None else draft.current_action,
            "user_side": user_side,
            "agent_side": agent_side,
            "current_team": None if done or draft is None else ("user" if s.current_team == self.user_team else "agent"),
            "blind": blind,
            "blind_reveal": reveal,
            "hidden_sides": hidden_sides,
            "side_choice": side_choice,
            "blue": self._side_payload("blue", hide_blue),
            "red": self._side_payload("red", hide_red),
            "legal": legal,
            "suggestions": attach_reasons(suggestions, draft, self.explainer),
            "selector_suggestions": self._selector_suggestions(draft),
            "agent_actions": actions[-4:],
            "last_result": self._last_result(),
            "evaluation": None,
        }


class SessionRouter:
    def __init__(self, single: DraftSession, bo7: Bo7Session):
        self.single = single
        self.bo7 = bo7
        self.mode = "single"

    def new_game(self, side: str, mode: str = "single") -> dict:
        self.mode = "bo7" if mode == "bo7" else "single"
        return self.bo7.new_series(side) if self.mode == "bo7" else self.single.new_game(side)

    def user_action(self, hero_id: int) -> dict:
        return self.bo7.user_action(hero_id) if self.mode == "bo7" else self.single.user_action(hero_id)

    def choose_side(self, side: str) -> dict:
        if self.mode != "bo7":
            raise ValueError("side choice is only for BO7")
        return self.bo7.choose_side(side)

    def payload(self) -> dict:
        return self.bo7.payload() if self.mode == "bo7" else self.single.payload()

    def ensure(self) -> None:
        if self.mode == "bo7":
            if self.bo7.series is None:
                self.bo7.new_series("blue")
        elif self.single.state is None:
            self.single.new_game("blue")


def load_lineup_runtime(args, heroes, hero_ids, ppo):
    """Build the v12 lineup/patch runtime and default lineups."""
    if args.raw_games is None or not args.lineup_seq.exists():
        return None, None
    table = HeroTable.from_frame(heroes, hero_ids)
    if args.lineup_meta is not None and args.lineup_meta.exists():
        apply_meta_override(table, args.lineup_meta)
    lineups, vocab, pool, _ = build_player_context(args.raw_games, table, args.player_pool_cutoff)
    if not vocab:
        return None, None
    seq = SeqDraftPolicy.load(args.lineup_seq)
    seq2 = SeqDraftPolicy.load(args.lineup_seq2) if args.lineup_seq2 and args.lineup_seq2.exists() else None
    if seq.config.n_heroes != table.n_heroes:
        raise SystemExit("lineup seq / table hero mismatch")
    runtime = SeqBlendRuntime(
        ppo=ppo,
        seq=seq,
        seq2=seq2,
        table=table,
        seq_weights=tuple(float(x) for x in args.seq_weights.split(",")),
        temperature=args.seq_temperature,
    )
    runtime.player_pool = torch.as_tensor(pool, dtype=torch.float32)

    # latest as-of-date form per (team, player) for the live form projection
    latest_form: dict[tuple[str, str], np.ndarray] = {}
    for _key, teams in form_map.items():
        for team_id, players in teams.items():
            for name, vec in players.items():
                latest_form[(team_id, name)] = vec

    def pack_with_form(team_id: str, names: list[str]):
        ids = [vocab.get(name, 0) for name in names[:5]]
        roles = [role_map.get(name, i) for i, name in enumerate(names[:5])]
        ids += [0] * (5 - len(ids))
        roles += [0] * (5 - len(roles))
        form = np.zeros((5, 7), dtype=np.float32)
        for j, name in enumerate(names[:5]):
            vec = latest_form.get((str(team_id), name))
            if vec is not None:
                form[j] = vec
        return torch.tensor(ids, dtype=torch.long), torch.tensor(roles, dtype=torch.long), form
    if args.relations is not None and args.relations.exists():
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
    if args.meta_daily is not None and args.meta_daily.exists():
        meta = np.load(args.meta_daily)
        runtime.set_meta_prior(
            dates=tuple(str(x) for x in meta["dates"].tolist()),
            matrix=meta["prior"],
            hero_ids=tuple(int(x) for x in meta["hero_ids"].tolist()),
            alpha=args.meta_alpha,
        )
        runtime.current_date = args.meta_date or datetime.now().strftime("%Y-%m-%d")

    role_map = {}
    for teams in lineups.values():
        for lineup in teams.values():
            for name, role in lineup:
                role_map.setdefault(name, int(role))

    default_blue = default_red = []
    default_blue_team = default_red_team = None
    if lineups:
        latest_teams = list(next(reversed(lineups.values())).items())
        if len(latest_teams) >= 2:
            default_blue_team, lineup_blue = latest_teams[0]
            default_red_team, lineup_red = latest_teams[1]
            default_blue = [name for name, _ in lineup_blue]
            default_red = [name for name, _ in lineup_red]
    name_form_key = {name: (team, name) for (team, name) in latest_form}

    def forms_for(names: list[str]) -> np.ndarray:
        form = np.zeros((5, 7), dtype=np.float32)
        for j, name in enumerate(names[:5]):
            key = name_form_key.get(name)
            if key is not None:
                form[j] = latest_form[key]
        return form

    def pack(names):
        ids = [vocab.get(name, 0) for name in names[:5]]
        roles = [role_map.get(name, i) for i, name in enumerate(names[:5])]
        ids += [0] * (5 - len(ids))
        roles += [0] * (5 - len(roles))
        return torch.tensor(ids, dtype=torch.long), torch.tensor(roles, dtype=torch.long)

    if default_blue and default_red:
        runtime.blue_ids, runtime.blue_roles = pack(default_blue)
        runtime.red_ids, runtime.red_roles = pack(default_red)
        runtime.lineup_form = torch.as_tensor(
            np.concatenate([forms_for(default_blue), forms_for(default_red)]), dtype=torch.float32
        )
    if args.patch_descriptors is not None and args.patch_descriptors.exists():
        desc = load_patch_descriptors(args.patch_descriptors)
        runtime.patch_descriptor = torch.as_tensor(desc["features"][-1], dtype=torch.float32)

    info = {
        "players": sorted(vocab),
        "roles": role_map,
        "blue": default_blue,
        "red": default_red,
        "vocab": vocab,
        "role_map": role_map,
    }
    return runtime, info


def load_agent(args):
    heroes = pd.read_parquet(args.heroes)
    spec = json.loads(Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))
    hero_ids = [int(h) for h in spec["hero_ids"]]
    if args.dapan is not None:
        dapan = load_dapan_prior(args.dapan)
        table = HeroTable.from_records(
            heroes.to_dict("records"),
            hero_ids,
            dapan=dapan,
            dapan_segment=args.dapan_segment,
            dapan_weight=args.dapan_weight,
        )
        value_model = HeroValueModel.from_records(
            heroes.to_dict("records"),
            hero_ids,
            dapan=dapan,
            dapan_segment=args.dapan_segment,
            dapan_weight=args.dapan_weight,
        )
    else:
        table = HeroTable.from_frame(heroes, hero_ids)
        value_model = HeroValueModel.from_frame(heroes, hero_ids)
    if args.hero_meta is not None and args.hero_meta.exists():
        apply_meta_override(table, args.hero_meta)
        print(f"[draft] hero meta override: {args.hero_meta}")
    ppo = DraftPolicy.load(args.ppo)
    bc = DraftPolicy.load(args.bc)
    if ppo.config.n_heroes != table.n_heroes or bc.config.n_heroes != table.n_heroes:
        raise SystemExit(
            f"hero mismatch: ppo={ppo.config.n_heroes} bc={bc.config.n_heroes} table={table.n_heroes}"
        )
    weights = [float(x) for x in args.phase_weights.split(",")]
    policy = PhaseBlendedPolicy(ppo, bc, weights, args.temperature)
    runtime = None
    if args.seq is not None and args.seq.exists():
        seq_policy = SeqDraftPolicy.load(args.seq)
        if seq_policy.config.n_heroes != table.n_heroes:
            raise SystemExit(f"seq heroes={seq_policy.config.n_heroes} table={table.n_heroes}")
        seq2_policy = SeqDraftPolicy.load(args.seq2) if args.seq2 and args.seq2.exists() else None
        runtime = SeqBlendRuntime(
            ppo=ppo,
            seq=seq_policy,
            table=table,
            seq_weights=tuple(float(x) for x in args.seq_weights.split(",")),
            temperature=args.seq_temperature,
            seq2=seq2_policy,
        )
    lineup_runtime, lineup_info = (None, None)
    if not args.no_lineup_runtime:
        lineup_runtime, lineup_info = load_lineup_runtime(args, heroes, hero_ids, ppo)
    if lineup_runtime is not None:
        runtime = lineup_runtime
    if (
        runtime is not None
        and args.meta_daily is not None
        and args.meta_daily.exists()
        and runtime.meta_prior_matrix is None
    ):
        meta = np.load(args.meta_daily)
        runtime.set_meta_prior(
            dates=tuple(str(x) for x in meta["dates"].tolist()),
            matrix=meta["prior"],
            hero_ids=tuple(int(x) for x in meta["hero_ids"].tolist()),
            alpha=args.meta_alpha,
        )
        runtime.current_date = args.meta_date or datetime.now().strftime("%Y-%m-%d")
    runtime.selector_assists = load_selector_assists_for_server(args, ppo, table, runtime)
    explainer = ExplanationRouter(table)
    explainer.date = str(getattr(runtime, "current_date", None)
                         or datetime.now().strftime("%Y-%m-%d"))[:10]
    side_default = recent_side_default(args.raw_games)
    session = SessionRouter(
        DraftSession(table, value_model, policy, runtime=runtime, explainer=explainer),
        Bo7Session(
            table,
            value_model,
            policy,
            runtime=runtime,
            loser_default_side=side_default,
            game7_default_side="blue",
            explainer=explainer,
        ),
    )
    catalog = [
        {
            "hero_id": int(h),
            "hero": table.names[i],
            "role": _hero_role(table, h),
            "pick": float(table.meta_pick_rate[i]),
            "ban": float(table.meta_ban_rate[i]),
        }
        for i, h in enumerate(table.hero_ids)
    ]
    catalog.sort(key=lambda x: x["hero"])
    return session, catalog, lineup_info


class Handler(SimpleHTTPRequestHandler):
    session: SessionRouter
    catalog: list[dict]
    lineup_info: dict | None = None

    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(WEB_DIR), **kw)

    def log_message(self, fmt, *args):  # quieter console
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store, max-age=0")
        super().end_headers()

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/api/state":
            self.session.ensure()
            self._json(200, self.session.payload())
            return
        if self.path == "/api/catalog":
            self._json(200, {"heroes": self.catalog})
            return
        if self.path == "/api/lineup":
            info = self.lineup_info or {}
            self._json(200, {
                "available": bool(info),
                "players": info.get("players", []),
                "blue": info.get("blue", []),
                "red": info.get("red", []),
            })
            return
        super().do_GET()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._json(400, {"error": "invalid json"})
            return
        try:
            if self.path == "/api/new":
                self._json(200, self.session.new_game(
                    str(body.get("side", "blue")), str(body.get("mode", "single"))
                ))
            elif self.path == "/api/action":
                self._json(200, self.session.user_action(int(body["hero_id"])))
            elif self.path == "/api/side":
                self._json(200, self.session.choose_side(str(body.get("side", "red"))))
            elif self.path == "/api/lineup":
                info = self.lineup_info
                runtime = self.session.single.runtime
                if not info or runtime is None:
                    raise ValueError("lineup runtime not available")
                vocab = info["vocab"]
                roles = info["role_map"]
                def pack(names):
                    vals = [str(x) for x in names][:5]
                    ids = [vocab.get(x, 0) for x in vals]
                    rr = [roles.get(x, i) for i, x in enumerate(vals)]
                    ids += [0] * (5 - len(ids))
                    rr += [0] * (5 - len(rr))
                    return torch.tensor(ids, dtype=torch.long), torch.tensor(rr, dtype=torch.long)
                runtime.blue_ids, runtime.blue_roles = pack(body.get("blue", []))
                runtime.red_ids, runtime.red_roles = pack(body.get("red", []))
                blue_names = [str(x) for x in body.get("blue", [])][:5]
                red_names = [str(x) for x in body.get("red", [])][:5]
                runtime.lineup_form = torch.as_tensor(
                    np.concatenate([forms_for(blue_names), forms_for(red_names)]), dtype=torch.float32
                )
                self._json(200, self.session.payload())
            else:
                self._json(404, {"error": "not found"})
        except (ValueError, KeyError) as exc:
            self._json(400, {"error": str(exc)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppo", type=Path, default=RUNS_DIR / "agent_kpl_v9_final" / "policy_ppo.pt")
    parser.add_argument("--bc", type=Path, default=RUNS_DIR / "bc_kpl_v3" / "policy_bc.pt")
    parser.add_argument("--weight", type=float, default=0.5, help="ignored when phase weights are used")
    parser.add_argument("--phase-weights", type=str, default="1.0,0.7,1.0,0.5")
    parser.add_argument("--temperature", type=float, default=1.2)
    parser.add_argument("--seq", type=Path, default=RUNS_DIR / "agent_kpl_v9_final" / "policy_seq.pt")
    parser.add_argument("--seq-weights", type=str, default="0.9,0.9,1.0,0.6")
    parser.add_argument("--seq-temperature", type=float, default=0.85)
    parser.add_argument("--hero-meta", type=Path, default=RUNS_DIR / "agent_kpl_v9_final" / "hero_meta.npz")
    parser.add_argument("--seq2", type=Path, default=RUNS_DIR / "agent_kpl_v9_final" / "policy_seq_s43.pt")
    parser.add_argument("--raw-games", type=Path, default=None, help="raw KPL JSONL for lineup context")
    parser.add_argument("--player-pool-cutoff", default="2026-07-01")
    parser.add_argument("--lineup-seq", type=Path, default=RUNS_DIR / "agent_kpl_v12_full" / "policy_seq.pt")
    parser.add_argument("--lineup-seq2", type=Path, default=RUNS_DIR / "agent_kpl_v12_full" / "policy_seq_s43.pt")
    parser.add_argument("--lineup-meta", type=Path, default=RUNS_DIR / "agent_kpl_v12_full" / "hero_meta.npz")
    parser.add_argument("--patch-descriptors", type=Path, default=Path("data/processed/patch_descriptors.npz"))
    parser.add_argument("--relations", type=Path, default=None, help="optional Camp relation prior .npz")
    parser.add_argument("--meta-daily", type=Path, default=None, help="optional 91m daily meta prior .npz")
    parser.add_argument("--meta-alpha", type=float, default=0.4)
    parser.add_argument("--meta-date", default=None, help="as-of date for daily meta; default today")
    parser.add_argument("--selector-ban", type=Path, default=None, help="frozen phase selector (runs/selector_v25_ens_ban.pt)")
    parser.add_argument("--selector-pick", type=Path, default=None, help="frozen phase selector (runs/selector_v25_ens_pick.pt)")
    parser.add_argument("--ranked-meta", type=Path, default=Path("data/processed/camp_ranked_meta.npz"))
    parser.add_argument("--no-lineup-runtime", action="store_true", help="keep v9 runtime even when raw lineups are loaded")
    parser.add_argument("--relation-alpha-pick", type=float, default=0.24)
    parser.add_argument("--relation-alpha-ban", type=float, default=0.08)
    parser.add_argument("--relation-w-duo-pick", type=float, default=0.5)
    parser.add_argument("--relation-w-duo-ban", type=float, default=1.0)
    parser.add_argument("--dapan", type=Path, default=None, help="optional dapan prior")
    parser.add_argument("--dapan-segment", choices=["all", "peak", "top", "match"], default="match")
    parser.add_argument("--dapan-weight", type=float, default=0.4)
    parser.add_argument("--heroes", type=Path, default=HEROES_PARQUET)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(1)
    session, catalog, lineup_info = load_agent(args)
    Handler.session = session
    Handler.catalog = catalog
    Handler.lineup_info = lineup_info
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}"
    print(
        f"[draft] serving {url} (phase weights={args.phase_weights}, T={args.temperature}, "
        f"dapan={args.dapan or 'off'}, seq={args.seq if args.seq and args.seq.exists() else 'off'}, "
        f"seq2={args.seq2 if args.seq2 and args.seq2.exists() else 'off'})"
    )
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[draft] stopped")


if __name__ == "__main__":
    main()
