"""BO3 / BO5 / BO7 series environment.

The series owns the two teams' used-hero pools and the score.  Each game is a
normal ``DraftState`` except a 3-3 BO7 game 7, which is a ``BlindPickState``.

Side assignment
---------------
KPL data shows the winner is on the first-pick side in 68% of games 2+, so
the previous loser is choosing side (usually red).  This environment now
supports that rule:

* game 1 side is set by the caller/league rule;
* after games 1-6 the loser chooses blue/red for the next game;
* at 3-3, the first team to reach 3 wins chooses the side for game 7;
* by default the choice is automated (loser=red, G7=blue) so existing
  callers remain compatible; ``auto_side_choice=False`` pauses the series
  and requires ``choose_side()``.

Rewards
-------
The environment returns the game and series winners.  The RL trainer converts
them to the learner's perspective and may subtract an uncertainty penalty
from the terminal reward.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np

from .blind import BlindPickState
from .draft import DraftObservation, DraftState, HeroTable
from .simulator import WinSimulator
from .value import HeroValueModel

if TYPE_CHECKING:
    from ..data.combo_value import ComboValueModel

Team = Literal["A", "B"]


@dataclass
class SeriesConfig:
    bo: int = 7
    ban_count: int = 5
    fearless: bool = True
    sequence_template: str = "kpl"
    year: int = 2026
    elo_diff_ab: float = 0.0
    uncertainty_penalty: float = 0.0
    phase_reward: float = 0.1
    series_reward: float = 0.3
    value_model: HeroValueModel | None = None
    value_weight: float = 1.0
    combo_model: "ComboValueModel | None" = None
    auto_side_choice: bool = True
    loser_default_side: Literal["blue", "red"] = "red"
    game7_default_side: Literal["blue", "red"] = "blue"


@dataclass
class StepResult:
    game_over: bool = False
    series_over: bool = False
    last_game_winner: Team | None = None
    series_winner: Team | None = None
    p_blue: float | None = None
    p_std: float | None = None
    blue_won: bool | None = None
    value_margin_blue: float | None = None
    combo_margin_blue: float | None = None
    pending_side_team: Team | None = None
    pending_side_kind: str | None = None


@dataclass
class SeriesState:
    hero_table: HeroTable
    simulator: WinSimulator
    config: SeriesConfig
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng())
    score: dict[str, int] = field(default_factory=lambda: {"A": 0, "B": 0})
    used: dict[str, set[int]] = field(default_factory=lambda: {"A": set(), "B": set()})
    game_index: int = 1
    first_blue: Team = "A"
    blue_team: Team = "A"
    draft: DraftState | BlindPickState | None = None
    done: bool = False
    series_winner: Team | None = None
    last_game_winner: Team | None = None
    last_game_p_blue: float | None = None
    last_game_p_std: float | None = None
    last_game_blue_won: bool | None = None
    history: list[dict] = field(default_factory=list)
    pending_side_team: Team | None = None
    pending_side_kind: str | None = None
    first_to_three: Team | None = None

    def __post_init__(self) -> None:
        self.max_wins = self.config.bo // 2 + 1
        if self.first_blue not in ("A", "B"):
            self.first_blue = "A"
        if self.blue_team not in ("A", "B"):
            self.blue_team = self.first_blue
        if self.draft is None:
            self._start_game()

    # -- team / side helpers ---------------------------------------------
    @property
    def other_team(self) -> Team:
        return "B" if self.blue_team == "A" else "A"

    @property
    def current_side(self) -> str:
        assert self.draft is not None
        return self.draft.current_side

    @property
    def current_team(self) -> Team:
        return self.blue_team if self.current_side == "blue" else self.other_team

    @property
    def current_action(self) -> str:
        assert self.draft is not None
        return self.draft.current_action

    @property
    def draft_done(self) -> bool:
        return self.draft is None or self.draft.done

    def team_side(self, team: Team) -> str:
        return "blue" if team == self.blue_team else "red"

    def side_team(self, side: str) -> Team:
        return self.blue_team if side == "blue" else self.other_team

    # -- game setup -------------------------------------------------------
    def _start_game(self) -> None:
        if self.done:
            self.draft = None
            return
        # Game 1 side is set by the caller/league rule.  Later sides are
        # assigned by the previous loser (or the first-to-three team for G7).
        if self.game_index == 1:
            self.blue_team = self.first_blue
        red_team = self.other_team
        blue_used = set(self.used[self.blue_team])
        red_used = set(self.used[red_team])

        is_game7 = (
            self.config.bo == 7
            and self.score["A"] == 3
            and self.score["B"] == 3
            and self.game_index == 7
        )
        if is_game7:
            self.draft = BlindPickState(
                hero_table=self.hero_table,
                bo=7,
                game_index=7,
                series_score_blue=self.score[self.blue_team],
                series_score_red=self.score[red_team],
            )
        else:
            self.draft = DraftState(
                hero_table=self.hero_table,
                rules_ban_count=self.config.ban_count,
                fearless=self.config.fearless,
                sequence_template=self.config.sequence_template,
                bo=self.config.bo,
                game_index=self.game_index,
                series_score_blue=self.score[self.blue_team],
                series_score_red=self.score[red_team],
                blue_used=blue_used,
                red_used=red_used,
            )

    # -- environment API --------------------------------------------------
    def legal_mask(self) -> np.ndarray:
        if self.done or self.draft is None:
            return np.zeros(self.hero_table.n_heroes, dtype=bool)
        return self.draft.legal_mask()

    def observe(self, side: str | None = None) -> DraftObservation:
        if self.done or self.draft is None:
            raise RuntimeError("series is over")
        return self.draft.observe(side)

    def step(self, hero_index: int) -> StepResult:
        if self.done or self.draft is None:
            raise RuntimeError("series is over")
        self.draft.apply(hero_index)
        if not self.draft.done:
            return StepResult()
        return self._resolve_game()

    def _resolve_game(self) -> StepResult:
        assert self.draft is not None
        blue_picks, red_picks = self.draft.final_lineups()
        blue_team = self.blue_team
        red_team = self.other_team
        elo_a, elo_b = self.config.elo_diff_ab, 0.0
        elo_blue = elo_a if blue_team == "A" else elo_b
        elo_red = elo_b if blue_team == "A" else elo_a
        score_diff_blue = self.score[blue_team] - self.score[red_team]

        p_blue, p_std = self.simulator.predict(
            blue_picks,
            red_picks,
            elo_diff=elo_blue - elo_red,
            game_index=self.game_index,
            score_diff=score_diff_blue,
        )
        p_blue = float(np.clip(p_blue, 1e-4, 1 - 1e-4))
        blue_won = bool(self.rng.random() < p_blue)
        winner: Team = blue_team if blue_won else red_team
        value_margin = 0.0
        if self.config.value_model is not None:
            value_margin = float(
                self.config.value_model.value_margin(blue_picks, red_picks)
            )
        combo_margin = 0.0
        if self.config.combo_model is not None:
            combo_margin = float(
                self.config.combo_model.value_margin(blue_picks, red_picks)
            )

        self.score[winner] += 1
        # Update the series-wide used pools from the final picks.  In game 7
        # the series ends, so this is informational only.
        if not isinstance(self.draft, BlindPickState):
            self.used[blue_team].update(blue_picks)
            self.used[red_team].update(red_picks)

        self.last_game_winner = winner
        self.last_game_p_blue = p_blue
        self.last_game_p_std = p_std
        self.last_game_blue_won = blue_won
        if self.first_to_three is None and self.score[winner] == 3:
            self.first_to_three = winner
        loser = red_team if winner == blue_team else blue_team
        self.history.append(
            {
                "game_index": self.game_index,
                "blue_team": blue_team,
                "blue_picks": list(blue_picks),
                "red_picks": list(red_picks),
                "p_blue": p_blue,
                "p_std": p_std,
                "blue_won": blue_won,
                "winner": winner,
                "blind": isinstance(self.draft, BlindPickState),
                "value_margin_blue": value_margin,
                "combo_margin_blue": combo_margin,
                "score_after": dict(self.score),
                "loser": loser,
            }
        )

        if self.score[winner] >= self.max_wins:
            self.done = True
            self.series_winner = winner
            self.draft = None
            return StepResult(
                game_over=True,
                series_over=True,
                last_game_winner=winner,
                series_winner=winner,
                p_blue=p_blue,
                p_std=p_std,
                blue_won=blue_won,
                value_margin_blue=value_margin,
                combo_margin_blue=combo_margin,
            )

        self.game_index += 1
        is_game7 = (
            self.config.bo == 7
            and self.score["A"] == 3
            and self.score["B"] == 3
            and self.game_index == 7
        )
        chooser = (self.first_to_three or winner) if is_game7 else loser
        self.pending_side_team = chooser
        self.pending_side_kind = "game7" if is_game7 else "loser"
        if self.config.auto_side_choice:
            side = self.config.game7_default_side if is_game7 else self.config.loser_default_side
            self.choose_side(chooser, side)
        else:
            self.draft = None
        return StepResult(
            game_over=True,
            series_over=False,
            last_game_winner=winner,
            series_winner=None,
            p_blue=p_blue,
            p_std=p_std,
            blue_won=blue_won,
            value_margin_blue=value_margin,
            combo_margin_blue=combo_margin,
            pending_side_team=self.pending_side_team,
            pending_side_kind=self.pending_side_kind,
        )

    def choose_side(self, team: Team, side: Literal["blue", "red"]) -> None:
        """Loser/first-to-three chooses the side for the next game."""
        if self.done or self.pending_side_team is None:
            raise RuntimeError("no side choice is pending")
        if team != self.pending_side_team:
            raise ValueError(f"side choice belongs to {self.pending_side_team}")
        if side not in ("blue", "red"):
            raise ValueError("side must be blue or red")
        self.blue_team = team if side == "blue" else ("B" if team == "A" else "A")
        self.pending_side_team = None
        self.pending_side_kind = None
        self._start_game()

    # -- utility ----------------------------------------------------------
    def clone(self) -> "SeriesState":
        """Deep-ish copy for lookahead.  The RNG state is copied too."""
        clone = SeriesState(
            hero_table=self.hero_table,
            simulator=self.simulator,
            config=self.config,
            rng=copy.deepcopy(self.rng),
            score=dict(self.score),
            used={k: set(v) for k, v in self.used.items()},
            game_index=self.game_index,
            first_blue=self.first_blue,
            blue_team=self.blue_team,
            draft=self.draft.clone() if self.draft is not None else None,
            done=self.done,
            series_winner=self.series_winner,
            last_game_winner=self.last_game_winner,
            last_game_p_blue=self.last_game_p_blue,
            last_game_p_std=self.last_game_p_std,
            last_game_blue_won=self.last_game_blue_won,
            history=[dict(h) for h in self.history],
            pending_side_team=self.pending_side_team,
            pending_side_kind=self.pending_side_kind,
            first_to_three=self.first_to_three,
        )
        return clone


def make_series(
    hero_table: HeroTable,
    simulator: WinSimulator,
    bo: int = 7,
    ban_count: int = 5,
    seed: int | None = None,
    first_blue: Team | None = None,
    **config_kwargs,
) -> SeriesState:
    rng = np.random.default_rng(seed)
    if first_blue is None:
        first_blue = "A" if rng.random() < 0.5 else "B"
    config = SeriesConfig(bo=bo, ban_count=ban_count, **config_kwargs)
    return SeriesState(
        hero_table=hero_table,
        simulator=simulator,
        config=config,
        rng=rng,
        first_blue=first_blue,
    )
