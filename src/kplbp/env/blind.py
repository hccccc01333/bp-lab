"""BO7 game 7: 巅峰对决 (blind pick).

In game 7 both teams submit five heroes simultaneously.  There are no bans,
no series-wide pick restriction, and the same hero may appear on both sides.
The historical archive does not contain game-level rows for game 7 (76 BO7
series reached 3-3 but only six games were recorded), so the environment
models it explicitly instead of silently dropping it.

For the policy, the order is a modelling device: blue picks five, then red
picks five, but the observation of the second team hides the first team's
picks and the legal mask ignores them.  This is equivalent to simultaneity.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .draft import (
    DraftObservation,
    HeroTable,
    N_GLOBAL_FEATURES,
    N_HERO_FEATURES,
    N_ROLES,
)


@dataclass
class BlindPickState:
    hero_table: HeroTable
    bo: int = 7
    game_index: int = 7
    series_score_blue: int = 3
    series_score_red: int = 3
    step: int = 0
    blue_picks: list[int] = field(default_factory=list)
    red_picks: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._hero_pos = {h: i for i, h in enumerate(self.hero_table.hero_ids)}

    @property
    def n_steps(self) -> int:
        return 10

    @property
    def n_heroes(self) -> int:
        return self.hero_table.n_heroes

    @property
    def current_side(self) -> str:
        return "blue" if self.step < 5 else "red"

    @property
    def current_action(self) -> str:
        return "pick"

    @property
    def done(self) -> bool:
        return self.step >= 10

    def picks(self, side: str) -> list[int]:
        return self.blue_picks if side == "blue" else self.red_picks

    def legal_mask(self) -> np.ndarray:
        """Only the acting team's own picks are blocked (mirrors allowed)."""
        if self.done:
            return np.zeros(self.n_heroes, dtype=bool)
        own = set(self.picks(self.current_side))
        mask = np.ones(self.n_heroes, dtype=bool)
        for hid in own:
            i = self._hero_pos.get(hid)
            if i is not None:
                mask[i] = False
        return mask

    def legal_mask_for(self, side: str) -> np.ndarray:
        if self.done:
            return np.zeros(self.n_heroes, dtype=bool)
        own = set(self.picks(side))
        mask = np.ones(self.n_heroes, dtype=bool)
        for hid in own:
            i = self._hero_pos.get(hid)
            if i is not None:
                mask[i] = False
        return mask

    def is_legal(self, hero_index: int) -> bool:
        if self.done or hero_index < 0 or hero_index >= self.n_heroes:
            return False
        return bool(self.legal_mask()[hero_index])

    def apply(self, hero_index: int) -> None:
        if self.done:
            raise RuntimeError("blind pick is already terminal")
        if not self.is_legal(hero_index):
            raise ValueError(f"illegal blind action index={hero_index}")
        hid = int(self.hero_table.hero_ids[hero_index])
        self.picks(self.current_side).append(hid)
        self.step += 1

    def apply_hero_id(self, hero_id: int) -> None:
        if hero_id not in self._hero_pos:
            raise ValueError(f"hero {hero_id} not in action space")
        self.apply(self._hero_pos[hero_id])

    def observe(self, side: str | None = None) -> DraftObservation:
        side = side or self.current_side
        opp = "red" if side == "blue" else "blue"
        own_picks = set(self.picks(side))
        # Hide the opponent's picks: both teams choose simultaneously.
        mask = self.legal_mask_for(side)

        H = self.n_heroes
        feats = np.zeros((H, N_HERO_FEATURES), dtype=np.float32)
        for i, hid in enumerate(self.hero_table.hero_ids):
            feats[i, 0] = float(mask[i])
            feats[i, 1] = float(hid in own_picks)
            # feats[i, 2] (opp_pick) deliberately 0
        feats[:, 7] = self.hero_table.meta_pick_rate
        feats[:, 8] = self.hero_table.meta_ban_rate
        feats[:, 9 : 9 + N_ROLES] = self.hero_table.role_onehot

        own_score = self.series_score_blue if side == "blue" else self.series_score_red
        opp_score = self.series_score_red if side == "blue" else self.series_score_blue
        g = np.array(
            [
                1.0 if side == "red" else 0.0,
                1.0,  # pick
                self.step / 10.0,
                self.game_index / 7.0,
                own_score / max(1, self.bo),
                opp_score / max(1, self.bo),
                (own_score - opp_score) / max(1, self.bo),
                self.bo / 7.0,
                0.0,  # no bans
                0.0,  # fearless disabled
                1.0,  # blind flag
                0.0,
                0.0,
                len(own_picks) / 5.0,
                0.0,  # opponent picks hidden
                3.0 / 3.0,  # pick2 phase
            ],
            dtype=np.float32,
        )
        return DraftObservation(
            hero_features=feats,
            global_features=g,
            mask=mask,
            action_type="pick",
            side=side,
            action_index=self.step,
        )

    def clone(self) -> "BlindPickState":
        return BlindPickState(
            hero_table=self.hero_table,
            bo=self.bo,
            game_index=self.game_index,
            series_score_blue=self.series_score_blue,
            series_score_red=self.series_score_red,
            step=self.step,
            blue_picks=list(self.blue_picks),
            red_picks=list(self.red_picks),
        )

    def final_lineups(self) -> tuple[list[int], list[int]]:
        if not self.done:
            raise RuntimeError("blind pick is not terminal")
        return list(self.blue_picks), list(self.red_picks)
