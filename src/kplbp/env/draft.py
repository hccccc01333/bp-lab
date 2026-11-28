"""Single-game KPL draft environment.

Rules verified from 9,857 games (2020-2026) and 127 official ``bp_list``
records (2026 Challenger Cup):

* ``camp1`` is the blue side and has first pick.
* 4-ban era (2020 .. 2024 summer):
  ``B R B R`` bans, ``B R R B B R`` picks, ``R B R B`` bans,
  ``R B B R`` picks.
* 5-ban era (2024 annual finals onward):
  ``B R B R`` bans, ``B R R B B R`` picks, ``R B R B R B`` bans,
  ``R B B R`` picks.
* Series-wide global BP: in games 1-6, a team cannot pick a hero it has
  already picked in the same series.  Bans reset every game.  Cross-team
  reuse is legal.  Game 7 (blind pick) is handled by ``blind.py``.

The environment is deliberately framework-light: a mutable state with
``legal_mask`` / ``apply`` / ``observe``.  This keeps lookahead baselines and
vectorised rollouts cheap.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

ROLE_NAMES = ("对抗路", "打野", "中路", "发育路", "游走", "unknown")
ROLE_INDEX = {r: i for i, r in enumerate(ROLE_NAMES)}
N_ROLES = len(ROLE_NAMES)

# Per-hero dynamic features.  Hero identity is handled by the policy
# embedding; these flags tell the policy what the hero means right now.
HERO_FEATURE_NAMES = (
    "available",
    "own_pick",
    "opp_pick",
    "own_ban",
    "opp_ban",
    "own_used",
    "opp_used",
    "meta_pick_rate",
    "meta_ban_rate",
    *[f"role_{r}" for r in ROLE_NAMES],
)
N_HERO_FEATURES = len(HERO_FEATURE_NAMES)

GLOBAL_FEATURE_NAMES = (
    "side_red",
    "action_pick",
    "step_frac",
    "game_index_frac",
    "own_score_frac",
    "opp_score_frac",
    "score_diff_frac",
    "bo_frac",
    "ban_count_frac",
    "fearless",
    "blind",
    "own_used_frac",
    "opp_used_frac",
    "own_picks_frac",
    "opp_picks_frac",
    "phase_frac",
)
N_GLOBAL_FEATURES = len(GLOBAL_FEATURE_NAMES)


def build_sequence_ranked_5() -> list[tuple[str, str]]:
    """5v5 ranked/peak 5-ban template observed in 2000-2500 games.

    Ban phase 1: 3 bans per team (B R B R B R)
    Pick phase 1: B R R B B R
    Ban phase 2: 2 bans per team (R B R B)
    Pick phase 2: R B B R
    """
    seq: list[tuple[str, str]] = []
    for _ in range(3):
        seq += [("ban", "blue"), ("ban", "red")]
    seq += [
        ("pick", "blue"),
        ("pick", "red"),
        ("pick", "red"),
        ("pick", "blue"),
        ("pick", "blue"),
        ("pick", "red"),
    ]
    for _ in range(2):
        seq += [("ban", "red"), ("ban", "blue")]
    seq += [
        ("pick", "red"),
        ("pick", "blue"),
        ("pick", "blue"),
        ("pick", "red"),
    ]
    return seq


def build_sequence(ban_count: int) -> list[tuple[str, str]]:
    """Return the chronological ``(action, side)`` template.

    Side is ``"blue"`` (first pick) or ``"red"``.
    """
    if ban_count not in (4, 5):
        raise ValueError(f"unsupported ban_count: {ban_count}")
    seq: list[tuple[str, str]] = [
        ("ban", "blue"),
        ("ban", "red"),
        ("ban", "blue"),
        ("ban", "red"),
        ("pick", "blue"),
        ("pick", "red"),
        ("pick", "red"),
        ("pick", "blue"),
        ("pick", "blue"),
        ("pick", "red"),
    ]
    if ban_count == 5:
        seq += [
            ("ban", "red"),
            ("ban", "blue"),
            ("ban", "red"),
            ("ban", "blue"),
            ("ban", "red"),
            ("ban", "blue"),
        ]
    else:
        seq += [
            ("ban", "red"),
            ("ban", "blue"),
            ("ban", "red"),
            ("ban", "blue"),
        ]
    seq += [
        ("pick", "red"),
        ("pick", "blue"),
        ("pick", "blue"),
        ("pick", "red"),
    ]
    return seq


@dataclass
class HeroTable:
    """Static per-hero arrays aligned with the action space."""

    hero_ids: tuple[int, ...]
    names: tuple[str, ...]
    meta_pick_rate: np.ndarray
    meta_ban_rate: np.ndarray
    role_onehot: np.ndarray  # (H, N_ROLES)

    @property
    def n_heroes(self) -> int:
        return len(self.hero_ids)

    @classmethod
    def from_records(
        cls,
        records,
        hero_ids: Sequence[int],
        dapan: dict[int, dict] | None = None,
        dapan_segment: str = "match",
        dapan_weight: float = 0.4,
    ) -> "HeroTable":
        """Build from a list of dict records (e.g. pyarrow ``to_pylist``).

        ``dapan`` optionally blends Camp 大盘 pick/ban rates into the meta
        prior.  ``match`` (赛事) is the KPL-aligned segment; ``peak``/``top``
        are ranked 大盘 and are intentionally opt-in.
        """
        from ..data.dapan import get_metric

        by_id = {int(r["hero_id"]): r for r in records}
        ids = tuple(int(h) for h in hero_ids)
        names: list[str] = []
        pick: list[float] = []
        ban: list[float] = []
        roles: list[np.ndarray] = []
        for hid in ids:
            row = by_id.get(hid)
            if row is None:
                names.append(str(hid))
                pick_val = 0.0
                ban_val = 0.0
                roles.append(np.eye(N_ROLES, dtype=np.float32)[ROLE_INDEX["unknown"]])
            else:
                names.append(str(row.get("hero_name", hid)))
                pick_val = float(row.get("pick_rate", 0.0) or 0.0)
                ban_val = float(row.get("ban_rate", 0.0) or 0.0)
                role = str(row.get("role", "unknown"))
                roles.append(
                    np.eye(N_ROLES, dtype=np.float32)[ROLE_INDEX.get(role, ROLE_INDEX["unknown"])]
                )
            if dapan is not None:
                d_pick = get_metric(dapan, hid, dapan_segment, "pick_rate")
                d_ban = get_metric(dapan, hid, dapan_segment, "ban_rate")
                if d_pick is not None:
                    pick_val = (1.0 - dapan_weight) * pick_val + dapan_weight * d_pick
                if d_ban is not None:
                    ban_val = (1.0 - dapan_weight) * ban_val + dapan_weight * d_ban
            pick.append(pick_val)
            ban.append(ban_val)
        pick_arr = np.asarray(pick, dtype=np.float32)
        ban_arr = np.asarray(ban, dtype=np.float32)
        if pick_arr.max() > 0:
            pick_arr = pick_arr / pick_arr.max()
        if ban_arr.max() > 0:
            ban_arr = ban_arr / ban_arr.max()
        return cls(
            hero_ids=ids,
            names=tuple(names),
            meta_pick_rate=pick_arr,
            meta_ban_rate=ban_arr,
            role_onehot=np.stack(roles) if roles else np.zeros((0, N_ROLES), dtype=np.float32),
        )

    @classmethod
    def from_frame(cls, frame, hero_ids: Sequence[int]) -> "HeroTable":
        """Build from ``heroes.parquet``-like frame.

        Expected columns: ``hero_id``, ``hero_name``, ``role``,
        ``pick_rate``, ``ban_rate``.
        """
        by_id = {int(r.hero_id): r for r in frame.itertuples(index=False)}
        ids = tuple(int(h) for h in hero_ids)
        names: list[str] = []
        pick: list[float] = []
        ban: list[float] = []
        roles: list[np.ndarray] = []
        for hid in ids:
            row = by_id.get(hid)
            if row is None:
                names.append(str(hid))
                pick.append(0.0)
                ban.append(0.0)
                roles.append(np.eye(N_ROLES, dtype=np.float32)[ROLE_INDEX["unknown"]])
            else:
                names.append(str(row.hero_name))
                pick.append(float(row.pick_rate))
                ban.append(float(row.ban_rate))
                role = str(row.role) if hasattr(row, "role") else "unknown"
                roles.append(np.eye(N_ROLES, dtype=np.float32)[ROLE_INDEX.get(role, ROLE_INDEX["unknown"])])
        pick_arr = np.asarray(pick, dtype=np.float32)
        ban_arr = np.asarray(ban, dtype=np.float32)
        # Normalise rates so the policy sees a bounded priority signal.
        if pick_arr.max() > 0:
            pick_arr = pick_arr / pick_arr.max()
        if ban_arr.max() > 0:
            ban_arr = ban_arr / ban_arr.max()
        return cls(
            hero_ids=ids,
            names=tuple(names),
            meta_pick_rate=pick_arr,
            meta_ban_rate=ban_arr,
            role_onehot=np.stack(roles) if roles else np.zeros((0, N_ROLES), dtype=np.float32),
        )


@dataclass
class DraftObservation:
    hero_features: np.ndarray  # (H, N_HERO_FEATURES)
    global_features: np.ndarray  # (N_GLOBAL_FEATURES,)
    mask: np.ndarray  # (H,) bool
    action_type: str
    side: str
    action_index: int


@dataclass
class DraftState:
    """Mutable single-game draft state."""

    hero_table: HeroTable
    rules_ban_count: int = 5
    fearless: bool = True
    sequence_template: str = "kpl"
    bo: int = 1
    game_index: int = 1
    series_score_blue: int = 0
    series_score_red: int = 0
    blue_used: set[int] = field(default_factory=set)
    red_used: set[int] = field(default_factory=set)
    sequence: list[tuple[str, str]] = field(init=False)
    step: int = 0
    blue_picks: list[int] = field(default_factory=list)
    red_picks: list[int] = field(default_factory=list)
    blue_bans: list[int] = field(default_factory=list)
    red_bans: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.sequence_template == "ranked_5" and self.rules_ban_count == 5:
            self.sequence = build_sequence_ranked_5()
        else:
            self.sequence = build_sequence(self.rules_ban_count)
        self.blue_used = set(self.blue_used)
        self.red_used = set(self.red_used)
        self._hero_pos = {h: i for i, h in enumerate(self.hero_table.hero_ids)}

    # -- basic properties -------------------------------------------------
    @property
    def n_steps(self) -> int:
        return len(self.sequence)

    @property
    def current_side(self) -> str:
        return self.sequence[self.step][1]

    @property
    def current_action(self) -> str:
        return self.sequence[self.step][0]

    @property
    def done(self) -> bool:
        return self.step >= len(self.sequence)

    @property
    def n_heroes(self) -> int:
        return self.hero_table.n_heroes

    def picks(self, side: str) -> list[int]:
        return self.blue_picks if side == "blue" else self.red_picks

    def bans(self, side: str) -> list[int]:
        return self.blue_bans if side == "blue" else self.red_bans

    def used(self, side: str) -> set[int]:
        return self.blue_used if side == "blue" else self.red_used

    # -- legality ---------------------------------------------------------
    def legal_mask(self) -> np.ndarray:
        """Boolean mask over the hero-table action space."""
        if self.done:
            return np.zeros(self.n_heroes, dtype=bool)
        H = self.n_heroes
        table_ids = self.hero_table.hero_ids
        used_current = set(self.blue_picks) | set(self.red_picks) | set(self.blue_bans) | set(self.red_bans)
        side = self.current_side
        if self.current_action == "pick":
            own_used = self.used(side) if self.fearless else set()
            blocked = used_current | own_used
        else:
            # KPL 2026 rule 6.2 (cross-game ban pool): a team may not ban a hero
            # the *opponent* has already picked earlier in the same series.
            # Verifying against the corpus, only 53 of 63,487 bans from game 2
            # onwards hit an opponent-used hero (0.08%), so the rule holds.
            other = "red" if side == "blue" else "blue"
            opp_used = self.used(other) if self.fearless else set()
            blocked = used_current | opp_used
        blocked_pos = {self._hero_pos[h] for h in blocked if h in self._hero_pos}
        mask = np.ones(H, dtype=bool)
        if blocked_pos:
            mask[list(blocked_pos)] = False
        return mask

    def legal_hero_ids(self) -> list[int]:
        mask = self.legal_mask()
        return [self.hero_table.hero_ids[i] for i in np.flatnonzero(mask)]

    def is_legal(self, hero_index: int) -> bool:
        if self.done or hero_index < 0 or hero_index >= self.n_heroes:
            return False
        return bool(self.legal_mask()[hero_index])

    def is_legal_hero_id(self, hero_id: int) -> bool:
        pos = self._hero_pos.get(int(hero_id))
        return pos is not None and self.is_legal(pos)

    # -- transition -------------------------------------------------------
    def apply(self, hero_index: int) -> None:
        if self.done:
            raise RuntimeError("draft is already terminal")
        if not self.is_legal(hero_index):
            hid = self.hero_table.hero_ids[hero_index] if 0 <= hero_index < self.n_heroes else None
            raise ValueError(f"illegal action index={hero_index} hero={hid} at step={self.step}")
        hid = int(self.hero_table.hero_ids[hero_index])
        action = self.current_action
        side = self.current_side
        if action == "pick":
            self.picks(side).append(hid)
            if self.fearless:
                self.used(side).add(hid)
        else:
            self.bans(side).append(hid)
        self.step += 1

    def apply_hero_id(self, hero_id: int) -> None:
        if hero_id not in self._hero_pos:
            raise ValueError(f"hero {hero_id} not in action space")
        self.apply(self._hero_pos[hero_id])

    def skip(self) -> None:
        """Advance one action slot without assigning a hero.

        Used when replaying drafts that contain a LEGACY placeholder for a hero
        whose mechanism changed after the game was played.  The slot is consumed
        so later actions stay at the correct phase, but no hero is added to the
        used pools or to the observation.
        """
        if self.done:
            raise RuntimeError("draft is already terminal")
        self.step += 1

    # -- observation ------------------------------------------------------
    def observe(self, side: str | None = None) -> DraftObservation:
        """Observation from ``side``'s perspective (default: side to act)."""
        side = side or self.current_side
        if side not in ("blue", "red"):
            raise ValueError(side)
        opp = "red" if side == "blue" else "blue"
        own_picks = set(self.picks(side))
        opp_picks = set(self.picks(opp))
        own_bans = set(self.bans(side))
        opp_bans = set(self.bans(opp))
        own_used = self.used(side)
        opp_used = self.used(opp)
        mask = self.legal_mask() if side == self.current_side else self._available_for_side(side)

        H = self.n_heroes
        feats = np.zeros((H, N_HERO_FEATURES), dtype=np.float32)
        table = self.hero_table.hero_ids
        for i, hid in enumerate(table):
            feats[i, 0] = float(mask[i])
            feats[i, 1] = float(hid in own_picks)
            feats[i, 2] = float(hid in opp_picks)
            feats[i, 3] = float(hid in own_bans)
            feats[i, 4] = float(hid in opp_bans)
            feats[i, 5] = float(hid in own_used)
            feats[i, 6] = float(hid in opp_used)
        feats[:, 7] = self.hero_table.meta_pick_rate
        feats[:, 8] = self.hero_table.meta_ban_rate
        feats[:, 9 : 9 + N_ROLES] = self.hero_table.role_onehot

        action_pick = 1.0 if self.current_action == "pick" else 0.0
        phase = self._phase_index()
        own_score = self.series_score_blue if side == "blue" else self.series_score_red
        opp_score = self.series_score_red if side == "blue" else self.series_score_blue
        g = np.array(
            [
                1.0 if side == "red" else 0.0,
                action_pick,
                self.step / max(1, self.n_steps),
                self.game_index / 7.0,
                own_score / max(1, self.bo),
                opp_score / max(1, self.bo),
                (own_score - opp_score) / max(1, self.bo),
                self.bo / 7.0,
                self.rules_ban_count / 5.0,
                1.0 if self.fearless else 0.0,
                0.0,
                len(own_used) / 5.0,
                len(opp_used) / 5.0,
                len(own_picks) / 5.0,
                len(opp_picks) / 5.0,
                phase / 3.0,
            ],
            dtype=np.float32,
        )
        return DraftObservation(
            hero_features=feats,
            global_features=g,
            mask=mask,
            action_type=self.current_action,
            side=side,
            action_index=self.step,
        )

    def _available_for_side(self, side: str) -> np.ndarray:
        """Availability mask for a non-acting side (used for value/lookahead)."""
        used_current = set(self.blue_picks) | set(self.red_picks) | set(self.blue_bans) | set(self.red_bans)
        blocked = used_current | (self.used(side) if self.fearless else set())
        mask = np.ones(self.n_heroes, dtype=bool)
        for hid in blocked:
            i = self._hero_pos.get(hid)
            if i is not None:
                mask[i] = False
        return mask

    def _phase_index(self) -> int:
        """0=ban1, 1=pick1, 2=ban2, 3=pick2."""
        if self.done:
            return 3
        current, _ = self.sequence[self.step]
        seen_pick = any(action == "pick" for action, _ in self.sequence[: self.step])
        if current == "pick":
            # The first pick phase starts at the first pick action; the second
            # starts only after every second-phase ban has been used.
            n_bans_done = len(self.blue_bans) + len(self.red_bans)
            expected = 10 if self.rules_ban_count == 5 else 8
            return 3 if n_bans_done >= expected else 1
        return 2 if seen_pick else 0

    # -- utility ----------------------------------------------------------
    def clone(self) -> "DraftState":
        return DraftState(
            hero_table=self.hero_table,
            rules_ban_count=self.rules_ban_count,
            fearless=self.fearless,
            sequence_template=self.sequence_template,
            bo=self.bo,
            game_index=self.game_index,
            series_score_blue=self.series_score_blue,
            series_score_red=self.series_score_red,
            blue_used=set(self.blue_used),
            red_used=set(self.red_used),
            step=self.step,
            blue_picks=list(self.blue_picks),
            red_picks=list(self.red_picks),
            blue_bans=list(self.blue_bans),
            red_bans=list(self.red_bans),
        )

    def final_lineups(self) -> tuple[list[int], list[int]]:
        if not self.done:
            raise RuntimeError("draft is not terminal")
        return list(self.blue_picks), list(self.red_picks)


def replay_sets(
    hero_table: HeroTable,
    blue_picks: Sequence[int],
    red_picks: Sequence[int],
    blue_bans: Sequence[int],
    red_bans: Sequence[int],
    ban_count: int | None = None,
    fearless: bool = False,
) -> DraftState:
    """Fill the sequence with the given sets (for tests / data validation).

    The historical archive stores final sets, not per-step order, so any
    assignment of the sets to the phase slots is a valid reconstruction.
    """
    if ban_count is None:
        ban_count = len(blue_bans)
    state = DraftState(
        hero_table=hero_table,
        rules_ban_count=ban_count,
        fearless=fearless,
        bo=1,
        game_index=1,
    )
    queues = {
        ("pick", "blue"): list(blue_picks),
        ("pick", "red"): list(red_picks),
        ("ban", "blue"): list(blue_bans),
        ("ban", "red"): list(red_bans),
    }
    while not state.done:
        key = (state.current_action, state.current_side)
        if not queues[key]:
            raise ValueError(f"not enough {key} entries for sequence")
        hid = queues[key].pop(0)
        state.apply_hero_id(hid)
    return state


def apply_meta_override(table: HeroTable, path) -> HeroTable:
    """Replace a table's meta pick/ban rates from a saved ``hero_meta.npz``.

    BC training uses pre-2026 rates; evaluation and PPO must see the same
    features or the BC anchor is evaluated off-distribution.
    """
    import numpy as np

    payload = np.load(path)
    src_ids = [int(x) for x in payload["hero_ids"]]
    pos = {hid: i for i, hid in enumerate(src_ids)}
    pick = np.zeros(table.n_heroes, dtype=np.float32)
    ban = np.zeros(table.n_heroes, dtype=np.float32)
    for i, hid in enumerate(table.hero_ids):
        j = pos.get(int(hid))
        if j is not None:
            pick[i] = float(payload["meta_pick"][j])
            ban[i] = float(payload["meta_ban"][j])
    table.meta_pick_rate = pick
    table.meta_ban_rate = ban
    return table
