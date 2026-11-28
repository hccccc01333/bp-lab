"""Runtime adapter: PPO + sequence-BC phase blend for a live draft state.

The sequence model needs the ordered prefix of actions.  ``DraftState`` and
``BlindPickState`` store per-team ordered lists, so the prefix can be rebuilt
without changing the environment or the UI protocol.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from ..env.blind import BlindPickState
from ..env.draft import DraftState, HeroTable
from .policy import DraftPolicy
from .seq_policy import SeqDraftPolicy


def prefix_from_state(
    state: DraftState | BlindPickState,
    table: HeroTable,
    max_steps: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Rebuild the ordered action prefix from a draft state."""
    heroes = np.full(max_steps, -1, dtype=np.int64)
    kinds = np.zeros(max_steps, dtype=np.int64)
    sides = np.zeros(max_steps, dtype=np.int64)
    n = 0
    if isinstance(state, BlindPickState):
        for hid in state.blue_picks[: state.step]:
            heroes[n] = table.hero_ids.index(int(hid))
            kinds[n] = 1
            sides[n] = 0
            n += 1
        for i in range(max(0, state.step - 5)):
            heroes[n] = table.hero_ids.index(int(state.red_picks[i]))
            kinds[n] = 1
            sides[n] = 1
            n += 1
    else:
        counters = {("pick", "blue"): 0, ("pick", "red"): 0, ("ban", "blue"): 0, ("ban", "red"): 0}
        for kind, side in state.sequence[: state.step]:
            arr = state.picks(side) if kind == "pick" else state.bans(side)
            idx = counters[(kind, side)]
            hid = int(arr[idx])
            counters[(kind, side)] += 1
            heroes[n] = table.hero_ids.index(hid)
            kinds[n] = 0 if kind == "ban" else 1
            sides[n] = 0 if side == "blue" else 1
            n += 1
    return heroes, kinds, sides, n


@dataclass
class SeqBlendRuntime:
    ppo: DraftPolicy
    seq: SeqDraftPolicy
    table: HeroTable
    seq2: SeqDraftPolicy | None = None
    seq_weights: tuple[float, float, float, float] = (1.0, 0.7, 0.6, 0.4)
    temperature: float = 1.0
    blue_ids: torch.Tensor | None = None
    blue_roles: torch.Tensor | None = None
    red_ids: torch.Tensor | None = None
    red_roles: torch.Tensor | None = None
    player_pool: torch.Tensor | None = None
    lineup_form: torch.Tensor | None = None  # (10, F) as-of-date form, blue-then-red
    patch_descriptor: torch.Tensor | None = None
    relation_counter: np.ndarray | None = None
    relation_duo: np.ndarray | None = None
    relation_trio: np.ndarray | None = None
    relation_hero_ids: tuple[int, ...] | None = None
    relation_alpha_pick: float = 0.0
    relation_alpha_ban: float = 0.0
    relation_w_duo_pick: float = 0.5
    relation_w_duo_ban: float = 1.0
    meta_prior_dates: tuple[str, ...] | None = None
    meta_prior_matrix: np.ndarray | None = None
    meta_prior_hero_ids: tuple[int, ...] | None = None
    meta_alpha: float = 0.0
    current_date: str | None = None

    def _time_features(self) -> torch.Tensor | None:
        """Recompute the offline time features (train_bc_seq to_data) for today."""
        if self.current_date is None or getattr(self.seq, "time_encoder", None) is None:
            return None
        d = np.datetime64(str(self.current_date)[:10])
        days = (d - np.datetime64("2024-10-01")).astype("timedelta64[D]").astype(np.float32)
        month = int(d.astype("datetime64[M]").astype(np.int64) % 12)
        tf = np.array(
            [[days / 730.0, np.sin(2 * np.pi * month / 12.0), np.cos(2 * np.pi * month / 12.0)]],
            dtype=np.float32,
        )
        return torch.as_tensor(tf)

    def _lineup_kwargs(self, state: DraftState | BlindPickState) -> dict:
        if self.blue_ids is None or self.red_ids is None:
            return {}
        side = str(getattr(state, "current_side", "blue"))
        if side == "red":
            ids = torch.cat([self.red_ids, self.blue_ids]).unsqueeze(0)
            roles = torch.cat([self.red_roles, self.blue_roles]).unsqueeze(0)
        else:
            ids = torch.cat([self.blue_ids, self.red_ids]).unsqueeze(0)
            roles = torch.cat([self.blue_roles, self.red_roles]).unsqueeze(0)
        kwargs = {"lineup_ids": ids, "lineup_roles": roles}
        if self.player_pool is not None:
            kwargs["lineup_pool"] = self.player_pool[ids.clamp(min=0)]
        if self.lineup_form is not None and getattr(self.seq, "form_proj", None) is not None:
            if side == "red":
                form = torch.cat([self.lineup_form[5:], self.lineup_form[:5]]).unsqueeze(0)
            else:
                form = self.lineup_form.unsqueeze(0)
            kwargs["lineup_form"] = form
        tf = self._time_features()
        if tf is not None:
            kwargs["time_features"] = tf
        if self.patch_descriptor is not None:
            kwargs["patch_descriptor"] = self.patch_descriptor.unsqueeze(0)
        return kwargs

    def __post_init__(self) -> None:
        self.ppo.eval()
        self.seq.eval()
        if self.seq2 is not None:
            self.seq2.eval()
        self._hero_pos = {int(h): i for i, h in enumerate(self.table.hero_ids)}
        self._build_relation_map()
        self._build_meta_map()

    def _build_relation_map(self) -> None:
        self._rel_pos: np.ndarray | None = None
        if self.relation_counter is not None:
            rel_ids = self.relation_hero_ids or tuple(int(h) for h in self.table.hero_ids)
            rel_index = {int(h): i for i, h in enumerate(rel_ids)}
            self._rel_pos = np.asarray(
                [rel_index.get(int(h), -1) for h in self.table.hero_ids], dtype=np.int64
            )

    def _build_meta_map(self) -> None:
        self._meta_index: dict[str, int] | None = None
        self._meta_pos: np.ndarray | None = None
        if self.meta_prior_dates is not None and self.meta_prior_matrix is not None:
            self._meta_index = {str(d)[:10]: i for i, d in enumerate(self.meta_prior_dates)}
            meta_ids = self.meta_prior_hero_ids or tuple(int(h) for h in self.table.hero_ids)
            pos = {int(h): i for i, h in enumerate(meta_ids)}
            self._meta_pos = np.asarray(
                [pos.get(int(h), -1) for h in self.table.hero_ids], dtype=np.int64
            )

    def set_meta_prior(
        self,
        dates: tuple[str, ...],
        matrix: np.ndarray,
        hero_ids: tuple[int, ...] | None = None,
        alpha: float = 0.0,
    ) -> None:
        self.meta_prior_dates = dates
        self.meta_prior_matrix = matrix
        self.meta_prior_hero_ids = hero_ids
        self.meta_alpha = float(alpha)
        self._build_meta_map()

    def _meta_bonus(self, state: DraftState | BlindPickState) -> torch.Tensor | None:
        if (
            self._meta_index is None
            or self._meta_pos is None
            or self.meta_prior_matrix is None
            or self.meta_alpha == 0.0
            or not self.current_date
        ):
            return None
        phase = 3
        if hasattr(state, "_phase_index"):
            try:
                phase = int(state._phase_index())
            except Exception:
                phase = 3
        if phase == 0:
            return None
        row = self._meta_index.get(str(self.current_date)[:10])
        if row is None:
            return None
        src = self.meta_prior_matrix[row]
        vec = np.zeros(len(self.table.hero_ids), dtype=np.float32)
        valid = self._meta_pos >= 0
        vec[valid] = src[self._meta_pos[valid]]
        return torch.as_tensor(np.clip(vec, -3.0, 3.0)).unsqueeze(0) * self.meta_alpha

    def set_relation_prior(
        self,
        counter: np.ndarray,
        duo: np.ndarray | None,
        trio: np.ndarray | None,
        hero_ids: tuple[int, ...] | None = None,
        alpha_pick: float = 0.0,
        alpha_ban: float = 0.0,
        w_duo_pick: float = 0.5,
        w_duo_ban: float = 1.0,
    ) -> None:
        """Attach relation matrices after construction (e.g. from a loader)."""
        self.relation_counter = counter
        self.relation_duo = duo
        self.relation_trio = trio
        self.relation_hero_ids = hero_ids
        self.relation_alpha_pick = float(alpha_pick)
        self.relation_alpha_ban = float(alpha_ban)
        self.relation_w_duo_pick = float(w_duo_pick)
        self.relation_w_duo_ban = float(w_duo_ban)
        self._build_relation_map()

    def _relation_bonus(self, state: DraftState | BlindPickState) -> torch.Tensor | None:
        if self._rel_pos is None or self.relation_counter is None:
            return None
        action = str(getattr(state, "current_action", "pick"))
        phase = 3
        if hasattr(state, "_phase_index"):
            try:
                phase = int(state._phase_index())
            except Exception:
                phase = 3
        if action == "pick":
            alpha = float(self.relation_alpha_pick)
            w_duo = float(self.relation_w_duo_pick)
        elif action == "ban" and phase == 2:
            alpha = float(self.relation_alpha_ban)
            w_duo = float(self.relation_w_duo_ban)
        else:
            return None
        if alpha == 0.0:
            return None

        side = str(getattr(state, "current_side", "blue"))
        opp = "red" if side == "blue" else "blue"
        own = [self._hero_pos[int(h)] for h in state.picks(side) if int(h) in self._hero_pos]
        enemy = [self._hero_pos[int(h)] for h in state.picks(opp) if int(h) in self._hero_pos]
        own = [int(self._rel_pos[i]) for i in own if int(self._rel_pos[i]) >= 0]
        enemy = [int(self._rel_pos[i]) for i in enemy if int(self._rel_pos[i]) >= 0]

        r = self.relation_counter.shape[0]
        score = np.zeros(r, dtype=np.float32)
        if action == "pick":
            if enemy:
                score += self.relation_counter[:, enemy].mean(axis=1)
            if own and self.relation_duo is not None:
                score += w_duo * self.relation_duo[:, own].mean(axis=1)
        else:
            # Ban2: deny a hero that counters our picks or combos with theirs.
            if own:
                score += self.relation_counter[:, own].mean(axis=1)
            if enemy and self.relation_duo is not None:
                score += w_duo * self.relation_duo[:, enemy].mean(axis=1)

        vec = np.zeros(len(self.table.hero_ids), dtype=np.float32)
        valid = self._rel_pos >= 0
        vec[valid] = np.clip(score[self._rel_pos[valid]], -3.0, 3.0)
        return torch.as_tensor(vec).unsqueeze(0) * alpha

    def _prefix(self, state: DraftState | BlindPickState) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        heroes, kinds, sides, n = prefix_from_state(state, self.table, self.seq.config.max_steps)
        return (
            torch.as_tensor(heroes).unsqueeze(0),
            torch.as_tensor(kinds).unsqueeze(0),
            torch.as_tensor(sides).unsqueeze(0),
            torch.as_tensor([n], dtype=torch.long),
        )

    def logits(self, state: DraftState | BlindPickState) -> torch.Tensor:
        obs = state.observe()
        hf, gf, mask = DraftPolicy._to_tensors([obs])
        prior = self.ppo.prior_logits(hf, gf, mask) if self.ppo.config.use_prior else None
        with torch.no_grad():
            ppo_logits, _ = self.ppo.forward(hf, gf, mask, prior=prior)
            lineup_kwargs = self._lineup_kwargs(state) if self.seq.config.n_players > 0 else {}
            seq_logits, _ = self.seq(*self._prefix(state), hf, gf, mask, **lineup_kwargs)
            if self.seq2 is not None:
                seq2_logits, _ = self.seq2(*self._prefix(state), hf, gf, mask, **lineup_kwargs)
                seq_logits = 0.5 * (seq_logits + seq2_logits)
        phase = int(torch.round(gf[0, 15] * 3.0).item())
        phase = max(0, min(3, phase))
        w = float(self.seq_weights[phase])
        out = ((1.0 - w) * ppo_logits + w * seq_logits) / max(self.temperature, 1e-6)
        bonus = self._relation_bonus(state)
        if bonus is not None:
            out = out + bonus
        meta_bonus = self._meta_bonus(state)
        if meta_bonus is not None:
            out = out + meta_bonus
        return out

    @torch.no_grad()
    def act(self, state: DraftState | BlindPickState, deterministic: bool = True) -> int:
        logits = self.logits(state)
        if deterministic:
            return int(logits.argmax(dim=-1).item())
        probs = F.softmax(logits, dim=-1)
        return int(torch.multinomial(probs, 1).item())

    @torch.no_grad()
    def topk(self, state: DraftState | BlindPickState, k: int | None = 3) -> list[dict]:
        obs = state.observe()
        logits = self.logits(state)
        probs = F.softmax(logits, dim=-1)[0].numpy()
        order = np.argsort(-probs)
        out = []
        for pos in order:
            if not obs.mask[int(pos)]:
                continue
            hid = int(self.table.hero_ids[int(pos)])
            i = self.table.hero_ids.index(hid)
            out.append(
                {
                    "hero_id": hid,
                    "hero": self.table.names[i],
                    "role": self._role(i),
                    "prob": float(probs[int(pos)]),
                }
            )
            if k is not None and len(out) >= k:
                break
        return out

    def _role(self, i: int) -> str:
        from ..env.draft import ROLE_NAMES

        return ROLE_NAMES[int(np.argmax(self.table.role_onehot[i]))]
