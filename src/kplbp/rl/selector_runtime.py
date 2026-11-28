"""Serve-time listwise selector (v24/v25 phase specialists).

Wraps an eval-configured v12 :class:`SeqBlendRuntime` plus the plain v9
sequence models, rebuilds the offline selector features for the current draft
state, and reranks the base union candidates (v12 top-5 ∪ v9 top-5) with the
frozen seed-ensemble MLPs.

Known serve skews vs offline training (documented, verified in
``scripts/verify_selector_runtime.py``):

-  the offline relation/ban-relation prior features were z-scored across the
   whole eval set; online we normalise raw scores with the constants frozen in
   the selector checkpoint.  The v12 logits get the same z-scored relation
   boost here (the selector runtime runs with relation alphas = 0 because the
   runtime's native bonus uses raw counter means, a different scale);
-  player form vectors come from the caller (latest as-of-date form); when
   absent they are zeros, costing roughly the v24 no-player ablation margin.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from kplbp.env.draft import ROLE_NAMES, DraftState, HeroTable
from kplbp.rl.policy import DraftPolicy
from kplbp.rl.seq_policy import SeqDraftPolicy
from kplbp.rl.seq_runtime import SeqBlendRuntime

BAN_PHASES = (0, 2)
PICK_PHASES = (1, 3)
CORE_CAPS = ("前排", "开团", "控制", "保护", "爆发", "持续输出", "消耗", "机动")
STRUCT_CAPS = ("开团", "前排", "控制", "保护")
# eval combined() alphas (evaluate_candidate_fusion / evaluate_selector_v2)
REL_ALPHA_PICK = 0.16
BANREL_ALPHA_BAN2 = 0.08
META_ALPHA = 0.40
BLEND_W = (0.9, 0.9, 1.0, 0.6)  # evaluate_oct_holdout.BLEND_W


def zscore_row(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    x = torch.where(mask, logits, torch.zeros_like(logits))
    m = x.mean()
    s = x.std().clamp_min(1e-6)
    return torch.where(mask, (x - m) / s, torch.full_like(x, -1e9))


class _Listwise(torch.nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(d, 32), torch.nn.ReLU(), torch.nn.Dropout(0.15),
            torch.nn.Linear(32, 1),
        )

    def forward(self, x, pad=None):
        s = self.net(x).squeeze(-1)
        return s.masked_fill(pad, -1e9) if pad is not None else s


class _SetAttention(torch.nn.Module):
    """Candidate self-attention ranker (v27 ban head)."""

    def __init__(self, d: int, d_model: int = 48, heads: int = 4, layers: int = 2,
                 dropout: float = 0.2):
        super().__init__()
        self.embed = torch.nn.Sequential(
            torch.nn.Linear(d, d_model), torch.nn.GELU(), torch.nn.Dropout(dropout)
        )
        layer = torch.nn.TransformerEncoderLayer(
            d_model, heads, dim_feedforward=96, dropout=dropout,
            batch_first=True, norm_first=True, activation="gelu",
        )
        self.encoder = torch.nn.TransformerEncoder(layer, layers)
        self.head = torch.nn.Sequential(
            torch.nn.Linear(d_model, 32), torch.nn.GELU(),
            torch.nn.Dropout(dropout), torch.nn.Linear(32, 1),
        )

    def forward(self, x, pad=None):
        h = self.encoder(self.embed(x), src_key_padding_mask=pad)
        s = self.head(h).squeeze(-1)
        return s.masked_fill(pad, -1e9) if pad is not None else s


@dataclass
class SelectorAssist:
    base: SeqBlendRuntime  # eval-configured v12 runtime (priors with eval alphas)
    v9: list[SeqDraftPolicy]  # plain v9 sequence models (no priors)
    table: HeroTable
    selectors: dict[str, list[_Listwise]]  # phase -> seed ensemble
    norms: dict  # {"rel": {mean,std}, "banrel": {...}}
    arch: str = "mlp"  # "mlp" | "attn"
    pool_topk: int = 5  # candidates = union of each base model's top-N
    composition: bool = False  # append the six role-composition columns
    use_player: bool = True  # append the 20 player-pool columns
    capabilities: str | None = None  # None | "raw" | "own" | "own_opp"
    caps: dict | None = None  # hero_id -> {capability: 0/1}
    scarcity: bool = False  # append the three supply-side columns
    role_of: dict | None = None  # hero_id -> role name (matches the offline CSV)
    supply: dict | None = None  # capability -> role -> hero count
    team_style: bool = False  # append the five rolling as-of team-style columns
    style_hist: dict | None = None  # team -> [(date, [hero ids])]
    style_global: dict | None = None  # hero id -> global pick rate
    team_ctx: tuple | None = None  # (blue_team_id, red_team_id, "YYYY-MM-DD")
    _style_cache: dict = field(default_factory=dict, repr=False)
    counter: np.ndarray | None = None
    duo: np.ndarray | None = None
    rel_hero_ids: tuple[int, ...] | None = None
    camp_ban: np.ndarray | None = None  # per table-hero log odds
    camp_pick: np.ndarray | None = None
    player_pool: torch.Tensor | None = None
    form_fn: object | None = None  # callable(team_player_ids, roles) -> (10,7) tensor or None
    _rel_pos: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.counter is not None and self.rel_hero_ids is not None:
            pos = {int(h): i for i, h in enumerate(self.table.hero_ids)}
            self._rel_pos = np.asarray(
                [pos.get(int(h), -1) for h in self.rel_hero_ids], dtype=np.int64
            )

    # ---------- live DraftState path ----------

    @torch.no_grad()
    def topk(self, state: DraftState, k: int = 3) -> dict:
        obs = state.observe()
        mask = torch.as_tensor(obs.mask, dtype=torch.bool)
        logits12 = self.base.logits(state)[0]
        logits9 = self._v9_logits(state).squeeze(0)
        phase = self._phase(state)
        kind = "pick" if str(getattr(state, "current_action", "pick")) == "pick" else "ban"
        side = str(getattr(state, "current_side", "blue"))
        date = self.base.current_date
        return self._rerank(
            logits12, logits9, mask, phase, kind, side, state, date, k
        )

    def _boosted_logits(self, logits12: torch.Tensor, phase: int, kind: str,
                        rel_v: np.ndarray, banrel_v: np.ndarray) -> torch.Tensor:
        """Add the relation prior in the OFFLINE convention (z-scored).

        The offline eval added alpha * dataset-z prior to the v12 blend; the
        runtime's own relation bonus uses raw counter means (different scale),
        so the selector runtime runs with relation alphas = 0 and boosts here.
        """
        boost = torch.zeros_like(logits12)
        if kind == "pick" and phase in PICK_PHASES:
            boost += REL_ALPHA_PICK * torch.as_tensor(rel_v, dtype=torch.float32)
        if kind == "ban" and phase == 2:
            boost += BANREL_ALPHA_BAN2 * torch.as_tensor(banrel_v, dtype=torch.float32)
        import os
        if os.environ.get("SEL_DEBUG"):
            print(f"[boost] phase={phase} kind={kind} "
                  f"absmax={float(boost.abs().max()):.4f} "
                  f"rel_absmax={float(np.abs(rel_v).max()):.4f}", flush=True)
        return logits12 + boost

    def _v9_logits(self, state: DraftState) -> torch.Tensor:
        hf, gf, mask = _state_tensors(state)
        out = None
        for m in self.v9:
            lg, _ = m(*self.base._prefix(state), hf, gf, mask)
            out = lg if out is None else out + lg
        return out / max(len(self.v9), 1)

    def _phase(self, state: DraftState) -> int:
        try:
            return max(0, min(3, int(state._phase_index())))
        except Exception:
            n = len(state.bans("blue")) + len(state.bans("red")) + \
                len(state.picks("blue")) + len(state.picks("red"))
            return min(3, n)

    # ---------- shared feature/rerank core ----------

    def _cap_vec(self, state, side: str, cand: list[int]) -> list[list[float]]:
        """Capability columns per candidate (v31 feature set).

        Mirrors ``evaluate_selector_v31_capabilities.append_capabilities``: the
        eight core capability bits of the candidate, plus -- depending on the
        frozen mode -- the interaction "our team (and/or the opponent) still
        lacks capability k and the candidate provides k".
        """
        mode = self.capabilities or "raw"
        caps = self.caps or {}
        opp_side = "red" if side == "blue" else "blue"
        own_cov = {k: 0.0 for k in STRUCT_CAPS}
        opp_cov = {k: 0.0 for k in STRUCT_CAPS}
        for hid in state.picks(side):
            c = caps.get(int(hid))
            if c:
                for k in STRUCT_CAPS:
                    own_cov[k] = max(own_cov[k], float(c.get(k, 0.0)))
        for hid in state.picks(opp_side):
            c = caps.get(int(hid))
            if c:
                for k in STRUCT_CAPS:
                    opp_cov[k] = max(opp_cov[k], float(c.get(k, 0.0)))
        out = []
        for cand_i in cand:
            hid = int(self.table.hero_ids[int(cand_i)])
            c = caps.get(hid, {})
            row = [float(c.get(k, 0.0)) for k in CORE_CAPS]
            if mode in ("own", "own_opp"):
                row += [(1.0 - own_cov[k]) * float(c.get(k, 0.0)) for k in STRUCT_CAPS]
            if mode == "own_opp":
                row += [(1.0 - opp_cov[k]) * float(c.get(k, 0.0)) for k in STRUCT_CAPS]
            out.append(row)
        return out

    def set_team_context(self, blue_team, red_team, date) -> None:
        """Attach the per-game team identity + date needed by team-style features."""
        self.team_ctx = (int(blue_team), int(red_team), str(date)[:10])
        self._style_cache.clear()

    def _asof_profile(self, team, date: pd.Timestamp, alpha: float = 20.0):
        games = [(d, p) for d, p in (self.style_hist or {}).get(team, []) if d < date][-40:]
        counts: dict = {}
        style = np.zeros(len(CORE_CAPS), dtype=float)
        n = 0
        for _d, picks in games:
            for h in picks:
                counts[h] = counts.get(h, 0) + 1
                n += 1
                bits = (self.caps or {}).get(h, {})
                style += np.asarray([bits.get(k, 0.0) for k in CORE_CAPS], dtype=float)
        denom = n + alpha
        rate = (self.style_global or {})
        pref = {h: (c + alpha * rate.get(h, 0.0)) / denom for h, c in counts.items()}
        return pref, alpha / denom, (style / n if n else style)

    def _team_style_vec(self, side: str, cand: list[int]) -> list[list[float]]:
        """Five rolling as-of team-style columns (v35 feature set)."""
        if self.team_ctx is None:
            return [[0.0] * 5 for _ in cand]
        blue_team, red_team, date_str = self.team_ctx
        own_team, opp_team = (blue_team, red_team) if side == "blue" else (red_team, blue_team)
        key = (str(own_team), str(opp_team), date_str)
        if key not in self._style_cache:
            date = pd.Timestamp(date_str)
            self._style_cache[key] = (self._asof_profile(own_team, date),
                                      self._asof_profile(opp_team, date))
        (own_pref, own_def, own_style), (opp_pref, opp_def, opp_style) = self._style_cache[key]
        out = []
        for cand_i in cand:
            hid = int(self.table.hero_ids[int(cand_i)])
            caps = self.caps or {}
            vec = np.asarray([float(caps.get(hid, {}).get(k, 0.0)) for k in CORE_CAPS])
            nrm = float(np.linalg.norm(vec))
            if nrm > 0:
                vec = vec / nrm
            out.append([
                float(own_pref.get(hid, own_def)),
                float(opp_pref.get(hid, opp_def)),
                float(opp_pref.get(hid, opp_def) - own_pref.get(hid, own_def)),
                float(np.dot(vec, own_style)),
                float(np.dot(vec, opp_style)),
            ])
        return out

    def _scarcity_vec(self, state, side: str, cand: list[int]) -> list[list[float]]:
        """Three supply-side columns per candidate (v34 feature set).

        Mirrors ``evaluate_selector_v34_scarcity.append_scarcity``: how many
        heroes can still do this job inside the candidate's role, and whether
        the candidate fills a capability gap we (or the opponent) still have.
        """
        caps = self.caps or {}
        role_of = self.role_of or {}
        supply = self.supply or {}
        opp_side = "red" if side == "blue" else "blue"
        own_cov: set[str] = set()
        opp_cov: set[str] = set()
        for hid, cov in ((h, own_cov) for h in state.picks(side)):
            bits = caps.get(int(hid))
            if bits:
                cov |= {d for d in CORE_CAPS if bits.get(d, 0.0) >= 0.5}
        for hid, cov in ((h, opp_cov) for h in state.picks(opp_side)):
            bits = caps.get(int(hid))
            if bits:
                cov |= {d for d in CORE_CAPS if bits.get(d, 0.0) >= 0.5}
        out = []
        for cand_i in cand:
            hid = int(self.table.hero_ids[int(cand_i)])
            bits = caps.get(hid, {})
            role = role_of.get(hid, "")
            have = [d for d in CORE_CAPS if bits.get(d, 0.0) >= 0.5]
            if not have:
                out.append([0.0, 0.0, 0.0])
                continue
            inv = [1.0 / max(supply.get(d, {}).get(role, 1), 1) for d in have]
            scarcity = float(np.mean(inv))
            own_gap = [scarcity for d in have if d not in own_cov]
            opp_gap = [scarcity for d in have if d not in opp_cov]
            out.append([scarcity, max(own_gap) if own_gap else 0.0,
                        max(opp_gap) if opp_gap else 0.0])
        return out

    def _composition_vec(self, state, side: str, cand: list[int]) -> list[list[float]]:
        """Six role-composition columns per candidate (v28 feature set).

        Mirrors ``evaluate_selector_v28.append_composition``: count both teams'
        picks per role from the draft prefix, then per candidate expose whether
        our team / the opponent still lacks that role, how many they already
        have, whether we have pick slots left, and the denial value against the
        hero's meta pick rate.
        """
        role_one = torch.as_tensor(self.table.role_onehot, dtype=torch.float32)
        role_of = role_one.argmax(dim=1).tolist()
        pos = {int(h): i for i, h in enumerate(self.table.hero_ids)}
        opp_side = "red" if side == "blue" else "blue"
        own_counts = np.zeros(role_one.shape[1], dtype=np.float64)
        opp_counts = np.zeros(role_one.shape[1], dtype=np.float64)
        for hid in state.picks(side):
            i = pos.get(int(hid))
            if i is not None:
                own_counts[role_of[i]] += 1
        for hid in state.picks(opp_side):
            i = pos.get(int(hid))
            if i is not None:
                opp_counts[role_of[i]] += 1
        own_done = float(own_counts.sum())
        out = []
        for c in cand:
            role = role_of[int(c)]
            own_c, opp_c = float(own_counts[role]), float(opp_counts[role])
            own_missing = 1.0 if own_c == 0 else 0.0
            opp_missing = 1.0 if opp_c == 0 else 0.0
            out.append([
                own_missing,
                opp_missing,
                own_c / 3.0,
                opp_c / 3.0,
                own_missing * float(own_done < 5.0),
                opp_missing * float(self.table.meta_pick_rate[int(c)]),
            ])
        return out

    def _rerank(self, logits12, logits9, mask, phase, kind, side, state, date, k):
        pool_name = "ban" if phase in BAN_PHASES else "pick"
        models = self.selectors.get(pool_name)
        meta_v = self._meta_vec(state, date, phase)
        rel_v = self._rel_vec(state, phase, kind, side)
        banrel_v = self._banrel_vec(state, phase, kind, side)
        logits12 = self._boosted_logits(logits12, phase, kind, rel_v, banrel_v)
        self.last_logits12 = logits12
        base_probs = torch.softmax(torch.where(mask, logits12, torch.full_like(logits12, -1e9)), dim=-1)
        if models is None:
            return {"base": self._format(base_probs, mask, k), "selector": None, "phase": phase}

        za = zscore_row(logits12, mask)
        zb = zscore_row(logits9, mask)
        order_a = logits12.argsort(dim=-1, descending=True)
        order_b = logits9.argsort(dim=-1, descending=True)
        H = logits12.shape[-1]
        rank_a = torch.empty_like(order_a)
        rank_b = torch.empty_like(order_b)
        rank_a.scatter_(0, order_a, torch.arange(H))
        rank_b.scatter_(0, order_b, torch.arange(H))

        cand = sorted(set(order_a[: self.pool_topk].tolist()) |
                      set(order_b[: self.pool_topk].tolist()))

        ph_oh = [1.0 if phase == j else 0.0 for j in range(4)]
        side_idx = 0 if side == "blue" else 1
        side_oh = [1.0 if side_idx == j else 0.0 for j in range(2)]
        pick = 1.0 if kind == "pick" else 0.0
        player = self._player_vec(state, side) if self.use_player else None
        comp = self._composition_vec(state, side, cand) if self.composition else None
        caps = self._cap_vec(state, side, cand) if self.capabilities else None
        scarcity = self._scarcity_vec(state, side, cand) if self.scarcity else None
        style = self._team_style_vec(side, cand) if self.team_style else None

        feats = []
        for j, c in enumerate(cand):
            row = [
                float(za[c]), float(zb[c]),
                1.0 / (float(rank_a[c]) + 1.0), 1.0 / (float(rank_b[c]) + 1.0),
                float(meta_v[c]), float(rel_v[c]), float(banrel_v[c]),
                float(self.camp_ban[c]) if self.camp_ban is not None else 0.0,
                float(self.camp_pick[c]) if self.camp_pick is not None else 0.0,
                *[float(x) for x in self.table.role_onehot[c]],
                float(self.table.meta_pick_rate[c]), float(self.table.meta_ban_rate[c]),
                *ph_oh, *side_oh, pick,
            ]
            if player is not None:
                row.extend(player[c] if c in player else [0.0] * 20)
            if comp is not None:
                row.extend(comp[j])
            if caps is not None:
                row.extend(caps[j])
            if scarcity is not None:
                row.extend(scarcity[j])
            if style is not None:
                row.extend(style[j])
            feats.append(row)
        x = torch.tensor(feats, dtype=torch.float32)
        self.last_features = x.detach().clone()
        self.last_cand = list(cand)
        with torch.no_grad():
            if self.arch == "attn":
                score = torch.stack([m(x.unsqueeze(0))[0] for m in models]).mean(0)
            else:
                score = torch.stack([m(x) for m in models]).mean(0)
        order = score.argsort(descending=True)
        sel = []
        for j in order[:k]:
            c = cand[int(j)]
            hid = int(self.table.hero_ids[c])
            i = self.table.hero_ids.index(hid)
            sel.append({
                "hero_id": hid, "hero": self.table.names[i],
                "role": ROLE_NAMES[int(torch.as_tensor(self.table.role_onehot[c]).argmax())],
                "score": float(score[int(j)]),
                "base_prob": float(base_probs[c]),
            })
        return {
            "base": self._format(base_probs, mask, k),
            "selector": sel, "phase": phase, "pool": pool_name,
        }

    def _format(self, probs: torch.Tensor, mask: torch.Tensor, k: int) -> list[dict]:
        order = torch.argsort(-torch.where(mask, probs, torch.zeros_like(probs)))
        out = []
        for pos in order[:k]:
            hid = int(self.table.hero_ids[int(pos)])
            i = self.table.hero_ids.index(hid)
            out.append({
                "hero_id": hid, "hero": self.table.names[i],
                "role": ROLE_NAMES[int(torch.as_tensor(self.table.role_onehot[int(pos)]).argmax())],
                "prob": float(probs[int(pos)]),
            })
        return out

    @torch.no_grad()
    def pool_membership(self, state: DraftState, expert_pos: int, k: int = 15,
                        temps: tuple[float, ...] = (1.0, 1.25), draws: int = 32,
                        min_hits: int = 2, use_priors: bool = True) -> dict:
        """Is the expert action inside the wide candidate pool (top-k union +
        per-step temperature sampling + prior top-5s)?  The acceptance metric
        for the pool.
        """
        obs = state.observe()
        mask = torch.as_tensor(obs.mask, dtype=torch.bool)
        logits12 = self.base.logits(state)[0]
        logits9 = self._v9_logits(state).squeeze(0)
        pool = set(logits12.argsort(descending=True)[:k].tolist())
        pool |= set(logits9.argsort(descending=True)[:k].tolist())
        gen = torch.Generator().manual_seed(777)
        for logits in (logits12, logits9):
            x = torch.where(mask, logits, torch.full_like(logits, -1e9))
            for t in temps:
                probs = torch.softmax(x / t, dim=-1)
                d = torch.multinomial(probs, draws, replacement=True, generator=gen)
                hits: dict[int, int] = {}
                for h in d.tolist():
                    hits[h] = hits.get(h, 0) + 1
                pool |= {h for h, c in hits.items() if c >= min_hits}
        if use_priors:
            phase = self._phase(state)
            kind = "pick" if str(getattr(state, "current_action", "pick")) == "pick" else "ban"
            side = str(getattr(state, "current_side", "blue"))
            meta_v = self._meta_vec(state, self.base.current_date, phase)
            rel_v = self._rel_vec(state, phase, kind, side)
            banrel_v = self._banrel_vec(state, phase, kind, side)
            for vec, only in ((meta_v, (1, 2, 3)), (rel_v, (1, 3)), (banrel_v, (2,))):
                if phase in only:
                    pool |= set(np.asarray(vec).argsort()[-5:].tolist())
            if self.camp_ban is not None and phase in BAN_PHASES:
                pool |= set(np.asarray(self.camp_ban).argsort()[-5:].tolist())
            if self.camp_pick is not None and phase in PICK_PHASES:
                pool |= set(np.asarray(self.camp_pick).argsort()[-5:].tolist())
        return {
            "in_pool": int(expert_pos) in pool,
            "pool_size": len(pool),
            "expert_pos": int(expert_pos),
        }

    # ---------- prior feature vectors ----------

    def _meta_vec(self, state, date, phase) -> np.ndarray:
        if phase == 0 or self.base.meta_prior_matrix is None or not date:
            return np.zeros(len(self.table.hero_ids), dtype=np.float64)
        bonus = self.base._meta_bonus(state)
        if bonus is None:
            return np.zeros(len(self.table.hero_ids), dtype=np.float64)
        return (bonus[0] / META_ALPHA).numpy().astype(np.float64)

    def _rel_pos_of(self, table_positions: list[int]) -> list[int]:
        return [int(self._rel_pos[i]) for i in table_positions if 0 <= int(self._rel_pos[i]) < self._rel_pos.size]

    def _raw_rel(self, state, kind: str, side: str) -> np.ndarray | None:
        if self.counter is None or self._rel_pos is None:
            return None
        opp = "red" if side == "blue" else "blue"

        def pos_of(h):
            p = self.base._hero_pos.get(int(h)) if hasattr(self.base, "_hero_pos") else None
            return p

        def rel_of(table_positions):
            out = []
            for p in table_positions:
                if p is not None and 0 <= int(self._rel_pos[p]) < self._rel_pos.size:
                    out.append(int(self._rel_pos[p]))
            return out

        own = rel_of([pos_of(h) for h in state.picks(side)])
        enemy = rel_of([pos_of(h) for h in state.picks(opp)])
        r = self.counter.shape[0]
        score = np.zeros(r, dtype=np.float64)
        if kind == "pick":
            if enemy:
                score += self.counter[:, enemy].mean(axis=1)
            if own and self.duo is not None:
                score += 0.5 * self.duo[:, own].mean(axis=1)
        else:
            if own:
                score += self.counter[:, own].mean(axis=1)
            if enemy and self.duo is not None:
                score += 1.0 * self.duo[:, enemy].mean(axis=1)
        return score

    def _to_table_vec(self, raw: np.ndarray | None, nrm: dict) -> np.ndarray:
        vec = np.zeros(len(self.table.hero_ids), dtype=np.float64)
        if raw is None or self._rel_pos is None:
            return vec
        valid = self._rel_pos >= 0
        z = (raw - nrm["mean"]) / nrm["std"]
        vec[valid] = z[self._rel_pos[valid]]  # offline features were unclipped
        return vec

    def _rel_vec(self, state, phase, kind, side) -> np.ndarray:
        # on non-pick phases the offline feature degenerates to the z of a raw 0
        if phase not in PICK_PHASES or kind != "pick":
            raw = np.zeros(self.counter.shape[0]) if self.counter is not None else None
        else:
            raw = self._raw_rel(state, kind, side)
        return self._to_table_vec(raw, self.norms["rel"])

    def _banrel_vec(self, state, phase, kind, side) -> np.ndarray:
        if phase != 2 or kind != "ban":
            raw = np.zeros(self.counter.shape[0]) if self.counter is not None else None
        else:
            raw = self._raw_rel(state, kind, side)
        return self._to_table_vec(raw, self.norms["banrel"])

    # ---------- player features (v24 player_features at state level) ----------

    def _player_vec(self, state, side) -> dict[int, list[float]] | None:
        if self.player_pool is None or not hasattr(self.base, "blue_ids"):
            return None
        own_ids = self.base.blue_ids if side == "blue" else self.base.red_ids
        opp_ids = self.base.red_ids if side == "blue" else self.base.blue_ids
        if own_ids is None or opp_ids is None:
            return None
        own_roles = self.base.blue_roles if side == "blue" else self.base.red_roles
        opp_roles = self.base.red_roles if side == "blue" else self.base.blue_roles
        form = self.form_fn(own_ids, opp_ids) if self.form_fn is not None else None
        own = self.player_pool[own_ids.clamp(min=0)]
        opp = self.player_pool[opp_ids.clamp(min=0)]
        top_own = own.argsort(dim=1, descending=True)[:, :3]
        top_opp = opp.argsort(dim=1, descending=True)[:, :3]
        own_role_names = [POS_ROLE_SAFE.get(int(r), "") for r in own_roles.tolist()]
        opp_role_names = [POS_ROLE_SAFE.get(int(r), "") for r in opp_roles.tolist()]

        def form_stats(frows):
            if frows is None:
                return 0.0, 0.0, 0.0, 0.0
            f = np.asarray(frows)
            return (float(f[:, 0].mean()), float(f[:, 1].mean()),
                    float(f[:, 4].mean()), float(f[:, 5].mean()))

        fw_o, fk_o, fe_o, fd_o = form_stats(form[0] if form else None)
        fw_p, fk_p, fe_p, fd_p = form_stats(form[1] if form else None)

        out: dict[int, list[float]] = {}
        H = self.player_pool.shape[1]
        for c in range(H):
            hero_role = ROLE_NAMES[int(torch.as_tensor(self.table.role_onehot[c]).argmax())]
            out[c] = [
                float(own[:, c].mean()), float(own[:, c].max()), float(own[:, c].min()),
                float((top_own[:, 0] == c).sum()), float((top_own == c).any(dim=1).sum()),
                float(sum(1 for r in own_role_names if r == hero_role)),
                fw_o, fk_o, fe_o, fd_o,
                float(opp[:, c].mean()), float(opp[:, c].max()), float(opp[:, c].min()),
                float((top_opp[:, 0] == c).sum()), float((top_opp == c).any(dim=1).sum()),
                float(sum(1 for r in opp_role_names if r == hero_role)),
                fw_p, fk_p, fe_p, fd_p,
            ]
        return out


POS_ROLE_SAFE: dict[int, str] = {2: "中路", 4: "游走", 5: "打野", 6: "对抗路", 7: "发育路"}


def load_capability_table(path: Path) -> dict[int, dict[str, float]]:
    """Read ``data/kb/hero_capabilities_133.csv`` into hero_id -> capability bits."""
    import csv

    out: dict[int, dict[str, float]] = {}
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                hid = int(float(row["hero_id"]))
            except (KeyError, TypeError, ValueError):
                continue
            out[hid] = {k: float(row.get(k) or 0.0) for k in CORE_CAPS}
    return out


def load_role_table(path: Path) -> dict[int, str]:
    """Read ``data/kb/hero_roles_133.csv`` into hero_id -> train_role."""
    import csv

    out: dict[int, str] = {}
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                out[int(float(row["hero_id"]))] = str(row.get("train_role") or "")
            except (KeyError, TypeError, ValueError):
                continue
    return out


def build_capability_supply(caps: dict[int, dict[str, float]],
                            role_of: dict[int, str]) -> dict[str, dict[str, int]]:
    """capability -> role -> number of heroes that provide it (v34 scarcity)."""
    supply: dict[str, dict[str, int]] = {d: {} for d in CORE_CAPS}
    for hid, bits in caps.items():
        role = role_of.get(hid)
        if role is None:
            continue
        for d in CORE_CAPS:
            if bits.get(d, 0.0) >= 0.5:
                supply[d][role] = supply[d].get(role, 0) + 1
    return supply


def load_team_style_history(path: Path):
    """team -> [(date, [hero ids])] plus the global hero pick rate (v35 features)."""
    games = pd.read_parquet(path)
    hist: dict = {}
    counts: dict = {}
    total = 0
    for _, r in games.sort_values(["date", "game_no"]).iterrows():
        date = pd.Timestamp(r["date"])
        for team_col, pick_col in (("blue_team_id", "picks_blue"),
                                   ("red_team_id", "picks_red")):
            picks = r[pick_col]
            if picks is None or isinstance(picks, float):
                continue
            picks = [int(x) for x in picks]
            if not picks:
                continue
            hist.setdefault(int(r[team_col]), []).append((date, picks))
            for h in picks:
                counts[h] = counts.get(h, 0) + 1
            total += len(picks)
    rate = {h: c / max(total, 1) for h, c in counts.items()}
    return hist, rate


def load_selector_assist(
    base: SeqBlendRuntime,
    v9_paths: list[Path],
    selector_path: Path,
    counter: np.ndarray | None,
    duo: np.ndarray | None,
    rel_hero_ids: tuple[int, ...] | None,
    ranked_meta_path: Path | None = None,
    form_fn: object | None = None,
) -> SelectorAssist:
    blob = torch.load(selector_path, map_location="cpu", weights_only=False)
    selectors: dict[str, list[_Listwise]] = {}
    d = int(blob["input_dim"])
    arch = str(blob.get("arch", "mlp"))
    pool_topk = int(blob.get("pool_topk", 5))
    composition = bool(blob.get("composition", False))
    use_player = bool(blob.get("use_player", True))
    capabilities = blob.get("capabilities")
    caps = None
    if capabilities:
        caps = load_capability_table(Path(blob.get("caps_path",
                                                    "data/kb/hero_capabilities_133.csv")))
    scarcity = bool(blob.get("scarcity", False))
    role_of = supply = None
    if scarcity:
        if caps is None:
            caps = load_capability_table(Path(blob.get("caps_path",
                                                        "data/kb/hero_capabilities_133.csv")))
        role_of = load_role_table(Path(blob.get("roles_path", "data/kb/hero_roles_133.csv")))
        supply = build_capability_supply(caps, role_of)
    team_style = bool(blob.get("team_style", False))
    style_hist = style_global = None
    if team_style:
        style_hist, style_global = load_team_style_history(
            Path(blob.get("games_path", "data/processed/games.parquet")))
    phase = blob["phase"]
    selectors[phase] = []
    for sd in blob["state_dicts"]:
        m = _SetAttention(d) if arch == "attn" else _Listwise(d)
        m.load_state_dict(sd)
        m.eval()
        selectors[phase].append(m)
    camp_ban = camp_pick = None
    if ranked_meta_path is not None and Path(ranked_meta_path).exists():
        ranked = np.load(ranked_meta_path)
        pos = {int(h): i for i, h in enumerate(ranked["hero_ids"])}
        camp_ban = np.full(len(base.table.hero_ids), -3.0)
        camp_pick = np.full(len(base.table.hero_ids), -3.0)
        for i, h in enumerate(base.table.hero_ids):
            j = pos.get(int(h))
            if j is not None:
                camp_ban[i] = float(ranked["ban_log_odds"][j])
                camp_pick[i] = float(ranked["pick_log_odds"][j])
    return SelectorAssist(
        base=base,
        v9=[SeqDraftPolicy.load(p) for p in v9_paths],
        table=base.table,
        selectors=selectors,
        norms=blob["norms"],
        arch=arch,
        pool_topk=pool_topk,
        composition=composition,
        use_player=use_player,
        capabilities=capabilities,
        caps=caps,
        scarcity=scarcity,
        role_of=role_of,
        supply=supply,
        team_style=team_style,
        style_hist=style_hist,
        style_global=style_global,
        counter=counter,
        duo=duo,
        rel_hero_ids=rel_hero_ids,
        camp_ban=camp_ban,
        camp_pick=camp_pick,
        player_pool=base.player_pool,
        form_fn=form_fn,
    )


def _state_tensors(state: DraftState):
    from kplbp.rl.policy import DraftPolicy as _DP

    obs = state.observe()
    hf, gf, mask = _DP._to_tensors([obs])
    return hf, gf, mask
