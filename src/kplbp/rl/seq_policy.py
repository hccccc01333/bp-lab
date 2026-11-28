"""Sequence-conditioned hero policy for BC experiments.

A small Transformer encodes the previous draft actions (hero + kind + side +
step); the current state's hero features are scored with that context.  This
adds pick-order information that the set-based MLP cannot see.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.distributions import Categorical

from ..env.draft import N_GLOBAL_FEATURES, N_HERO_FEATURES


@dataclass
class SeqPolicyConfig:
    n_heroes: int
    n_hero_features: int = N_HERO_FEATURES
    n_global_features: int = N_GLOBAL_FEATURES
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.1
    max_steps: int = 20
    n_teams: int = 0
    n_players: int = 0
    n_lineup_features: int = 0
    n_lineup_form_features: int = 0
    n_time_features: int = 0
    n_dynamic_hero_features: int = 0
    n_patches: int = 0
    n_patch_desc_features: int = 0
    n_meta_features: int = 0
    n_affinity_features: int = 0
    use_affinity_bias: bool = False
    use_q_head: bool = False


class SeqDraftPolicy(nn.Module):
    def __init__(self, config: SeqPolicyConfig):
        super().__init__()
        self.config = config
        c = config
        self.hero_embedding = nn.Embedding(c.n_heroes, c.d_model)
        self.kind_embedding = nn.Embedding(2, c.d_model)
        self.side_embedding = nn.Embedding(2, c.d_model)
        self.step_embedding = nn.Embedding(c.max_steps, c.d_model)
        self.start_token = nn.Parameter(torch.zeros(1, 1, c.d_model))
        self.team_embedding = nn.Embedding(c.n_teams, c.d_model) if c.n_teams > 0 else None
        self.player_embedding = nn.Embedding(c.n_players, c.d_model, padding_idx=0) if c.n_players > 0 else None
        self.role_embedding = nn.Embedding(6, c.d_model) if c.n_players > 0 else None
        self.lineup_segment = nn.Embedding(2, c.d_model) if c.n_players > 0 else None
        self.pool_proj = nn.Linear(c.n_lineup_features, c.d_model) if c.n_players > 0 else None
        self.form_proj = nn.Linear(c.n_lineup_form_features, c.d_model) if c.n_lineup_form_features > 0 else None
        self.time_encoder = nn.Linear(c.n_time_features, c.d_model) if c.n_time_features > 0 else None
        if c.n_patches > 0:
            self.patch_embedding = nn.Embedding(c.n_patches, c.d_model, padding_idx=0)
            self.patch_film = nn.Linear(c.d_model, 2 * c.d_model)
            nn.init.zeros_(self.patch_film.weight)
            nn.init.zeros_(self.patch_film.bias)
        else:
            self.patch_embedding = None
            self.patch_film = None
        if c.n_patch_desc_features > 0:
            self.patch_desc_film = nn.Linear(c.n_patch_desc_features, 2 * c.d_model)
            nn.init.zeros_(self.patch_desc_film.weight)
            nn.init.zeros_(self.patch_desc_film.bias)
        else:
            self.patch_desc_film = None
        if c.n_meta_features > 0:
            self.meta_film = nn.Linear(c.n_meta_features, 2 * c.d_model)
            nn.init.zeros_(self.meta_film.weight)
            nn.init.zeros_(self.meta_film.bias)
        else:
            self.meta_film = None
        if c.use_affinity_bias:
            self.affinity_bias = nn.Linear(2, 1)
            nn.init.zeros_(self.affinity_bias.weight)
            nn.init.zeros_(self.affinity_bias.bias)
        else:
            self.affinity_bias = None
        layer = nn.TransformerEncoderLayer(
            d_model=c.d_model,
            nhead=c.n_heads,
            dim_feedforward=2 * c.d_model,
            dropout=c.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=c.n_layers)
        if c.n_players > 0:
            lineup_layer = nn.TransformerEncoderLayer(
                d_model=c.d_model,
                nhead=c.n_heads,
                dim_feedforward=2 * c.d_model,
                dropout=c.dropout,
                batch_first=True,
                norm_first=True,
            )
            self.lineup_encoder = nn.TransformerEncoder(lineup_layer, num_layers=1)
            self.lineup_attn = nn.MultiheadAttention(
                c.d_model, c.n_heads, dropout=c.dropout, batch_first=True
            )
            self.lineup_norm = nn.LayerNorm(c.d_model)
        else:
            self.lineup_encoder = None
            self.lineup_attn = None
            self.lineup_norm = None
        self.global_encoder = nn.Sequential(
            nn.Linear(c.n_global_features, c.d_model),
            nn.ReLU(),
            nn.Linear(c.d_model, c.d_model),
        )
        self.score_head = nn.Sequential(
            nn.Linear(
                2 * c.d_model + c.n_hero_features + c.d_model + c.n_dynamic_hero_features + c.n_affinity_features,
                c.d_model,
            ),
            nn.ReLU(),
            nn.Linear(c.d_model, 1),
        )
        self.q_head = (
            nn.Sequential(
                nn.Linear(
                    2 * c.d_model + c.n_hero_features + c.d_model + c.n_dynamic_hero_features + c.n_affinity_features,
                    c.d_model,
                ),
                nn.ReLU(),
                nn.Linear(c.d_model, 1),
            )
            if c.use_q_head
            else None
        )
        self.value_head = nn.Sequential(
            nn.Linear(2 * c.d_model, c.d_model),
            nn.ReLU(),
            nn.Linear(c.d_model, 1),
        )
        nn.init.orthogonal_(self.score_head[-1].weight, gain=1.0)
        nn.init.zeros_(self.score_head[-1].bias)
        if self.q_head is not None:
            nn.init.orthogonal_(self.q_head[-1].weight, gain=1.0)
            nn.init.zeros_(self.q_head[-1].bias)

    def forward(
        self,
        prefix_heroes: torch.Tensor,  # (B, T) int, -1 padded
        prefix_kind: torch.Tensor,  # (B, T) 0=ban 1=pick
        prefix_side: torch.Tensor,  # (B, T) 0=blue 1=red
        seq_len: torch.Tensor,  # (B,) 0..T
        hero_features: torch.Tensor,  # (B, H, F)
        global_features: torch.Tensor,  # (B, G)
        mask: torch.Tensor,  # (B, H) bool
        team_id: torch.Tensor | None = None,
        opp_team_id: torch.Tensor | None = None,
        lineup_ids: torch.Tensor | None = None,  # (B, 10) own5 + opp5, -1 padded
        lineup_roles: torch.Tensor | None = None,  # (B, 10) 0..5
        lineup_pool: torch.Tensor | None = None,  # (B, 10, P)
        lineup_form: torch.Tensor | None = None,  # (B, 10, F)
        time_features: torch.Tensor | None = None,  # (B, Tf)
        dynamic_hero_features: torch.Tensor | None = None,  # (B, H, D)
        patch_id: torch.Tensor | None = None,  # (B,)
        patch_descriptor: torch.Tensor | None = None,  # (B, Dp)
        meta_features: torch.Tensor | None = None,  # (B, Dm)
        return_q: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        b, t = prefix_heroes.shape
        h = hero_features.shape[1]
        positions = torch.arange(t, device=prefix_heroes.device).unsqueeze(0)
        action_tokens = (
            self.hero_embedding(prefix_heroes.clamp(min=0))
            + self.kind_embedding(prefix_kind.clamp(0, 1))
            + self.side_embedding(prefix_side.clamp(0, 1))
            + self.step_embedding(positions).expand(b, -1, -1)
        )
        tokens = torch.cat([self.start_token.expand(b, -1, -1), action_tokens], dim=1)
        positions_full = torch.arange(t + 1, device=prefix_heroes.device).unsqueeze(0)
        pad = positions_full > seq_len.unsqueeze(1)
        encoded = self.encoder(tokens, src_key_padding_mask=pad)
        ctx = encoded[torch.arange(b, device=prefix_heroes.device), seq_len.clamp(0, t)]
        g = self.global_encoder(global_features)
        if self.team_embedding is not None and team_id is not None:
            g = g + self.team_embedding(team_id.clamp(min=0))
            if opp_team_id is not None:
                g = g + self.team_embedding(opp_team_id.clamp(min=0))
        if self.time_encoder is not None and time_features is not None:
            g = g + self.time_encoder(time_features)
        if self.patch_embedding is not None and patch_id is not None:
            pe = self.patch_embedding(patch_id)
            gamma, beta = self.patch_film(pe).chunk(2, dim=-1)
            g = g * (1.0 + torch.tanh(gamma)) + beta
        if self.patch_desc_film is not None and patch_descriptor is not None:
            gamma, beta = self.patch_desc_film(patch_descriptor.to(g.dtype)).chunk(2, dim=-1)
            g = g * (1.0 + torch.tanh(gamma)) + beta
        if self.meta_film is not None and meta_features is not None:
            gamma, beta = self.meta_film(meta_features.to(g.dtype)).chunk(2, dim=-1)
            g = g * (1.0 + torch.tanh(gamma)) + beta
        ctx = g + ctx
        if (
            self.player_embedding is not None
            and lineup_ids is not None
            and lineup_pool is not None
        ):
            pad = lineup_ids < 0
            ids = lineup_ids.clamp(min=0)
            roles = lineup_roles.clamp(0, 5) if lineup_roles is not None else torch.zeros_like(ids)
            p = (
                self.player_embedding(ids)
                + self.role_embedding(roles)
                + self.pool_proj(lineup_pool)
            )
            if self.form_proj is not None and lineup_form is not None:
                p = p + self.form_proj(lineup_form)
            seg = torch.arange(ids.shape[1], device=ids.device) // 5
            p = p + self.lineup_segment(seg.clamp(0, 1)).unsqueeze(0)
            # Avoid an all-padding row (would produce NaNs in attention).
            pad = pad.clone()
            all_pad = pad.all(dim=1)
            if all_pad.any():
                pad[all_pad, 0] = False
            enc = self.lineup_encoder(p, src_key_padding_mask=pad)
            attn, _ = self.lineup_attn(
                ctx.unsqueeze(1), enc, enc, key_padding_mask=pad, need_weights=False
            )
            lineup_ctx = attn.squeeze(1)
            ctx = self.lineup_norm(ctx + lineup_ctx)
            g = g + lineup_ctx
        hero_emb = self.hero_embedding.weight.unsqueeze(0).expand(b, -1, -1)
        parts = [
            hero_emb,
            hero_features,
        ]
        if self.config.n_dynamic_hero_features > 0:
            if dynamic_hero_features is None:
                dyn = torch.zeros(
                    (b, h, self.config.n_dynamic_hero_features),
                    device=hero_features.device,
                    dtype=hero_features.dtype,
                )
            else:
                dyn = dynamic_hero_features.to(dtype=hero_features.dtype)
            parts.append(dyn)
        aff = None
        if self.config.n_affinity_features > 0 or self.affinity_bias is not None:
            if lineup_pool is not None and lineup_pool.shape[1] >= 10:
                own = lineup_pool[:, :5, :].mean(dim=1)
                opp = lineup_pool[:, 5:10, :].mean(dim=1)
                aff = torch.stack([own, opp], dim=-1)
            else:
                aff = torch.zeros(
                    (b, h, 2),
                    device=hero_features.device,
                    dtype=hero_features.dtype,
                )
        if self.config.n_affinity_features > 0:
            parts.append(aff)
        parts.extend(
            [
                ctx.unsqueeze(1).expand(-1, h, -1),
                g.unsqueeze(1).expand(-1, h, -1),
            ]
        )
        cand = torch.cat(parts, dim=-1)
        logits = self.score_head(cand).squeeze(-1)
        if self.affinity_bias is not None and aff is not None:
            logits = logits + self.affinity_bias(aff).squeeze(-1)
        logits = logits.masked_fill(~mask, -1e9)
        value = self.value_head(torch.cat([ctx, g], dim=-1)).squeeze(-1)
        if return_q:
            if self.q_head is None:
                raise RuntimeError("return_q=True but model has no q_head")
            q_logits = self.q_head(cand).squeeze(-1)
            q_logits = q_logits.masked_fill(~mask, -1e9)
            return logits, value, q_logits
        return logits, value

    @torch.no_grad()
    def act(
        self,
        prefix_heroes: torch.Tensor,
        prefix_kind: torch.Tensor,
        prefix_side: torch.Tensor,
        seq_len: torch.Tensor,
        hero_features: torch.Tensor,
        global_features: torch.Tensor,
        mask: torch.Tensor,
        deterministic: bool = False,
        team_id: torch.Tensor | None = None,
        opp_team_id: torch.Tensor | None = None,
        lineup_ids: torch.Tensor | None = None,
        lineup_roles: torch.Tensor | None = None,
        lineup_pool: torch.Tensor | None = None,
        lineup_form: torch.Tensor | None = None,
        time_features: torch.Tensor | None = None,
        dynamic_hero_features: torch.Tensor | None = None,
        patch_id: torch.Tensor | None = None,
        patch_descriptor: torch.Tensor | None = None,
        meta_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(
            prefix_heroes, prefix_kind, prefix_side, seq_len,
            hero_features, global_features, mask, team_id, opp_team_id,
            lineup_ids, lineup_roles, lineup_pool, lineup_form, time_features,
            dynamic_hero_features, patch_id, patch_descriptor, meta_features,
        )
        dist = Categorical(logits=logits)
        action = logits.argmax(-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), value, dist.entropy()

    def save(self, path: Path) -> None:
        torch.save({"config": asdict(self.config), "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path: Path, map_location: str | torch.device = "cpu") -> "SeqDraftPolicy":
        payload = torch.load(path, map_location=map_location, weights_only=True)
        policy = cls(SeqPolicyConfig(**payload["config"]))
        policy.load_state_dict(payload["state_dict"])
        policy.eval()
        return policy
