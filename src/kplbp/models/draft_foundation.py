"""v41 B0: base policies for the draft-foundation capacity gate.

Two arms share one input interface (``train_bc_seq.batch``) and one BC label
source; they differ only in what the pre-registration calls *capacity*:

* ``small``  -- structural clone of the deployed ``SeqDraftPolicy``
  (d_model 64 / 2 layers / last-token pooling).
* ``large``  -- ~30M parameters: deeper, wider, and hierarchical attention
  pooling over the encoded action prefix.

No player features are used in this round (2026-11 player-feature degeneracy,
see docs/FINAL_WRAPUP.md).  The rule engine still supplies legality; the
model only scores heroes inside ``mask``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

from ..env.draft import N_GLOBAL_FEATURES


@dataclass
class FoundationConfig:
    n_heroes: int
    n_hero_features: int = 15
    n_global_features: int = N_GLOBAL_FEATURES
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    dim_feedforward: int = 128
    dropout: float = 0.1
    max_steps: int = 20
    hierarchical_pool: bool = False
    n_slots: int = 4
    slot_dim: int = 128
    slot_layers: int = 2
    n_time_features: int = 3
    n_patch_desc_features: int = 0


def small_config(n_heroes: int, n_patch_desc_features: int = 0) -> FoundationConfig:
    """v9/v12-scale base: d_model 64, 2 layers, last-token pooling."""
    return FoundationConfig(
        n_heroes=n_heroes,
        d_model=64,
        n_heads=4,
        n_layers=2,
        dim_feedforward=128,
        dropout=0.1,
        hierarchical_pool=False,
        n_patch_desc_features=n_patch_desc_features,
    )


def large_config(n_heroes: int, n_patch_desc_features: int = 0) -> FoundationConfig:
    """~27M-parameter arm with hierarchical (slot-bottleneck) attention.

    Level 1 is a cheap 128-d token encoder over the 21 prefix tokens; level 2
    is a deep 512-d stack over 4 learned summary slots (cross-attention into
    level 1, then 8 self-attention layers).  Most parameters live in level 2,
    which is applied to 4 slots instead of 21 tokens -- the pre-registered
    "分层注意力" made CPU-feasible (GTX-1650/CPU budget, protocol §2.8).
    """
    return FoundationConfig(
        n_heroes=n_heroes,
        d_model=512,
        n_heads=8,
        n_layers=8,
        dim_feedforward=2048,
        dropout=0.1,
        hierarchical_pool=True,
        n_slots=4,
        slot_dim=128,
        slot_layers=2,
        n_patch_desc_features=n_patch_desc_features,
    )


class FoundationSeqPolicy(nn.Module):
    """Hero-scoring Transformer with the same call contract as SeqDraftPolicy.

    ``forward`` accepts the 19 positional tensors produced by
    ``train_bc_seq.batch`` and ignores the lineup/player slots, which are empty
    in B0.  Returning ``(logits, value)`` keeps it drop-in compatible with the
    existing BC trainer's loss code shape.
    """

    def __init__(self, config: FoundationConfig):
        super().__init__()
        self.config = config
        c = config
        d = c.d_model
        self.hero_embedding = nn.Embedding(c.n_heroes, d)
        self.kind_embedding = nn.Embedding(2, d)
        self.side_embedding = nn.Embedding(2, d)
        self.step_embedding = nn.Embedding(c.max_steps, d)
        self.start_token = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=c.n_heads,
            dim_feedforward=c.dim_feedforward,
            dropout=c.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=c.n_layers)
        if c.hierarchical_pool:
            sd = c.slot_dim
            self.slot_hero_emb = nn.Embedding(c.n_heroes, sd)
            self.slot_kind_emb = nn.Embedding(2, sd)
            self.slot_side_emb = nn.Embedding(2, sd)
            self.slot_step_emb = nn.Embedding(c.max_steps, sd)
            self.slot_start = nn.Parameter(torch.zeros(1, 1, sd))
            slot_layer = nn.TransformerEncoderLayer(
                d_model=sd, nhead=4, dim_feedforward=2 * sd,
                dropout=c.dropout, batch_first=True, norm_first=True,
            )
            self.slot_encoder = nn.TransformerEncoder(slot_layer,
                                                      num_layers=c.slot_layers)
            self.slot_key_proj = nn.Linear(sd, d)
            self.slot_value_proj = nn.Linear(sd, d)
            self.slot_query = nn.Parameter(torch.zeros(1, c.n_slots, d))
            self.slot_cross_attn = nn.MultiheadAttention(
                d, c.n_heads, dropout=c.dropout, batch_first=True)
            self.slot_cross_norm = nn.LayerNorm(d)
            self.pool_norm = nn.LayerNorm(d)
        else:
            self.slot_encoder = None
            self.slot_query = None
            self.slot_cross_attn = None
            self.slot_cross_norm = None
            self.pool_norm = None
        self.global_encoder = nn.Sequential(
            nn.Linear(c.n_global_features, d),
            nn.ReLU(),
            nn.Linear(d, d),
        )
        self.time_encoder = (
            nn.Linear(c.n_time_features, d) if c.n_time_features > 0 else None
        )
        if c.n_patch_desc_features > 0:
            self.patch_desc_film = nn.Linear(c.n_patch_desc_features, 2 * d)
            nn.init.zeros_(self.patch_desc_film.weight)
            nn.init.zeros_(self.patch_desc_film.bias)
        else:
            self.patch_desc_film = None
        self.score_head = nn.Sequential(
            nn.Linear(3 * d + c.n_hero_features, d),
            nn.ReLU(),
            nn.Linear(d, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.ReLU(),
            nn.Linear(d, 1),
        )
        nn.init.orthogonal_(self.score_head[-1].weight, gain=1.0)
        nn.init.zeros_(self.score_head[-1].bias)
        nn.init.orthogonal_(self.value_head[-1].weight, gain=1.0)
        nn.init.zeros_(self.value_head[-1].bias)

    def forward(
        self,
        prefix_heroes: torch.Tensor,
        prefix_kind: torch.Tensor,
        prefix_side: torch.Tensor,
        seq_len: torch.Tensor,
        hero_features: torch.Tensor,
        global_features: torch.Tensor,
        mask: torch.Tensor,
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t = prefix_heroes.shape
        h = hero_features.shape[1]
        pos = torch.arange(t, device=prefix_heroes.device).unsqueeze(0)
        if self.slot_encoder is not None:
            low = (
                self.slot_hero_emb(prefix_heroes.clamp(min=0))
                + self.slot_kind_emb(prefix_kind.clamp(0, 1))
                + self.slot_side_emb(prefix_side.clamp(0, 1))
                + self.slot_step_emb(pos).expand(b, -1, -1)
            )
            low = torch.cat([self.slot_start.expand(b, -1, -1), low], dim=1)
            pos_full = torch.arange(t + 1, device=prefix_heroes.device).unsqueeze(0)
            pad = pos_full > seq_len.unsqueeze(1)
            low = self.slot_encoder(low, src_key_padding_mask=pad)
            k = self.slot_key_proj(low)
            v = self.slot_value_proj(low)
            slots, _ = self.slot_cross_attn(
                self.slot_query.expand(b, -1, -1), k, v,
                key_padding_mask=pad, need_weights=False)
            slots = self.slot_cross_norm(slots)
            deep = self.encoder(slots)
            ctx = self.pool_norm(deep.mean(dim=1))
        else:
            tokens = (
                self.hero_embedding(prefix_heroes.clamp(min=0))
                + self.kind_embedding(prefix_kind.clamp(0, 1))
                + self.side_embedding(prefix_side.clamp(0, 1))
                + self.step_embedding(pos).expand(b, -1, -1)
            )
            tokens = torch.cat([self.start_token.expand(b, -1, -1), tokens], dim=1)
            pos_full = torch.arange(t + 1, device=prefix_heroes.device).unsqueeze(0)
            pad = pos_full > seq_len.unsqueeze(1)
            encoded = self.encoder(tokens, src_key_padding_mask=pad)
            ctx = encoded[torch.arange(b, device=prefix_heroes.device),
                          seq_len.clamp(0, t)]
        g = self.global_encoder(global_features)
        if self.time_encoder is not None and time_features is not None:
            g = g + self.time_encoder(time_features)
        if self.patch_desc_film is not None and patch_descriptor is not None:
            gamma, beta = self.patch_desc_film(
                patch_descriptor.to(g.dtype)).chunk(2, dim=-1)
            g = g * (1.0 + torch.tanh(gamma)) + beta
        ctx = g + ctx
        cand = torch.cat(
            [self.hero_embedding.weight.unsqueeze(0).expand(b, -1, -1),
             hero_features,
             ctx.unsqueeze(1).expand(-1, h, -1),
             g.unsqueeze(1).expand(-1, h, -1)],
            dim=-1,
        )
        logits = self.score_head(cand).squeeze(-1)
        logits = logits.masked_fill(~mask, -1e9)
        value = self.value_head(torch.cat([ctx, g], dim=-1)).squeeze(-1)
        return logits, value

    def save(self, path) -> None:
        torch.save({"config": asdict(self.config), "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path, map_location="cpu") -> "FoundationSeqPolicy":
        payload = torch.load(path, map_location=map_location, weights_only=True)
        model = cls(FoundationConfig(**payload["config"]))
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
