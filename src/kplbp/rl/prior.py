"""Historical-meta prior used as a residual policy anchor.

The prior is a fixed, inspectable distribution over legal actions:

* **ban**: contested heroes (ban rate + pick rate);
* **pick**: contested heroes plus a bonus for an unfilled lane.

It is not a behavioural clone of any coach.  It is the "historical meta" the
agent starts from and may deviate from when the environment supports it.
"""

from __future__ import annotations

import torch


def meta_prior_logits(
    hero_features: torch.Tensor,
    global_features: torch.Tensor,
    mask: torch.Tensor,
    temperature: float = 0.7,
    role_bonus: float = 0.6,
) -> torch.Tensor:
    meta_pick = hero_features[:, :, 7]
    meta_ban = hero_features[:, :, 8]
    roles = hero_features[:, :, 9:15]
    own_pick = hero_features[:, :, 1]
    role_counts = torch.einsum("bh,bhr->br", own_pick, roles)
    need = torch.clamp(1.0 - role_counts, 0.0, 1.0)
    hero_need = torch.einsum("bhr,br->bh", roles, need)
    action_pick = global_features[:, 1].unsqueeze(1)
    scores = torch.where(
        action_pick > 0.5,
        meta_pick + role_bonus * hero_need,
        meta_ban + 0.35 * meta_pick,
    )
    scores = scores / max(temperature, 1e-6)
    return scores.masked_fill(~mask, -1e9)
