"""v38: as-of, version-aware hero capability features.

Instead of the static 133x19 knowledge-base bits, each candidate hero gets an
8-dim vector computed from games strictly before the decision date:
damage share, participation, log gold, log KDA, and a 4-dim position one-hot.

The vector follows patch/role drift, which is what the LOTO depth analysis
identified as the reason static capability bits stop helping in 2026.
"""

from __future__ import annotations

import bisect
from pathlib import Path

import numpy as np
import torch

ASOF = Path("runs/asof_hero_stats.npz")


def load_asof(path: Path = ASOF) -> dict:
    z = np.load(path)
    return {"dates": [str(x) for x in z["dates"]],
            "hero_ids": [int(x) for x in z["hero_ids"]],
            "stats": z["stats"]}


def append_asof(rows, data, table, asof: dict):
    """Append 8 as-of hero features to each candidate row."""
    dates = asof["dates"]
    stats = asof["stats"]
    hero_pos = {int(h): i for i, h in enumerate(table.hero_ids)}
    asof_idx = {int(h): i for i, h in enumerate(asof["hero_ids"])}
    out = []
    cache = {}
    for r in rows:
        d = str(data["dates"][r["di"]])[:10]
        if d not in cache:
            k = bisect.bisect_right(dates, d) - 1
            cache[d] = max(0, k)
        di = cache[d]
        extra = []
        for c in r["cand"]:
            ai = asof_idx.get(hero_pos.get(int(c), -1))
            extra.append(stats[di, ai].tolist() if ai is not None else [0.0] * 8)
        r = dict(r)
        r["x"] = torch.cat([r["x"], torch.tensor(extra, dtype=torch.float32)], dim=1)
        out.append(r)
    return out
