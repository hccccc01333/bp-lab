"""Load and query the Camp (王者营地) 大盘 prior.

The prior is built by ``scripts/build_dapan_prior.py`` from the public share
H5 snapshot.  Segment prefixes:

    all   : 所有段位
    peak  : 巅峰赛1350+（高手代理；公开 H5 没有 2000-2500）
    top   : 顶端排位
    match : 赛事

The Camp ``赛事`` segment correlates strongly with the KPL archive
(pick/ban rank correlation >0.98), while ranked 大盘 does not (pick
correlation ~0.01).  Use ``match`` as the KPL prior by default; ``peak``/``top``
are opt-in for 大盘 experiments.
"""

from __future__ import annotations

import math
from pathlib import Path


def load_dapan_prior(path: Path | str) -> dict[int, dict]:
    """Load a dapan prior parquet/CSV into ``{hero_id: record}``.

    Uses pyarrow for parquet so the RL process does not need pandas.
    """
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        records = pq.read_table(path).to_pylist()
    else:
        import pandas as pd

        records = pd.read_csv(path).to_dict("records")
    out: dict[int, dict] = {}
    for r in records:
        hid = r.get("hero_id")
        if hid is None:
            continue
        try:
            out[int(hid)] = r
        except (TypeError, ValueError):
            continue
    return out


def get_metric(prior: dict[int, dict] | None, hero_id: int, segment: str, metric: str) -> float | None:
    """Return ``segment_metric`` for a hero, or ``None`` when absent/NaN."""
    if prior is None:
        return None
    row = prior.get(int(hero_id))
    if not row:
        return None
    value = row.get(f"{segment}_{metric}")
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(value):
        return None
    return value
