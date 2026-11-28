"""V2 as-of feature and version-interval tests."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from research.benchmarks import build_benchmark
from research.datasets import LaggedMetaRates, VersionLedger, audit_version_drift


def test_lagged_rates_exclude_recent_games() -> None:
    # Hero 1 played only on 2026-10-20. A decision on 2026-10-21 must not see
    # it (lag >= 2 days); a decision on 2026-10-23 may.
    games = pd.DataFrame([
        {"date": "2026-10-20 19:00:00", "picks_blue": [1], "picks_red": [],
         "bans_blue": [], "bans_red": []},
        {"date": "2026-10-01 19:00:00", "picks_blue": [2, 2], "picks_red": [],
         "bans_blue": [], "bans_red": []},
    ])
    lagged = LaggedMetaRates.from_games(games, (0, 1, 2))
    early, _, snap_early = lagged.rates_for("2026-10-21")
    late, _, snap_late = lagged.rates_for("2026-10-23")
    assert early[1] == 0.0
    assert late[1] == 0.5  # hero 2 has two picks, so hero 1 normalises to 0.5
    assert early[2] == 1.0
    assert snap_early == "2026-10-01" and snap_late == "2026-10-20"


def test_lagged_rates_reject_short_lag() -> None:
    import pytest

    with pytest.raises(ValueError):
        LaggedMetaRates.from_games(pd.DataFrame({"date": []}), (1,), lag_days=1)


def test_real_benchmark_lagged_mode_is_provenanced() -> None:
    v2 = build_benchmark(sample_limit=8, meta_rate_mode="lagged")
    v1 = build_benchmark(sample_limit=8, meta_rate_mode="full_corpus")
    assert v2.meta_rate_mode == "lagged"
    assert v1.meta_rate_mode == "full_corpus"
    assert v2.validity_audit["meta_rate_asof_leak"] is False
    assert v1.validity_audit["meta_rate_asof_leak"] is True
    assert v2.test[0].meta["meta_rate_mode"] == "lagged"
    assert "meta_rate_snapshot_date" in v2.test[0].meta
    rates_v2 = v2.test[0].state.hero_table.meta_pick_rate
    rates_v1 = v1.test[0].state.hero_table.meta_pick_rate
    assert not np.array_equal(rates_v2, rates_v1)
    assert v2.version_audit["n_decisions"] == sum(
        len(getattr(v2, name)) for name in ("train", "val", "test")
    )


def test_version_audit_flags_future_major_change() -> None:
    ledger = VersionLedger()
    ledger.last_major = {7: "2026-12-01", 8: "2026-01-01"}
    ledger.last_change = {7: "2026-12-01", 8: "2026-01-01"}
    task = SimpleNamespace(
        spec=SimpleNamespace(split="test"),
        as_of_date="2026-10-15",
        state=SimpleNamespace(
            blue_picks=[7, 8], red_picks=[], blue_bans=[], red_bans=[]
        ),
    )
    audit = audit_version_drift([task], ledger=ledger)
    assert audit["n_stale_major_slots"] == 1
    assert audit["per_split"]["test"]["n"] == 1
