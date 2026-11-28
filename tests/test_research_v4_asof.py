"""V4: as-of meta rates from the full observable archive."""

from __future__ import annotations

import numpy as np

from research.benchmarks import build_benchmark
from research.datasets.lagged_features import OBSERVABLE_GAMES, LaggedMetaRates


def test_observable_games_path_exists() -> None:
    assert OBSERVABLE_GAMES.exists()


def test_asof_full_differs_from_lagged_and_is_not_leaky() -> None:
    v4 = build_benchmark(sample_limit=8, meta_rate_mode="asof_full")
    v2 = build_benchmark(sample_limit=8, meta_rate_mode="lagged")
    v1 = build_benchmark(sample_limit=8, meta_rate_mode="full_corpus")
    assert v4.meta_rate_mode == "asof_full"
    assert v4.validity_audit["meta_rate_asof_leak"] is False
    assert v4.validity_audit["meta_rate_mode"] == "asof_full"
    assert "full observable archive" in v4.validity_audit["meta_rate_note"]
    assert v4.validity_audit["role_annotation_asof"] is False
    assert v1.validity_audit["meta_rate_asof_leak"] is True

    t4, t2, t1 = (b.test[0] for b in (v4, v2, v1))
    assert t4.meta["meta_rate_mode"] == "asof_full"
    assert t2.meta["meta_rate_mode"] == "lagged"
    assert t4.meta["meta_rate_snapshot_date"] == t2.meta["meta_rate_snapshot_date"]
    r4 = t4.state.hero_table.meta_pick_rate
    r2 = t2.state.hero_table.meta_pick_rate
    r1 = t1.state.hero_table.meta_pick_rate
    assert not np.array_equal(r4, r2), "V4 must use a different (unfiltered) source corpus"
    assert not np.array_equal(r4, r1), "V4 must not reuse full-corpus rates"


def test_prediction_provenance_follows_task_mode() -> None:
    from research.methods.base import make_prediction

    task = build_benchmark(sample_limit=2, meta_rate_mode="asof_full").test[0]
    probs = np.ones(len(task.legal_mask), dtype=np.float64)
    pred = make_prediction(task, probs, latency_ms=0.0)
    assert pred.meta["meta_rate_mode"] == "asof_full"
    assert pred.meta["meta_rate_asof_leak"] is False

    v1_task = build_benchmark(sample_limit=2, meta_rate_mode="full_corpus").test[0]
    pred_v1 = make_prediction(v1_task, probs, latency_ms=0.0)
    assert pred_v1.meta["meta_rate_asof_leak"] is True


def test_observable_rates_builder_uses_full_archive() -> None:
    table = LaggedMetaRates.from_observable_games((105, 106, 107))
    pick, ban, snapshot = table.rates_for("2026-10-31")
    assert pick.shape == (3,)
    assert ban.shape == (3,)
    assert snapshot <= "2026-10-29"
