"""Contract tests for the shared research interfaces.

These are deliberately independent of real KPL data: if the contract breaks,
every algorithm and every leaderboard number built on it is suspect.
"""

from __future__ import annotations

import numpy as np
import pytest

from research.core import (
    FULL_LEGAL_POOL,
    BPPolicy,
    Prediction,
    candidate_coverage,
    from_prob_vector,
    make_top_k_prior_policy,
    restrict_to_candidates,
    to_prob_vector,
)


class _DummyState:
    def __init__(self, mask: np.ndarray) -> None:
        self.legal_mask = mask
        self.phase = "pick"
        self.state = type("S", (), {"hero_table": type("T", (), {
            "meta_pick_rate": np.arange(1, len(mask) + 1, dtype=np.float64),
            "meta_ban_rate": np.ones(len(mask)),
        })()})()


class _DummyPolicy(BPPolicy):
    name = "dummy"
    family = "statistical"

    def fit(self, train_data, val_data=None):
        return self

    def predict(self, bp_state):
        return from_prob_vector(
            np.asarray(bp_state.legal_mask, dtype=float),
            tuple(range(len(bp_state.legal_mask))),
            bp_state.legal_mask,
        )


def test_prediction_validation() -> None:
    with pytest.raises(ValueError):
        Prediction(candidate_ids=(1, 2), scores=(0.5,), ranking=(1, 2), latency_ms=0.0)
    with pytest.raises(ValueError):
        Prediction(candidate_ids=(1,), scores=(float("nan"),), ranking=(1,), latency_ms=0.0)
    p = Prediction(candidate_ids=(3, 1), scores=(0.7, 0.3), ranking=(1, 2), latency_ms=1.5)
    assert p.top_ids == (3, 1)
    assert p.as_dict()["score_kind"] == "prob"


def test_prob_vector_respects_legal_mask() -> None:
    hero_ids = tuple(range(6))
    mask = np.array([1, 0, 1, 1, 0, 1], dtype=bool)
    probs = np.array([0.5, 99.0, 0.25, 0.25, 99.0, 0.0])
    pred = from_prob_vector(probs, hero_ids, mask)
    out = to_prob_vector(pred, hero_ids, legal_mask=mask)
    assert set(pred.candidate_ids) == {0, 2, 3, 5}
    assert out[1] == 0.0 and out[4] == 0.0
    assert np.isclose(out.sum(), 1.0)
    # Ranking is by descending probability; zero-mass legal heroes come last.
    assert pred.candidate_ids[0] == 0


def test_logit_prediction_is_softmaxed_over_candidates() -> None:
    pred = Prediction(
        candidate_ids=(10, 11),
        scores=(2.0, 0.0),
        ranking=(1, 2),
        latency_ms=0.0,
        score_kind="logit",
    )
    out = to_prob_vector(pred, (10, 11, 12))
    assert np.isclose(out[0] / out[1], np.exp(2.0))
    assert out[2] == 0.0


def test_full_legal_policy_and_candidate_coverage() -> None:
    state = _DummyState(np.ones(6, dtype=bool))
    probs = np.ones(6) / 6
    allowed = FULL_LEGAL_POOL.allowed(state, probs, tuple(range(6)))
    assert allowed.all()
    assert candidate_coverage(allowed, 4) == 1.0


def test_top_k_prior_policy_reports_uncovered_labels() -> None:
    state = _DummyState(np.ones(6, dtype=bool))
    probs = np.ones(6) / 6
    policy = make_top_k_prior_policy(k=3)
    allowed = policy.allowed(state, probs, tuple(range(6)))
    assert policy.name == "top3_prior"
    assert int(allowed.sum()) == 3
    assert candidate_coverage(allowed, 0) == 0.0  # prior rate smallest for hero 0
    assert candidate_coverage(allowed, 5) == 1.0
    restricted = restrict_to_candidates(probs, allowed)
    assert np.isclose(restricted.sum(), 1.0)
    assert np.all(restricted[~allowed] == 0.0)


def test_restrict_to_candidates_handles_degenerate_mass() -> None:
    allowed = np.array([True, False, True])
    out = restrict_to_candidates(np.zeros(3), allowed)
    assert np.isclose(out.sum(), 1.0)
    assert out[1] == 0.0


def test_bppolicy_default_persistence(tmp_path) -> None:
    policy = _DummyPolicy()
    state = _DummyState(np.array([True, True, False]))
    first = policy.predict(state)
    path = policy.save(tmp_path / "policy.json")
    restored = _DummyPolicy().load(path)
    assert restored.predict(state).candidate_ids == first.candidate_ids


def test_abstract_interfaces_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        BPPolicy()  # type: ignore[abstract]
