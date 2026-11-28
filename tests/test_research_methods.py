"""Contract tests for the five A01-A05 coach-action predictors.

Every method must respect the full legal pool, emit legal-only probabilities
summing to one, report latency and candidate policy, persist fitted state, and
be deterministic given a seed.  Data is synthetic; no scientific claim is made.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from kplbp.bench.tasks import build_synthetic_tasks
from research.core.interfaces import to_prob_vector
from research.methods import METHODS


N_DECISIONS = 120
SEED = 42


def _make_split() -> tuple[list[Any], list[Any]]:
    """Build a deterministic 80/20 split of synthetic decisions."""
    result = build_synthetic_tasks(n_decisions=N_DECISIONS, seed=SEED)
    tasks = result.tasks
    cut = int(0.8 * len(tasks))
    return tasks[:cut], tasks[cut:]


def test_methods_registry_keys() -> None:
    """The registry exposes exactly the five stable experiment codes."""
    assert sorted(METHODS) == ["A01", "A02", "A03", "A04", "A05"]
    for code, cls in METHODS.items():
        assert hasattr(cls, "name")
        assert hasattr(cls, "family")
        assert hasattr(cls, "fit")
        assert hasattr(cls, "predict")
        assert hasattr(cls, "save")
        assert hasattr(cls, "load")


@pytest.mark.parametrize("code", sorted(METHODS))
def test_method_contract(tmp_path: Any, code: str) -> None:
    """Fit/predict/save/load/determinism contract for one method."""
    train, val = _make_split()
    assert train and val

    policy = METHODS[code](seed=SEED)
    policy.fit(train, val)
    task = val[0]

    mask = np.asarray(task.legal_mask, dtype=bool)
    hero_ids = tuple(int(h) for h in task.state.hero_table.hero_ids)
    legal_ids = set(np.asarray(hero_ids)[mask].tolist())

    pred = policy.predict(task)
    assert pred.candidate_policy == "full_legal_pool"
    assert pred.score_kind == "prob"
    assert pred.latency_ms >= 0.0
    assert pred.meta["meta_rate_asof_leak"] is True
    assert len(pred.candidate_ids) == int(mask.sum())
    assert set(pred.candidate_ids) == legal_ids  # full legal pool, no restriction
    assert len(set(pred.candidate_ids)) == len(pred.candidate_ids)
    assert np.allclose(sum(pred.scores), 1.0)
    assert np.allclose(pred.scores, sorted(pred.scores, reverse=True))

    probs = to_prob_vector(pred, hero_ids, legal_mask=mask)
    assert np.all(probs >= 0.0)
    assert np.allclose(float(probs.sum()), 1.0)
    assert np.allclose(probs[~mask], 0.0)

    # save -> fresh instance -> load must reproduce the exact distribution.
    saved_path = policy.save(tmp_path / f"{code}_policy.bin")
    restored = METHODS[code](seed=SEED)
    restored.load(saved_path)
    pred_loaded = restored.predict(task)
    assert pred_loaded.candidate_ids == pred.candidate_ids
    assert np.allclose(pred_loaded.scores, pred.scores)

    # Two independent fits with the same seed must agree exactly.
    refit = METHODS[code](seed=SEED)
    refit.fit(train, val)
    pred_refit = refit.predict(task)
    assert pred_refit.candidate_ids == pred.candidate_ids
    assert np.allclose(pred_refit.scores, pred.scores)


@pytest.mark.parametrize("code", sorted(METHODS))
def test_no_validation_label_leakage(code: str) -> None:
    """Fitting with and without validation data yields the same predictions."""
    train, val = _make_split()
    task = val[1]
    with_val = METHODS[code](seed=SEED)
    with_val.fit(train, val)
    without_val = METHODS[code](seed=SEED)
    without_val.fit(train, None)
    mask = np.asarray(task.legal_mask, dtype=bool)
    hero_ids = tuple(int(h) for h in task.state.hero_table.hero_ids)
    p1 = to_prob_vector(with_val.predict(task), hero_ids, legal_mask=mask)
    p2 = to_prob_vector(without_val.predict(task), hero_ids, legal_mask=mask)
    assert np.allclose(p1, p2)
