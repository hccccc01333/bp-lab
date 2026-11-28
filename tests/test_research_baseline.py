"""Contract tests for the strict A06 v29np baseline adapter.

No real checkpoint is required here.  The tests verify two things the lab
cares about: (1) an unwireable deployed selector fails explicitly and with a
concrete reason, and (2) a wired (stubbed) scoring path never emits illegal
actions and produces a well-formed ``Prediction`` with honest metadata.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from research.baselines import BaselineUnavailable, V29NPPolicy, v29np
from research.core.interfaces import to_prob_vector


def _task(
    hero_ids: tuple[int, ...],
    legal: np.ndarray,
    scores: dict[int, float],
    *,
    phase: str = "pick",
    expert: int | None = None,
) -> SimpleNamespace:
    """Minimal DecisionTask-shaped object with a table-ordered action space."""
    return SimpleNamespace(
        phase=phase,
        legal_mask=np.asarray(legal, dtype=bool),
        expert_index=expert if expert is not None else next(
            i for i, ok in enumerate(legal) if ok
        ),
        as_of_date="2026-11-05",
        meta={},
        state=SimpleNamespace(
            hero_table=SimpleNamespace(hero_ids=hero_ids),
        ),
        _scores=scores,
    )


class _FakeAssist:
    """Narrow stand-in for SelectorAssist with a deterministic score table."""

    def __init__(
        self,
        scores: dict[int, float],
        vector: np.ndarray,
        *,
        use_player: bool = False,
        arch: str = "mlp",
    ) -> None:
        self.scores = scores
        self.last_logits12 = np.asarray(vector, dtype=np.float64)
        self.use_player = use_player
        self.arch = arch
        self.pool_topk = 15

    def topk(self, state: object, k: int = 3) -> dict:
        pairs = sorted(self.scores.items(), key=lambda kv: -kv[1])[:k]
        return {
            "selector": [
                {"hero_id": hid, "score": float(score)} for hid, score in pairs
            ],
            "base": [],
        }


def _stack(
    hero_ids: tuple[int, ...],
    ban: _FakeAssist,
    pick: _FakeAssist,
    *,
    player_pool: object | None = object(),
) -> SimpleNamespace:
    return SimpleNamespace(
        assists={"ban": ban, "pick": pick},
        runtime=SimpleNamespace(current_date=None, player_pool=player_pool),
        hero_ids=hero_ids,
        checkpoints={
            "ban": Path("runs/selector_v29_ens_ban.pt"),
            "pick": Path("runs/selector_v29np_ens_pick.pt"),
        },
    )


def test_missing_assets_fail_explicitly(tmp_path: Path) -> None:
    policy = V29NPPolicy(ckpt_dir=tmp_path / "empty")
    policy.fit([])
    assert policy.status == "unavailable"
    assert "selector_v29np_ens_pick.pt" in policy.unavailable_reason
    assert "selector_v29_ens_ban.pt" in policy.unavailable_reason
    assert "prematch_games_raw.jsonl" in policy.unavailable_reason

    task = _task((10, 11, 12), np.array([True, True, True]), {10: 1.0})
    with pytest.raises(BaselineUnavailable, match="v29np selector unavailable"):
        policy.predict(task)
    assert issubclass(BaselineUnavailable, RuntimeError)


def test_strict_fit_raises_after_recording_reason(tmp_path: Path) -> None:
    policy = V29NPPolicy(ckpt_dir=tmp_path / "empty", strict=True)
    with pytest.raises(BaselineUnavailable, match="missing required assets"):
        policy.fit([])
    assert policy.status == "unavailable"
    assert policy.unavailable_reason


def test_stubbed_scoring_respects_legal_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    hero_ids = (101, 102, 103, 104, 105, 106)
    legal = np.array([True, False, True, True, False, True])
    # The highest-scoring candidate is illegal at index 1: it must be dropped.
    scores = {102: 99.0, 101: 3.0, 103: 2.0, 104: 1.0, 105: 50.0}
    logits = np.array([0.5, 9.0, 0.2, 0.1, 8.0, 0.0])
    stack = _stack(
        hero_ids,
        ban=_FakeAssist(scores, logits, use_player=True, arch="attn"),
        pick=_FakeAssist(scores, logits, arch="mlp"),
    )
    monkeypatch.setattr(v29np, "_missing_required_assets", lambda _dir: [])
    monkeypatch.setattr(v29np, "_load_selector_stack", lambda _dir, _dev: stack)

    policy = V29NPPolicy(ckpt_dir=Path("runs"))
    policy.fit([])
    assert policy.status == "ready"
    task = _task(hero_ids, legal, scores, expert=0)  # expert_index of hero 101
    pred = policy.predict(task)

    assert pred.candidate_policy == "selector_top15_union"
    assert set(pred.candidate_ids) == {101, 103, 104}
    assert pred.candidate_ids[0] == 101  # illegal 102/105 never win
    assert np.allclose(pred.scores, sorted(pred.scores, reverse=True))
    assert np.isclose(sum(pred.scores), 1.0)
    mask = np.asarray(pred.meta["historical_candidate_mask"], dtype=bool)
    # 106 is legal but was never in the candidate pool: it stays False.
    assert np.array_equal(mask, np.array([True, False, True, True, False, False]))
    assert pred.meta["rescore_mode"] == "historical_top15_union"
    assert pred.meta["training_validity"] == "unknown"
    assert pred.meta["candidate_coverage"] == 1.0
    assert pred.meta["selector_arch"] == "mlp"
    assert len(pred.meta["base_full_pool_probs"]) == len(hero_ids)
    assert pred.meta["base_full_pool_probs"][1] == 0.0

    vector = to_prob_vector(pred, hero_ids, legal_mask=legal)
    assert vector[1] == 0.0 and vector[4] == 0.0
    assert np.isclose(vector.sum(), 1.0)


def test_ban_head_without_player_pool_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hero_ids = (1, 2, 3, 4)
    scores = {1: 1.0, 2: 2.0, 3: 3.0}
    stack = _stack(
        hero_ids,
        ban=_FakeAssist(scores, np.zeros(4), use_player=True, arch="attn"),
        pick=_FakeAssist(scores, np.zeros(4)),
        player_pool=None,
    )
    monkeypatch.setattr(v29np, "_missing_required_assets", lambda _dir: [])
    monkeypatch.setattr(v29np, "_load_selector_stack", lambda _dir, _dev: stack)

    policy = V29NPPolicy()
    policy.fit([])
    assert policy.status == "unavailable"
    assert "input_dim=50" in policy.unavailable_reason
    assert "player_pool is None" in policy.unavailable_reason
    with pytest.raises(BaselineUnavailable):
        policy.predict(_task(hero_ids, np.ones(4, dtype=bool), scores, phase="ban"))


def test_ban_and_pick_are_separate_heads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hero_ids = (1, 2, 3, 4)
    legal = np.ones(4, dtype=bool)
    ban_scores = {1: 1.0, 2: 5.0, 3: 2.0}
    pick_scores = {1: 4.0, 2: 2.0, 3: 3.0}
    stack = _stack(
        hero_ids,
        ban=_FakeAssist(ban_scores, np.zeros(4), use_player=True, arch="attn"),
        pick=_FakeAssist(pick_scores, np.zeros(4), arch="mlp"),
    )
    monkeypatch.setattr(v29np, "_missing_required_assets", lambda _dir: [])
    monkeypatch.setattr(v29np, "_load_selector_stack", lambda _dir, _dev: stack)

    policy = V29NPPolicy()
    policy.fit([])
    ban_pred = policy.predict(_task(hero_ids, legal, ban_scores, phase="ban"))
    pick_pred = policy.predict(_task(hero_ids, legal, pick_scores, phase="pick"))
    assert ban_pred.candidate_ids[0] == 2
    assert pick_pred.candidate_ids[0] == 1
    assert ban_pred.meta["selector_arch"] == "attn"
    assert pick_pred.meta["selector_arch"] == "mlp"
