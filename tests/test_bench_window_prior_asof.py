"""Strict as-of regression tests for the benchmark recent-window prior.

These tests use small synthetic frames.  They prove date-window discipline and
future-data invariance, not any scientific performance claim.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from kplbp.bench.algorithms import AlgorithmContext, recent_window_prior, registry
from kplbp.bench.tasks import TaskSpec, TaskBuilder


def _heroes(n_heroes: int = 6) -> pd.DataFrame:
    return pd.DataFrame({
        "hero_id": np.arange(1, n_heroes + 1),
        "hero_name": [f"hero-{i}" for i in range(1, n_heroes + 1)],
        "pick_rate": np.arange(1, n_heroes + 1, dtype=float) / (n_heroes + 1),
        "ban_rate": np.arange(n_heroes, 0, -1, dtype=float) / (n_heroes + 1),
        "role": ["对抗路"] * n_heroes,
    })


def _game(date: str, picks: list[int], bans: list[int]) -> dict[str, Any]:
    return {
        "date": pd.Timestamp(date),
        "match_id": f"match-{date}",
        "league_id": "synthetic-league",
        "game_no": 1,
        "bo": 5,
        "ban_count": 4,
        "picks_blue": picks,
        "picks_red": [6],
        "bans_blue": bans,
        "bans_red": [6],
    }


def _builder(
    tmp_path: Any,
    games: pd.DataFrame,
    *,
    n_heroes: int = 6,
) -> TaskBuilder:
    games_path = tmp_path / "games.parquet"
    heroes_path = tmp_path / "heroes.parquet"
    tmp_path.mkdir(parents=True, exist_ok=True)
    games.to_parquet(games_path, index=False)
    _heroes(n_heroes).to_parquet(heroes_path, index=False)
    return TaskBuilder(games_path=games_path, heroes_path=heroes_path)


def _task(phase: str, as_of: str = "2026-04-01") -> SimpleNamespace:
    mask = np.array([True, False, True, True, True, True])
    return SimpleNamespace(
        phase=phase,
        as_of_date=as_of,
        legal_mask=mask,
        expert_index=1,
        state=SimpleNamespace(),
        meta={},
    )


def _context(builder: TaskBuilder, *, window_days: int = 2) -> AlgorithmContext:
    return AlgorithmContext(
        table=builder.table,
        hero_ids=builder.hero_ids,
        builder=builder,
        recent_window_days=window_days,
    )


def test_window_counts_are_half_open_and_inclusive_at_lower_bound(tmp_path: Any) -> None:
    # For as_of=2026-04-01 and window=2d, the half-open range contains
    # 2026-03-30 and 2026-03-31, but excludes 03-29 and the as-of day.
    builder = _builder(tmp_path, pd.DataFrame([
        _game("2026-03-29", [1], [2]),
        _game("2026-03-30", [1, 2, 3], [2, 3]),
        _game("2026-03-31", [4], [5]),
        _game("2026-04-01", [5, 6], [6]),
    ]))
    ctx = _context(builder)

    np.testing.assert_array_equal(
        ctx.window_counts("2026-04-01", "pick"), [1, 1, 1, 1, 0, 2]
    )
    np.testing.assert_array_equal(
        ctx.window_counts("2026-04-01", "ban"), [0, 1, 1, 0, 1, 2]
    )


def test_frequency_cube_dates_sorted_after_game_row_permutation(tmp_path: Any) -> None:
    games = pd.DataFrame([
        _game("2026-03-30", [1, 2, 3], [2, 3]),
        _game("2026-03-28", [1], [2]),
        _game("2026-04-01", [5, 6], [6]),
    ])
    ordered = _builder(tmp_path / "ordered", games)
    shuffled = _builder(tmp_path / "shuffled", games.iloc[[2, 0, 1]].reset_index(drop=True))

    pick_a, ban_a, dates_a = ordered.frequency_cube()
    pick_b, ban_b, dates_b = shuffled.frequency_cube()
    assert dates_a == dates_b == ["2026-03-28", "2026-03-30", "2026-04-01"]
    np.testing.assert_array_equal(pick_a, pick_b)
    np.testing.assert_array_equal(ban_a, ban_b)


def test_recent_prior_ignores_full_corpus_rates_and_matches_laplace(tmp_path: Any) -> None:
    builder = _builder(tmp_path, pd.DataFrame([
        _game("2026-03-30", [1, 2, 3], [2, 3]),
        _game("2026-03-31", [4], [5]),
    ]))
    task = _task("pick")
    ctx = _context(builder)
    counts = ctx.window_counts(task.as_of_date, task.phase)
    expected = np.log1p(counts)
    expected[~task.legal_mask] = -np.inf
    expected = np.exp(expected - expected.max())
    expected /= expected.sum()

    first = recent_window_prior(task, ctx)
    np.testing.assert_allclose(first, expected, rtol=0, atol=1e-15)
    assert np.all(first[task.legal_mask] > 0)

    # Deliberately invert and scale every full-corpus rate.  The recent-window
    # prior must not read either array.
    builder.table.meta_pick_rate[:] = 0.0
    builder.table.meta_ban_rate[:] = 1.0
    np.testing.assert_array_equal(recent_window_prior(task, ctx), first)


@pytest.mark.parametrize("phase", ["pick", "ban"])
def test_recent_prior_is_invariant_to_data_on_or_after_as_of(tmp_path: Any, phase: str) -> None:
    past = pd.DataFrame([
        _game("2026-03-28", [1], [2]),
        _game("2026-03-30", [1, 2, 3], [2, 3]),
    ])
    # The extra rows include the as-of day and later dates, and strongly prefer
    # the expert action.  Neither may affect an as-of=2026-04-01 decision.
    future = pd.concat([
        past,
        pd.DataFrame([
            _game("2026-04-01", [2], [2]),
            _game("2026-04-02", [2, 2, 2], [2, 2]),
        ]),
    ], ignore_index=True)
    past_ctx = _context(_builder(tmp_path / "past", past))
    future_ctx = _context(_builder(tmp_path / "future", future))
    task = _task(phase)

    np.testing.assert_array_equal(
        past_ctx.window_counts(task.as_of_date, phase),
        future_ctx.window_counts(task.as_of_date, phase),
    )
    np.testing.assert_array_equal(
        recent_window_prior(task, past_ctx), recent_window_prior(task, future_ctx)
    )
    assert not np.allclose(
        past_ctx.window_counts("2026-04-02", phase),
        future_ctx.window_counts("2026-04-02", phase),
    ), "the mutation check must show that the added future rows are observable later"
    no_builder_ctx = AlgorithmContext(
        table=past_ctx.table,
        hero_ids=past_ctx.hero_ids,
        builder=None,
        recent_window_days=2,
    )
    np.testing.assert_allclose(
        recent_window_prior(task, no_builder_ctx),
        task.legal_mask / task.legal_mask.sum(),
    )


def test_empty_window_is_uniform_legal_not_static_rate_prior(tmp_path: Any) -> None:
    builder = _builder(tmp_path, pd.DataFrame([_game("2026-05-01", [1, 2, 3], [2, 3])]))
    task = _task("pick", as_of="2026-04-01")
    ctx = _context(builder)

    probs = recent_window_prior(task, ctx)
    np.testing.assert_allclose(probs[task.legal_mask], 1.0 / task.legal_mask.sum())
    assert np.all(probs[~task.legal_mask] == 0)


def test_prior_registration_documents_window_only_smoothing() -> None:
    spec = registry()["recent_window_prior"]
    assert "Laplace" in spec.description
    assert "no full-corpus" in spec.caveats
    assert "window counts only" in spec.reused_asset


def test_default_window_is_sixty_days() -> None:
    assert TaskSpec(name="window-default").recent_window_days == 60


def test_report_counts_decisions_once_and_keeps_micro_macro_separate(tmp_path: Any) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts/report_window_rolling.py"
    spec = importlib.util.spec_from_file_location("window_rolling_report_test", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Two decisions, two arms, four deterministic seed repeats: pooled rows=16,
    # but the scientific decision count is 2, never 8.
    rows = []
    for seed in (42, 43, 44, 45):
        rows += [
            {"seed": seed, "algorithm": "recent_window_prior", "decision_id": "d1",
             "series_id": "s1", "top3": 1.0, "bo": 5, "league_id": "l1"},
            {"seed": seed, "algorithm": "meta_prior_lagged_91m", "decision_id": "d1",
             "series_id": "s1", "top3": 0.0, "bo": 5, "league_id": "l1"},
            {"seed": seed, "algorithm": "recent_window_prior", "decision_id": "d2",
             "series_id": "s2", "top3": 1.0, "bo": 5, "league_id": "l1"},
            {"seed": seed, "algorithm": "meta_prior_lagged_91m", "decision_id": "d2",
             "series_id": "s2", "top3": 1.0, "bo": 5, "league_id": "l1"},
        ]
    pd.DataFrame(rows).to_csv(tmp_path / "run_per_decision.csv", index=False)
    algorithms = [
        {"name": "meta_prior_lagged_91m", "description": "lagged"},
        {"name": "recent_window_prior", "description": "Laplace-smoothed window prior",
         "caveats": "no full-corpus rates"},
    ]
    report = {
        "manifest": {
            "seeds": [42, 43, 44, 45],
            "cli": {"recent_window_days": "60"},
            "algorithms": algorithms,
            "tasks": {"n_decisions": 2},
        },
        "multi_seed": {
            "meta_prior_lagged_91m.top3": {"mean": 0.5},
            "recent_window_prior.top3": {"mean": 1.0},
        },
        "paired_comparisons": {
            str(seed): {"recent_window_prior": {"top3": {
                "delta": 0.5, "ci": [0.1, 0.9],
            }}}
            for seed in (42, 43, 44, 45)
        },
    }
    (tmp_path / "run.json").write_text(json.dumps(report), encoding="utf-8")
    run = module.load_runs({
        "seeds": [42, 43, 44, 45],
        "runs": {"O1": {
            "start": "2026-04-01", "end": "2026-05-01", "as_of": "2026-04-30",
            "json": str(tmp_path / "run.json"),
        }},
    })["O1"]

    assert run["n_decisions"] == 2
    assert run["n_series"] == 2
    assert run["arm_micro"]["recent_window_prior"] == 1.0
    assert run["arm_micro"]["meta_prior_lagged_91m"] == 0.5
    assert run["delta_macro"] == 0.5
    assert run["ci"] == (0.1, 0.9)
    assert module._post_hoc_rows(["O1"], {"O1": run}) == [("O1", "BO5", 0.5, 2, 1)]
