# -*- coding: utf-8 -*-
"""Regression tests for D15's frozen strict-snake prefix audit.

D15 is an executable research script, so importing it would rerun the full
experiment. These tests compile only its pure decision-builder definitions from
the AST, then exercise the real candidate-frame logic on a synthetic game.
"""
from __future__ import annotations

import ast
import sys
import unittest
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "dapan_bp" / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "dapan_bp" / "src"))

import d14_features  # noqa: E402
from bp_state_machine import PEAK_TEMPLATE  # noqa: E402


class TestD15PrefixVisibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source_path = SCRIPTS / "d15_three_layer_bp.py"
        tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
        wanted_functions = {"tolist", "candidate_frame", "build_decisions"}
        nodes = []
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module == "d14_features":
                nodes.append(node)
            elif isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "PREFIX_ESTIMAND"
                for target in node.targets
            ):
                nodes.append(node)
            elif isinstance(node, ast.FunctionDef) and node.name in wanted_functions:
                nodes.append(node)
        cls.namespace = {
            "defaultdict": defaultdict,
            "np": np,
            "pd": pd,
        }
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source_path), "exec"),
             cls.namespace)

        cls.universe = list(range(1, 31))
        cls.blue_picks = list(range(1, 6))
        cls.red_picks = list(range(6, 11))
        cls.bans = list(range(11, 21))
        cls.namespace.update(
            heroes=cls.universe,
            counters=set(),
            lane={},
            pair_cnt=defaultdict(int),
            pair_max=1,
            pop_pick={h: 0.0 for h in cls.universe},
            pop_ban={h: 0.0 for h in cls.universe},
            tier_num={},
        )
        cls.frame = pd.DataFrame([{
            "picks_blue": cls.blue_picks,
            "picks_red": cls.red_picks,
            "bans_blue": cls.bans[:5],
            "bans_red": cls.bans[5:],
        }])

    def test_reuses_canonical_d14_helper_and_freezes_counts(self):
        self.assertIs(self.namespace["strict_opp_visible"], d14_features.strict_opp_visible)
        expected = {
            "blue": [0, 2, 2, 4, 4],
            "red": [1, 1, 3, 3, 5],
        }
        self.assertEqual(
            self.namespace["PREFIX_ESTIMAND"]["opponent_visible_counts"], expected)
        for side, counts in expected.items():
            self.assertEqual(
                [d14_features.strict_opp_visible(side, i) for i in range(5)], counts)

        pick_order = [step.team for step in PEAK_TEMPLATE if step.kind == "pick"]
        for side in ("blue", "red"):
            own_slots = [pos for pos, team in enumerate(pick_order) if team == side]
            state_machine_counts = [
                sum(team != side for team in pick_order[:pos]) for pos in own_slots
            ]
            self.assertEqual(state_machine_counts, expected[side])

    def test_all_ten_pick_slots_have_exact_visible_sets(self):
        out = self.namespace["build_decisions"](self.frame, "prefix")
        self.assertEqual(out.gid.nunique(), 10)
        expected_counts = {
            "blue": [0, 2, 2, 4, 4],
            "red": [1, 1, 3, 3, 5],
        }
        for side in ("blue", "red"):
            my_picks = self.blue_picks if side == "blue" else self.red_picks
            opp_picks = self.red_picks if side == "blue" else self.blue_picks
            for i, visible_n in enumerate(expected_counts[side]):
                with self.subTest(side=side, pick_slot=i):
                    rows = out[(out.side == side) & (out.pick_idx == i)]
                    self.assertEqual(rows.gid.nunique(), 1)
                    self.assertEqual(set(rows.n_opp), {visible_n})

                    candidates = set(rows.hero)
                    visible_opponents = set(opp_picks[:visible_n])
                    expected_excluded = set(self.bans) | set(my_picks[:i]) | visible_opponents
                    self.assertEqual(set(self.universe) - candidates, expected_excluded)
                    self.assertTrue(visible_opponents.isdisjoint(candidates))
                    self.assertTrue(set(my_picks[i + 1:]).issubset(candidates))

                    truth = rows[rows.truth == 1]
                    self.assertEqual(len(truth), 1)
                    self.assertEqual(int(truth.hero.iloc[0]), my_picks[i])

    def test_full_mode_keeps_d11_optimistic_visibility(self):
        out = self.namespace["build_decisions"](self.frame, "full")
        self.assertEqual(set(out.n_opp), {5})
        for side in ("blue", "red"):
            opp_picks = self.red_picks if side == "blue" else self.blue_picks
            for i in range(5):
                rows = out[(out.side == side) & (out.pick_idx == i)]
                self.assertTrue(set(opp_picks).isdisjoint(set(rows.hero)))

    def test_unknown_visibility_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            self.namespace["build_decisions"](self.frame, "typo")


if __name__ == "__main__":
    unittest.main(verbosity=2)
