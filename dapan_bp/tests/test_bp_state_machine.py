# -*- coding: utf-8 -*-
r"""D6 状态机测试：运行 .venv_llm\Scripts\python.exe -m unittest discover -s tests -v"""
import sys, os, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from bp_state_machine import (BPStateMachine, Mode, PEAK_TEMPLATE, RANKED_TEMPLATE,
                              IllegalAction, verify_template)

UNIV = list(range(105, 586))

class TestPeakTemplate(unittest.TestCase):
    def test_template_is_data_verified_sequence(self):
        got = [(s.index, s.phase, s.team, s.kind, s.team_order) for s in PEAK_TEMPLATE]
        expected = [
            (0,"ban1","blue","ban",0),(1,"ban1","red","ban",0),
            (2,"ban1","blue","ban",1),(3,"ban1","red","ban",1),
            (4,"ban1","blue","ban",2),(5,"ban1","red","ban",2),
            (6,"pick1","blue","pick",0),(7,"pick1","red","pick",0),
            (8,"pick1","red","pick",1),(9,"pick1","blue","pick",1),
            (10,"pick1","blue","pick",2),(11,"pick1","red","pick",2),
            (12,"ban2","red","ban",3),(13,"ban2","blue","ban",3),
            (14,"ban2","red","ban",4),(15,"ban2","blue","ban",4),
            (16,"pick2","red","pick",3),(17,"pick2","blue","pick",3),
            (18,"pick2","blue","pick",4),(19,"pick2","red","pick",4),
        ]
        self.assertEqual(got, expected)
        self.assertEqual(len(PEAK_TEMPLATE), 20)

    def test_full_game_counts(self):
        sm = BPStateMachine(Mode.PEAK_3_2, UNIV)
        for i, h in enumerate(UNIV[:20]):
            sm.apply(h)
        self.assertTrue(sm.done)
        self.assertTrue(sm.is_complete())
        s = sm.summary()
        self.assertEqual((s["bans_blue"], s["bans_red"]), (5, 5))
        self.assertEqual((s["picks_blue"], s["picks_red"]), (5, 5))
        self.assertEqual(s["steps_done"], 20)
        # 首轮每队3ban，次轮每队2ban
        self.assertEqual(sum(1 for st,_ in sm.history if st.phase=="ban1" and st.team=="blue"), 3)
        self.assertEqual(sum(1 for st,_ in sm.history if st.phase=="ban2" and st.team=="red"), 2)

    def test_legal_mask_shrinks_by_one(self):
        sm = BPStateMachine(Mode.PEAK_3_2, UNIV)
        n0 = len(sm.legal_heroes())
        for i in range(20):
            self.assertEqual(len(sm.legal_heroes()), n0 - i)
            sm.apply(UNIV[i])
        self.assertEqual(sm.legal_mask(), 0)
        self.assertEqual(sm.legal_heroes(), [])

    def test_illegal_reuse_and_wrong_team(self):
        sm = BPStateMachine(Mode.PEAK_3_2, UNIV)
        sm.apply(105)  # ban1 blue
        with self.assertRaises(IllegalAction):
            sm.apply(105)          # 已用
        with self.assertRaises(IllegalAction):
            sm.apply(106, team="blue")  # 当前(go=1)应 red，传 blue 应拒绝
        with self.assertRaises(IllegalAction):
            sm.apply(999)          # 不在全集

    def test_other_team_can_pick_banned_hero_rejected(self):
        sm = BPStateMachine(Mode.PEAK_3_2, UNIV)
        sm.apply(105)  # blue ban
        sm.apply(106)  # red ban
        sm.apply(107)  # blue ban
        sm.apply(108)  # red ban
        sm.apply(109)  # blue ban
        sm.apply(110)  # red ban
        with self.assertRaises(IllegalAction):
            sm.apply(105)  # pick1 blue 想选已被自己ban的105

    def test_verify_template_peak(self):
        s = verify_template(Mode.PEAK_3_2, UNIV)
        self.assertTrue(s["complete"])
        self.assertEqual((s["bans_blue"], s["bans_red"], s["picks_blue"], s["picks_red"]),
                         (5, 5, 5, 5))

class TestRankedSimulBan(unittest.TestCase):
    def test_ranked_template_shape(self):
        self.assertEqual(len(RANKED_TEMPLATE), 11)  # 1 同时ban + 10 pick
        self.assertEqual(RANKED_TEMPLATE[0].team, "both")
        self.assertTrue(all(s.kind == "pick" for s in RANKED_TEMPLATE[1:]))

    def test_simultaneous_bans(self):
        sm = BPStateMachine(Mode.RANKED_SIMUL_BAN5, UNIV)
        with self.assertRaises(IllegalAction):
            sm.apply(105)  # 单手 apply 不适用
        with self.assertRaises(IllegalAction):
            sm.apply_simultaneous_bans([105]*5, range(110,115))  # 重复
        with self.assertRaises(IllegalAction):
            sm.apply_simultaneous_bans(range(105,110), range(105,110))  # 双方重复
        with self.assertRaises(IllegalAction):
            sm.apply_simultaneous_bans(range(105,109), range(110,115))  # 不足5
        sm.apply_simultaneous_bans(range(105,110), range(110,115))
        self.assertEqual(len(sm.bans["blue"]), 5)
        self.assertEqual(len(sm.bans["red"]), 5)
        with self.assertRaises(IllegalAction):
            sm.apply(105)  # 已ban

    def test_full_ranked_game(self):
        sm = BPStateMachine(Mode.RANKED_SIMUL_BAN5, UNIV)
        sm.apply_simultaneous_bans(range(105,110), range(110,115))
        for h in range(115, 125):
            sm.apply(h)
        self.assertTrue(sm.done)
        s = sm.summary()
        self.assertEqual((s["bans_blue"], s["bans_red"]), (5, 5))
        self.assertEqual((s["picks_blue"], s["picks_red"]), (5, 5))
        s2 = verify_template(Mode.RANKED_SIMUL_BAN5, UNIV)
        self.assertTrue(s2["complete"])

class TestEdgeCases(unittest.TestCase):
    def test_custom_universe_and_reset(self):
        sm = BPStateMachine(Mode.PEAK_3_2, [10,20,30,40])
        sm.apply(10); sm.apply(20)
        self.assertEqual(len(sm.legal_heroes()), 2)
        sm.reset()
        self.assertEqual(sm.step_idx, 0)
        self.assertEqual(len(sm.legal_heroes()), 4)

    def test_duplicate_ban_tolerance(self):
        # 真实数据 2/2978 局：同一英雄被两队各 ban 一次
        sm = BPStateMachine(Mode.PEAK_3_2, UNIV, allow_duplicate_bans=True)
        sm.apply(105)  # blue ban 105
        sm.apply(105)  # red ban 105 允许（重复ban）
        self.assertEqual(sm.bans["blue"], [105])
        self.assertEqual(sm.bans["red"], [105])
        # 推进到 pick 后，已 ban 英雄仍不可 pick
        for h in [106,107,108,109]: sm.apply(h)
        with self.assertRaises(IllegalAction):
            sm.apply(105)
        # 严格模式默认拒绝
        sm2 = BPStateMachine(Mode.PEAK_3_2, UNIV)
        sm2.apply(105)
        with self.assertRaises(IllegalAction):
            sm2.apply(105)

    def test_done_rejects_action(self):
        sm = BPStateMachine(Mode.PEAK_3_2, UNIV)
        for h in UNIV[:20]: sm.apply(h)
        with self.assertRaises(IllegalAction):
            sm.apply(UNIV[20])

if __name__ == "__main__":
    unittest.main(verbosity=2)
