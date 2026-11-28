"""Per-(state,candidate) designer-knowledge mechanism value for BP.

Uses ONLY in-repo designer knowledge (no historical win rates):
  * capability matrix 133x19 (data/kb/hero_capabilities_133.csv)
  * official counter/partner edges (data/kb/hero_relations_official.csv)
All edges are hand-curated designer priors (unvalidated) -- never a measured WR.

MV(s,c) = 0.35*SYN + 0.35*CTR + 0.30*GAP, each in [0,1]:
  SYN partner synergy with our already-picked heroes
  CTR counter value vs opponent picks (counters them minus they counter c)
  GAP fill our team's missing capability dimensions

The 542-skill / 80-effect / 16-rule xlsx is unavailable (see docs/FINAL_WRAPUP.md),
so the skill-effect term is NOT included. Terms are logged for interpretability.
"""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CORE = ["前排", "开团", "控制", "保护", "爆发", "持续输出", "消耗", "机动"]


class KBValue:
    def __init__(self, caps_csv: Path | None = None, rel_csv: Path | None = None):
        caps_csv = caps_csv or ROOT / "data/kb/hero_capabilities_133.csv"
        rel_csv = rel_csv or ROOT / "data/kb/hero_relations_official.csv"
        cap = pd.read_csv(caps_csv)
        self.cap = {int(r.hero_id): {k: float(r[k]) for k in CORE}
                    for _, r in cap.iterrows()}
        rel = pd.read_csv(rel_csv)
        self.partner = defaultdict(dict)   # partner[a][b] = 1/rank
        self.counters = defaultdict(dict)  # counters[a][b] = 1/rank (a beats b)
        self.countered_by = defaultdict(dict)
        for _, r in rel.iterrows():
            a, b = int(r.hero_id), int(r.other_id)
            w = 1.0 / max(1, int(r["rank"]))
            if r.relation == "partner":
                self.partner[a][b] = w
                self.partner[b][a] = w
            elif r.relation == "counters":
                self.counters[a][b] = w
                self.countered_by[b][a] = w
            elif r.relation == "countered_by":
                self.countered_by[a][b] = w
                self.counters[b][a] = w

    @staticmethod
    def prefix_picks(data, i):
        """Table positions of both teams' picks before decision i."""
        n = int(data["seq_len"][i])
        heroes = data["prefix_heroes"][i, :n].tolist()
        kinds = data["prefix_kind"][i, :n].tolist()
        sides = data["prefix_side"][i, :n].tolist()
        own = int(data["sides"][i])
        own_picks = [int(h) for h, k, s in zip(heroes, kinds, sides)
                     if int(k) == 1 and int(s) == own]
        opp_picks = [int(h) for h, k, s in zip(heroes, kinds, sides)
                     if int(k) == 1 and int(s) == 1 - own]
        return own_picks, opp_picks

    def term_scores(self, cand_hid, own_hids, opp_hids):
        # SYN
        syn = (np.mean([self.partner.get(o, {}).get(cand_hid, 0.0) for o in own_hids])
               if own_hids else 0.0)
        # CTR in [-1,1] -> [0,1]
        if opp_hids:
            ctr_raw = np.mean([
                self.counters.get(cand_hid, {}).get(e, 0.0)
                - self.countered_by.get(cand_hid, {}).get(e, 0.0)
                for e in opp_hids])
        else:
            ctr_raw = 0.0
        ctr = (ctr_raw + 1.0) / 2.0
        # GAP: fill our missing core capabilities
        cc = self.cap.get(cand_hid, {k: 0.0 for k in CORE})
        if own_hids:
            own_supply = {k: np.mean([self.cap.get(o, {}).get(k, 0.0) for o in own_hids])
                          for k in CORE}
        else:
            own_supply = {k: 0.0 for k in CORE}
        gap = np.mean([cc[k] * (1.0 - own_supply[k]) for k in CORE])
        return {"SYN": float(syn), "CTR": float(ctr), "GAP": float(gap)}

    def value(self, cand_hid, own_hids, opp_hids):
        t = self.term_scores(cand_hid, own_hids, opp_hids)
        return 0.35 * t["SYN"] + 0.35 * t["CTR"] + 0.30 * t["GAP"]

    def lineup_value(self, my_hids, opp_hids):
        """Terminal lineup value = mean per-hero MV (for search nodes)."""
        if not my_hids:
            return 0.0
        return float(np.mean([self.value(c, [h for h in my_hids if h != c], opp_hids)
                              for c in my_hids]))


def attach_kb_to_rows(rows_all, data, table, kb: KBValue):
    """Attach r['kb'] = list of MV floats parallel to r['cand'] (table positions).
    Mutates rows in place so make_splits' shallow dict(r) copy carries it through.
    """
    hero_id_of = {int(i): int(h) for i, h in enumerate(table.hero_ids)}
    prefix_cache = {}
    for pool, rows in rows_all.items():
        for r in rows:
            di = int(r["di"])
            if di not in prefix_cache:
                own_pos, opp_pos = kb.prefix_picks(data, di)
                prefix_cache[di] = ([hero_id_of[p] for p in own_pos],
                                    [hero_id_of[p] for p in opp_pos])
            own, opp = prefix_cache[di]
            r["kb"] = [kb.value(hero_id_of[int(c)], own, opp) for c in r["cand"]]
    return rows_all
