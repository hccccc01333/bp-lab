"""Build decision-level dataset for the style-imitation MoE.

For every PICK decision in an ordered bp_list, record:
  - state: own/opp picked style counts so far, own/opp banned counts,
           pick position, game index, score-before
  - team / coach identity (routing keys)
  - target: the train_style (division of labour) of the actually picked hero

Why style, not hero: prior analyses showed team/coach hero pools drift faster
than between-team differences, but division-of-labour style is extremely stable
(within-team corr 0.968).  So the imitation target that can carry a team-specific
expert is the STYLE, not the hero.

Output: data/processed/style_moe_decisions.parquet
"""
from __future__ import annotations
import os

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HISTORY = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/history"
OUT = ROOT / "data/processed/style_moe_decisions.parquet"
STYLES = sorted(["战边", "坦边", "刺野", "战野", "坦野", "法核", "工具人",
                 "呆射", "游射", "开团辅", "保护辅", "功能辅"])


def main() -> None:
    smap = {int(r.hero_id): str(r.train_style)
            for r in pd.read_csv(ROOT / "data/kb/hero_roles_133.csv").itertuples()}
    games = pd.read_parquet(ROOT / "data/processed/games.parquet")
    games = games[games["ban_count"] == 5]
    blue_of = {(str(r.match_id), int(r.game_no)): str(r.blue_team_id)
               for r in games.itertuples(index=False)}
    dates = {str(r.match_id): str(r.date)[:10] for r in games.itertuples(index=False)}
    meta_of = {(str(r.match_id), int(r.game_no)): (int(r.league_id), str(r.stage), float(r.elo_diff_blue))
               for r in games.itertuples(index=False)}
    # patch from calendar
    z = np.load(ROOT / "data/processed/patch_calendar.npz", allow_pickle=True)
    patch_of = dict(zip(z["dates"].tolist(), z["patch_id"].tolist()))

    # team name lookup for coach mapping
    team_name = {}
    for r in games.itertuples(index=False):
        team_name[str(r.blue_team_id)] = str(r.blue_team)
        team_name[str(r.red_team_id)] = str(r.red_team)

    files = [f for f in glob.glob(str(HISTORY / "**" / "*.json"), recursive=True) if "matches" in f]
    rows = []
    for f in files:
        try:
            d = json.loads(Path(f).read_text(encoding="utf-8"))
        except Exception:
            continue
        mid = str(d.get("match", {}).get("match_id", ""))
        if dates.get(mid, "") < "2024-10-01":
            continue
        c1 = str(d["match"]["camp1"]["team_id"])
        c2 = str(d["match"]["camp2"]["team_id"])
        score = [0, 0]
        for b in d.get("battles", []):
            bp = b.get("bp_list", [])
            if not bp:
                continue
            seq = int(b.get("battle_seq", 0))
            bt = blue_of.get((mid, seq))
            if bt is None:
                continue
            blue_camp = 1 if c1 == bt else 2
            own = {1: [], 2: []}   # picked style ids
            bans = {1: 0, 2: 0}
            for step in bp:
                camp = int(step.get("camp", 1))
                if int(step.get("is_ban_or_pick", 0)) != 1:
                    bans[camp] += 1
                    continue
                hero = int(step.get("hero_id", 0))
                st = smap.get(hero, "?")
                if st not in STYLES:
                    continue
                opp = 3 - camp
                ocounts = np.zeros(len(STYLES)); pcounts = np.zeros(len(STYLES))
                for j, s in enumerate(STYLES):
                    ocounts[j] = own[camp].count(s)
                    pcounts[j] = own[opp].count(s)
                team = c1 if camp == 1 else c2
                opp_team = c2 if camp == 1 else c1
                league, stage, elo_b = meta_of.get((mid, seq), (0, "", 0.0))
                ds = dates[mid]
                rec = {"mid": mid, "seq": seq, "date": ds,
                       "team": team, "opp_team": opp_team, "team_name": team_name.get(team, ""),
                       "league_id": league, "stage": stage, "patch": patch_of.get(ds, -1),
                       "elo_side": elo_b if camp == blue_camp else -elo_b,
                       "side": "blue" if camp == blue_camp else "red",
                       "pick_pos": min(len(own[camp]), 4),
                       "game_index": seq, "score_diff": score[0] - score[1]
                                        if camp == blue_camp else score[1] - score[0],
                       "opp_bans": bans[opp], "own_bans": bans[camp],
                       "picked_heroes": "|".join(str(int(step['hero_id'])) for step in bp
                                                 if int(step.get('is_ban_or_pick', 0)) == 1
                                                 and int(step.get('camp', 1)) == camp),
                       "target_style": st, "target_hero": hero}
                for j, s in enumerate(STYLES):
                    rec[f"own_{s}"] = ocounts[j]
                    rec[f"opp_{s}"] = pcounts[j]
                rows.append(rec)
                own[camp].append(st)
            wc = int(b.get("win_camp", 0))
            if wc in (1, 2):
                score[wc - 1] += 1
    df = pd.DataFrame(rows)
    # attach coach via shared mapper
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from coach_map import load_coach_map
    coach = load_coach_map()
    by_team = {t: sub for t, sub in coach.groupby("team")}
    def cmap(tn, ds):
        sub = by_team.get(str(tn))
        if sub is None: return None
        m = sub[(sub.valid_from <= ds) & (ds <= sub.valid_to)]
        return m.sort_values("valid_from").iloc[-1]["coach_id"] if len(m) else None
    df["coach"] = [cmap(tn, pd.Timestamp(ds)) for tn, ds in zip(df.team_name, df.date)]
    df.to_parquet(OUT, index=False)
    print(f"[data] decisions={len(df)} teams={df.team.nunique()} coaches={df.coach.nunique()} "
          f"styles={df.target_style.nunique()}")
    print(f"[data] date range {df.date.min()} - {df.date.max()}")
    print(f"[data] pick_pos dist {df.pick_pos.value_counts().sort_index().to_dict()}")
    print(f"[data] wrote {OUT}")


if __name__ == "__main__":
    main()
