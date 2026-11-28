"""Convert the 84 real scrim draft-18 games into the KPL `games.parquet` schema.

User's intent (clarified): the scrim pick decisions are precious TRAINING data.
The ban side cannot be used (no player_pool asset), but every game picks exactly
5 heroes per side -- the pick side aligns with the KPL training pipeline.  Convert
each game's `draftEvents` (18 ordered steps: ban1/pick1/ban2/pick2, camp, hero id)
into the one-row-per-game format that `seq.extract` consumes, so scrim pick data
can be merged with KPL data for training.

Schema mirrors data/processed/games.parquet (48 cols).  We fill only what
`seq.extract` / `build_rows_v25` need plus identity columns; unknown fields get
neutral placeholders.  camp 1=blue(left), 2=red(right).  hero id from the
training.sqlite3 banSlots/pickSlots (id field) -- authoritative, no name fuzzy.

Output: data/processed/scrim_games_draft18.parquet  (NOT the source DB; read-only)
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

DB = Path("<scrim-project>/data/training.sqlite3")
OUT = Path("data/processed/scrim_games_draft18.parquet")
REQ = Path("data/processed/games.parquet")


def main():
    ref = pd.read_parquet(REQ)
    cols = list(ref.columns)
    # draftEvents carry only hero NAMES -> map via the 133 hero table (same id
    # space as KPL games.parquet).  Note: hero names here include variants like
    # "元流之子(辅助)"; unmapped names are counted and the game is skipped.
    hdf = pd.read_csv("data/kb/hero_roles_133.csv")
    name2id = {str(r.hero_name): int(r.hero_id) for r in hdf.itertuples()}
    con = sqlite3.connect(str(DB))
    rows = []
    skipped = 0
    for bid, body in con.execute('SELECT id, body FROM channels'):
        import json
        d = json.loads(body)
        bp = d.get('sources', {}).get('camp', {}).get('bp', {})
        de = bp.get('draftEvents') or []
        if len(de) != 18 or bp.get('ruleProfile') != 'draft-18':
            skipped += 1
            continue
        m = d.get('match', {})
        first = str(bp.get('firstPick', 'left'))
        c2s = {'1': 'blue', '2': 'red'} if first == 'left' else {'1': 'red', '2': 'blue'}
        blue_bans, red_bans, blue_picks, red_picks = [], [], [], []
        heroes_by_side = {'blue': [], 'red': []}
        camp_of = {}
        bad = False
        for e in de:
            hid = name2id.get(str(e['hero']))
            if hid is None:
                bad = True
                break
            side = c2s[str(e['camp'])]
            if e['action'] == 'ban':
                (blue_bans if side == 'blue' else red_bans).append(hid)
            else:
                (blue_picks if side == 'blue' else red_picks).append(hid)
                heroes_by_side[side].append(hid)
                camp_of[hid] = side
        if bad or len(blue_bans) != 4 or len(red_bans) != 4 or len(blue_picks) != 5 or len(red_picks) != 5:
            skipped += 1
            continue
        winner = str(m.get('winner', ''))
        scores = m.get('scores', {}) or {}
        bl = scores.get('left'); rr = scores.get('right')
        blue_win = 1.0 if (winner == 'left') else (0.0 if winner == 'right' else 0.5)
        date = str(m.get('date', ''))[:10] or '2026-11-01'
        gseq = str(m.get('gameSeq', bid))
        row = {c: None for c in cols}
        row.update({
            'battle_id': f"scrim-{gseq}",
            'match_id': f"SCRIM{gseq}",
            'date': pd.Timestamp(date),
            'year': int(date[:4]) if date[:4].isdigit() else 2026,
            'league_id': 'SCRIM',
            'stage': 'training',
            'bo': 1,
            'game_no': 1,
            'game_index': 1,
            'series_score1_before': 0, 'series_score2_before': 0,
            'series_score_blue_before': 0, 'series_score_red_before': 0,
            'prev_game_win1': np.nan,
            'team1_id': 'SCRIM_BLUE', 'team1': 'ScrimBlue',
            'team2_id': 'SCRIM_RED', 'team2': 'ScrimRed',
            'team1_win': blue_win,
            'blue_win': blue_win,
            'blue_is_team1': True,
            'blue_team_id': 'SCRIM_BLUE', 'blue_team': 'ScrimBlue',
            'red_team_id': 'SCRIM_RED', 'red_team': 'ScrimRed',
            'first_pick_team1': (first == 'left'),
            'last_pick_team1': bool(m.get('ownSide') == 'left'),
            'blue_has_first_pick': (first == 'left'),
            'ban_count': 4,
            'picks_blue': np.array(blue_picks, dtype=np.int64),
            'picks_red': np.array(red_picks, dtype=np.int64),
            'picks_blue_names': np.array([''] * 5, dtype=object),
            'picks_red_names': np.array([''] * 5, dtype=object),
            'bans_blue': np.array(blue_bans, dtype=np.int64),
            'bans_red': np.array(red_bans, dtype=np.int64),
            'bans_blue_names': np.array([''] * 4, dtype=object),
            'bans_red_names': np.array([''] * 4, dtype=object),
            'winner_id': None,
            'elo1_pre': np.nan, 'elo2_pre': np.nan, 'elo_diff': np.nan,
            'games_team1_wins': 0, 'games_team2_wins': 0,
            'decided_on_game7': False,
            'elo_blue': np.nan, 'elo_red': np.nan, 'elo_diff_blue': np.nan,
            'blue_is_favorite': False,
        })
        rows.append(row)
    out = pd.DataFrame(rows, columns=cols)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False)
    print(f"wrote {OUT}: {len(out)} games, {skipped} skipped")
    print("ban_count dist:", out['ban_count'].value_counts().to_dict())
    print("pick lens:", set(len(r) for r in out['picks_blue']), set(len(r) for r in out['picks_red']))
    print("blue_win dist:", out['blue_win'].value_counts(dropna=False).to_dict())


if __name__ == "__main__":
    main()
