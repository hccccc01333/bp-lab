"""Build a point-in-time prematch player archive from the real scrim data.

The ban head needs player context (player_pool / lineups / form).  The KPL
project has NO prematch_games_raw.jsonl at all -- this is the root cause of the
"20x30 and 50x48" ban-head shape error.  But the scrim data's `camp.players[]`
carries exactly the needed raw fields (playerId, heroId, position, KDA, gold):

    position  -> role id (对抗路0/打野1/中路2/发育路3/游走4)
    playerId  -> stable player name (vocab key)
    heroId    -> maps 820/820 into heroes.parquet / 124 spec

We emit KPL-style records so we can reuse seq.build_player_context unchanged.
`date` is the REAL scrim date -> as-of player pools stay point-in-time.

Output: data/processed/scrim_prematch_games.jsonl (from 82 draft-18 games)
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

DB = Path("<scrim-project>/data/training.sqlite3")
OUT = Path("data/processed/scrim_prematch_games.jsonl")
POS2ROLE = {"对抗路": 0, "打野": 1, "中路": 2, "发育路": 3, "游走": 4}


def main():
    con = sqlite3.connect(str(DB))
    out = []
    skipped = 0
    for bid, body in con.execute('SELECT id, body FROM channels'):
        d = json.loads(body)
        bp = d.get('sources', {}).get('camp', {}).get('bp', {})
        if len(bp.get('draftEvents') or []) != 18 or bp.get('ruleProfile') != 'draft-18':
            skipped += 1
            continue
        m = d.get('match', {})
        first = str(bp.get('firstPick', 'left'))
        # camp.players[] uses 'blue'/'red'; draftEvents uses '1'/'2'.
        # team1 = blue (left) side when firstPick=left.
        c2team = {'blue': 'team1', 'red': 'team2'} if first == 'left' \
            else {'blue': 'team2', 'red': 'team1'}
        players = d.get('sources', {}).get('camp', {}).get('players') or []
        sides = {'team1': [], 'team2': []}
        for p in players:
            pid = str(p.get('playerId', ''))
            if not pid:
                continue
            st = p.get('stats', {}) or {}
            rec = {
                'name': pid,  # stable identity key
                'nickname': str(p.get('nickname', '')),
                'position': POS2ROLE.get(str(p.get('position', '')), 5),
                'hero_id': int(p.get('heroId') or 0),
                'kill_num': float(st.get('kills') or 0),
                'assist_num': float(st.get('assists') or 0),
                'death_num': float(st.get('deaths') or 0),
                'hurt_to_hero_total_rate': float(st.get('damage') or 0),
                'gold': float(st.get('gold') or 0),
            }
            sides[c2team[str(p['camp'])]].append(rec)
        if len(sides['team1']) < 5 or len(sides['team2']) < 5:
            skipped += 1
            continue
        winner = str(m.get('winner', ''))
        own_side = 'left' if first == 'left' else 'right'  # team1 is blue(left)
        y = 1.0 if winner == 'left' else (0.0 if winner == 'right' else 0.5)
        out.append({
            'date': str(m.get('date', ''))[:10] or '2026-11-01',
            'match_id': f"SCRIM{str(m.get('gameSeq', bid))}",
            'game_no': 1,
            'y': y,
            'team1_id': 'SCRIM_BLUE',
            'team2_id': 'SCRIM_RED',
            'players1': sides['team1'][:5],
            'players2': sides['team2'][:5],
        })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in out) + '\n', encoding='utf-8')
    print(f"wrote {OUT}: {len(out)} games, {skipped} skipped")
    nplayers = len({p['name'] for r in out for p in r['players1'] + r['players2']})
    print('distinct playerIds:', nplayers)


if __name__ == '__main__':
    main()
