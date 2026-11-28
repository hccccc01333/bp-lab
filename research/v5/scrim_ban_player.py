"""V5 / can the scrim BAN data be trained, with real player pool info?

User asked: "ban能不能训练呢？"  KPL side has NO prematch_games_raw.jsonl
anywhere on disk -> ban head's 20 player dims are always zero for KPL.  But the
scrim data's camp.players[] carries real playerId/heroId/position/KDA, which we
converted into a point-in-time prematch archive (scrim_to_prematch.py) and built
a real player_pool/lineups/form (verified: 124 players, all nonzero pools).

So the clean, honest experiment is WITHIN the scrim data:
  - two arms, identical ban data / seeds / model, only player features differ:
      * no_player : player dims zeroed (drop_player-equivalent, ban head still 50d
                    but fed zeros -- mirrors what KPL deployment would see)
      * real_player : real player_pool + lineups + form from scrim
  - split by GAME (cluster): 60 train / 11 val / 11 test, stratified by time.
  - ban head = deployed V29 arch (SetAttentionRanker), 8 seeds, ensemble.
  - metric: ban-phase (ph 0,2) Top-1/Top-3; PAIRED bootstrap by game.
  - player pool built as-of from all 82 scrim games -> mild temporal leakage,
    but IDENTICAL for both arms, so the RELATIVE delta (player vs no-player) is
    still a valid causal comparison.  Honest caveat recorded.

EXPLORATORY; behavior-consistency; no winrate/quality claim; 82 games only.

Run: python -m research.v5.scrim_ban_player
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from research.experiments.preflight import _ensure_project_src
_ensure_project_src()
sys.path.insert(0, str(Path('scripts').resolve()))

import evaluate_selector_v25 as v25  # noqa: E402
import evaluate_selector_v27 as v27  # noqa: E402
import train_bc_seq as seq  # noqa: E402
from evaluate_candidate_fusion import model_logits, phase_blend  # noqa: E402
from evaluate_camp_relation_prior import (  # noqa: E402
    ban_relation_prior, load_relation_matrices, relation_prior,
)
from evaluate_91m_meta_prior import feature_prior, load_daily, rolling_zscores  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from tune_blend import logits_for as ppo_logits_for  # noqa: E402

REPORT = Path('reports/v5_scrim_ban_player.md')
SCRIM_GAMES = Path('data/processed/scrim_games_draft18.parquet')
SCRIM_PRE = Path('data/processed/scrim_prematch_games.jsonl')
V12_DIR = Path('runs/agent_kpl_v12_patch')
V12_DIRS = [Path('runs/bc_seq_v12a42'), Path('runs/bc_seq_v12a43')]
V9_DIRS = [Path('runs/bc_seq_v9a42'), Path('runs/bc_seq_v9a43')]
V12_PPO = V12_DIR / 'policy_ppo.pt'
RELATIONS = Path('data/processed/camp_hero_relations_ui.jsonl')
RANKED_META = Path('data/processed/camp_ranked_meta.npz')
DAILY = Path('data/processed/91m/hero_daily.parquet')
META = V12_DIR / 'hero_meta.npz'
SEEDS = [42, 43, 44, 45, 46, 47, 48, 49]
PHASES_BAN = (0, 2)


class Args:
    epochs = 260; patience = 60; lr = 1e-3; wd = 1e-3
    label_smooth = 0.0; models = ['mlp']


def main():
    torch.set_num_threads(4)
    games_all = pd.read_parquet('data/processed/games.parquet')
    heroes = pd.read_parquet('data/processed/heroes.parquet')
    hero_ids = sorted(int(h) for h in json.loads(
        Path('data/models/feature_spec_full.json').read_text(encoding='utf-8'))['hero_ids'])
    from evaluate_oct_holdout import build_table
    table = build_table(games_all, '2026-10-01', 42, heroes, hero_ids, META)
    games = pd.read_parquet(SCRIM_GAMES)
    print(f'[table] {len(table.hero_ids)} heroes', flush=True)

    # split by game (match_id), TIME-ordered -> 60 train / 11 val / 11 test.
    # Time split is required for a correct point-in-time player pool (random
    # split + full-data pool leaked test heroes into train -> inflated +5pp).
    game_ids = np.array(sorted(
        games['match_id'].unique(),
        key=lambda m: str(games[games['match_id'] == m]['date'].iloc[0])))
    te_games = set(game_ids[-11:])
    va_games = set(game_ids[-22:-11])
    tr_games = set(game_ids[:-22])
    tr_dates = games[games['match_id'].isin(tr_games)]['date'].astype(str)
    pool_cutoff = str(tr_dates.max())[:10]
    print(f'[split] games train={len(tr_games)} val={len(va_games)} test={len(te_games)} '
          f'pool_cutoff={pool_cutoff}', flush=True)

    # point-in-time player context: hero pool only from games BEFORE pool_cutoff;
    # lineups/form use all games (known at draft time) so val/test still get them.
    lineups, vocab, pool, form = seq.build_player_context(
        SCRIM_PRE, table, pool_cutoff)
    print(f'[player] vocab={len(vocab)} pool_nonzero={int((pool.sum(1) > 0).sum())} '
          f'lineups={len(lineups)}', flush=True)

    subsets = {}
    for name, gset in (('train', tr_games), ('val', va_games), ('test', te_games)):
        gdf = games[games['match_id'].isin(gset)].copy()
        samples, _ = seq.extract(gdf, table, 20, False, lineups, vocab, form, ban_count=4)
        data = seq.to_data(samples, table, {}, pool, None, None, None, None)
        subsets[name] = data
        print(f'[data] {name}={len(data["actions"])} decisions '
              f'(ban={sum(1 for p in data["phases"] if p in PHASES_BAN)})', flush=True)

    # cache: logits + priors (player features are added later in build_rows)
    name_to_id = dict(zip(heroes['hero_name'].astype(str), heroes['hero_id'].astype(int)))
    ppo = DraftPolicy.load(V12_PPO)

    def v12_logits(d):
        return phase_blend(ppo_logits_for(ppo, d), model_logits(V12_DIRS, d), d)

    counter, duo, trio, _ = load_relation_matrices(RELATIONS, table.hero_ids, name_to_id)
    ranked = np.load(RANKED_META)
    pos = {int(h): i for i, h in enumerate(ranked['hero_ids'])}
    cb = np.full(len(table.hero_ids), -3.0); cp = np.full(len(table.hero_ids), -3.0)
    for i, h in enumerate(table.hero_ids):
        j = pos.get(int(h))
        if j is not None:
            cb[i] = float(ranked['ban_log_odds'][j]); cp[i] = float(ranked['pick_log_odds'][j])

    # rolling_zscores needs a de-duplicated date list (its output frame is
    # indexed by date; feature_prior does frame.loc[date] per sample). Reuse one
    # global feats table for all splits, exactly like evaluate_selector_v25.
    dates = sorted(set().union(*[
        set(pd.to_datetime(d['dates']).normalize()) for d in subsets.values()]))
    feats = rolling_zscores(load_daily(DAILY), dates, 30, table.hero_ids)
    META_NAMES = ['evt_win_30d', 'evt_pick_30d', 'evt_ban_30d']

    cache = {}
    for k, d in subsets.items():
        l12 = v12_logits(d)
        l9 = model_logits(V9_DIRS, d)
        rel = relation_prior(d, counter, duo, trio, 0.5, 0.0)
        ban = ban_relation_prior(d, counter, duo, 1.0)
        meta = feature_prior(d, feats, META_NAMES)

        def add_prior(logits, prior, alpha, phases_):
            ph = torch.as_tensor(d['phases'], dtype=torch.long)
            m = torch.zeros_like(ph, dtype=torch.bool)
            for p in phases_:
                m |= ph == p
            return logits + alpha * torch.where(m.unsqueeze(1), prior, torch.zeros_like(prior))

        l12 = add_prior(l12, rel, 0.16, (1, 3))
        l12 = add_prior(l12, ban, 0.08, (2,))
        l12 = add_prior(l12, meta, 0.40, (1, 2, 3))
        cache[k] = dict(l12=l12, l9=l9, meta=meta, rel=rel, ban=ban,
                        cb=torch.as_tensor(cb, dtype=torch.float32),
                        cp=torch.as_tensor(cp, dtype=torch.float32))
    print('[cache] done', flush=True)

    def build_rows(k, use_player):
        d = subsets[k]; c = cache[k]
        n = len(d['actions'])
        cbt = c['cb'].unsqueeze(0).expand(n, -1); cpt = c['cp'].unsqueeze(0).expand(n, -1)
        ph = torch.as_tensor(d['phases'], dtype=torch.long)
        prior_sets = [
            v25.prior_top5_sets(c['meta'], ph, (1, 2, 3)),
            v25.prior_top5_sets(c['rel'], ph, (1, 3)),
            v25.prior_top5_sets(c['ban'], ph, (2,)),
            v25.prior_top5_sets(cbt, ph, (0, 2)),
            v25.prior_top5_sets(cpt, ph, (1, 3)),
        ]
        # use_player=False already omits the 20 player dims inside build_rows_v25;
        # do NOT call drop_player again (that would remove real features).
        rows = v25.build_rows_v25(c['l12'], c['l9'], d, c['meta'], c['rel'], c['ban'],
                                  cbt, cpt, prior_sets, None, None, table,
                                  k=15, pool='wide', use_priors=True,
                                  use_player=use_player, use_freq=False, min_hits=2)
        keep = [i for i, p in enumerate(d['phases']) if int(p) in PHASES_BAN]
        out = [{'x': rows[i][0], 'label': rows[i][1], 'cand': rows[i][2],
                'expert': rows[i][3], 'di': i, 'ph': int(d['phases'][i])} for i in keep]
        return out

    arms = {}
    for arm, use_player in (('no_player', False), ('real_player', True)):
        print(f'\n===== ARM {arm} =====', flush=True)
        rows = {k: build_rows(k, use_player) for k in ('train', 'val', 'test')}
        d_in = rows['train'][0]['x'].shape[1]
        tr, va, te = rows['train'], rows['val'], rows['test']
        seed_scores = []
        for sd in SEEDS:
            torch.manual_seed(sd * 100 + v27.PHASE_SEED_OFFSET['ban'])
            np.random.seed(sd)
            model = v27.MaskedMLP(d_in)
            model = v27.fit_torch(model, tr, va, Args())
            seed_scores.append([np.asarray(a, dtype=np.float64)
                                for a in v27.score_rows('torch', model, te)])
        ens = [np.mean([s[i] for s in seed_scores], axis=0) for i in range(len(te))]
        h1, h3 = v27.rank_metrics(te, ens)
        games_te = np.array([subsets['test']['series_ids'][r['di']] for r in te])
        arms[arm] = dict(top1=float(h1.mean()), top3=float(h3.mean()),
                         h1=np.asarray(h1), h3=np.asarray(h3), games=games_te,
                         n_test=len(te), dim=d_in)
        print(f'[{arm}] ban Top1={h1.mean():.4f} Top3={h3.mean():.4f} '
              f'n_test={len(te)} dim={d_in}', flush=True)

    a, b = arms['no_player'], arms['real_player']
    assert a['games'].tolist() == b['games'].tolist()
    games = np.unique(a['games'])
    rng = np.random.default_rng(42)
    boot = {}
    for nm in ('h1', 'h3'):
        d = b[nm] - a[nm]
        bs = []
        for _ in range(3000):
            gs = rng.choice(games, len(games), replace=True)
            bi = np.concatenate([np.where(a['games'] == g)[0] for g in gs])
            bs.append(d[bi].mean())
        lo, hi = np.percentile(bs, [2.5, 97.5])
        boot[nm] = dict(mean=float(d.mean()), ci=[float(lo), float(hi)])
        print(f'[boot {nm}] delta(real-no)={d.mean():+.4f} CI[{lo:+.4f},{hi:+.4f}]', flush=True)

    payload = {k: {kk: vv for kk, vv in v.items() if kk not in ('h1', 'h3', 'games')}
               for k, v in arms.items()}
    payload['bootstrap'] = boot
    payload['scope'] = ('EXPLORATORY: ban head trained purely on 82 scrim games; '
                        'real player pool/lineups/form from scrim camp.players vs all-zero '
                        'player dims; split by game; paired cluster bootstrap; '
                        'no winrate/quality claim; player pool mild temporal leakage '
                        'identical across arms.')
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print('wrote', REPORT)


if __name__ == '__main__':
    main()
