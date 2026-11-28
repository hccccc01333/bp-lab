"""V5 / ban head with REAL KPL player context (correcting an earlier error).

I previously claimed KPL had no prematch_games_raw.jsonl and ban's player dims
were always zero.  WRONG: the file exists in the win-rate-prediction project
(D:/AI数据分析/项目作品集/02-KPL实时胜率预测系统/data/processed/prematch_games_raw.jsonl),
37MB, 9857 games, 9634 (97.7%) with players1/players2 (name, hero_id, position,
KDA, gold).  KPL_SOURCE_ROOT was simply never pointed there.  So ban's player
signal is available on the real KPL side too.

Clean, large-scale, KPL-OOS experiment:
  - data: KPL train 2026-08..09 / val 09..10 / test 10..11 (same as deploy)
  - player context from the REAL archive, as-of pool_cutoff=2026-08-01 (train
    window start -> no future leakage into train; val/test naturally have
    full history by their dates via form_map's point-in-time design)
  - two arms: ban head with ZERO player dims vs REAL player_pool/lineups/form
  - ban phase (0,2), deployed config: wide pool + composition + SetAttention, 8 seeds
  - metric: ban Top-1/Top-3 on KPL test (2026-10, OOS); paired bootstrap by game
  - NO scrim data here -- this isolates whether real player info helps ban at all.

EXPLORATORY; behavior-consistency; no winrate/quality claim.

Run: python -m research.v5.kpl_ban_player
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

from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, LEAGUES_PARQUET  # noqa: E402
import evaluate_selector_v25 as v25  # noqa: E402
import evaluate_selector_v27 as v27  # noqa: E402
import train_bc_seq as seq  # noqa: E402
from evaluate_oct_holdout import build_table  # noqa: E402
from evaluate_selector_v28 import append_composition  # noqa: E402
from evaluate_candidate_fusion import model_logits, phase_blend  # noqa: E402
from evaluate_camp_relation_prior import (  # noqa: E402
    ban_relation_prior, load_relation_matrices, relation_prior,
)
from evaluate_91m_meta_prior import feature_prior, load_daily, rolling_zscores  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from tune_blend import logits_for as ppo_logits_for  # noqa: E402

REPORT = Path('reports/v5_kpl_ban_player.md')
RAW = Path('<external-winrate-project>/data/processed/prematch_games_raw.jsonl')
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
TRAIN_LO, TRAIN_HI = '2026-08-01', '2026-09-01'
VAL_LO, VAL_HI = '2026-09-01', '2026-10-01'
TEST_LO, TEST_HI = '2026-10-01', '2026-11-01'


class Args:
    epochs = 260; patience = 60; lr = 1e-3; wd = 1e-3
    label_smooth = 0.0; models = ['mlp']


def main():
    torch.set_num_threads(4)
    assert RAW.exists(), f'prematch archive missing: {RAW}'
    games_all = pd.read_parquet(GAMES_PARQUET)
    games_all = games_all[(games_all['ban_count'] == 5) & (games_all['date'] >= '2024-10-01')].copy()
    leagues = pd.read_parquet(LEAGUES_PARQUET)
    if 'league_name' in leagues.columns:
        games_all = games_all.merge(leagues[['league_id', 'league_name']], on='league_id', how='left')
    games_all = games_all.sort_values(['match_id', 'game_no'])
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(
        Path('data/models/feature_spec_full.json').read_text(encoding='utf-8'))['hero_ids'])
    table = build_table(games_all, '2026-10-01', 42, heroes, hero_ids, META)

    # REAL KPL player context, as-of train-window start (no future leak into train)
    lineups, vocab, pool, form = seq.build_player_context(RAW, table, TRAIN_LO)
    print(f'[player] vocab={len(vocab)} pool_nonzero={int((pool.sum(1)>0).sum())} '
          f'lineups={len(lineups)} form={len(form)}', flush=True)

    subsets = {}
    for name, lo, hi in (('train', TRAIN_LO, TRAIN_HI),
                         ('val', VAL_LO, VAL_HI), ('test', TEST_LO, TEST_HI)):
        gdf = games_all[(games_all['date'] >= lo) & (games_all['date'] < hi)].copy()
        samples, _ = seq.extract(gdf, table, 20, False, lineups, vocab, form, ban_count=5)
        data = seq.to_data(samples, table, {}, pool, None, None, None, None)
        subsets[name] = data
        print(f'[data] {name}={len(data["actions"])} '
              f'(ban={sum(1 for p in data["phases"] if p in PHASES_BAN)})', flush=True)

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
        rows = v25.build_rows_v25(c['l12'], c['l9'], d, c['meta'], c['rel'], c['ban'],
                                  cbt, cpt, prior_sets, None, None, table,
                                  k=15, pool='wide', use_priors=True,
                                  use_player=use_player, use_freq=False, min_hits=2)
        keep = [i for i, p in enumerate(d['phases']) if int(p) in PHASES_BAN]
        out = [{'x': rows[i][0], 'label': rows[i][1], 'cand': rows[i][2],
                'expert': rows[i][3], 'di': i, 'ph': int(d['phases'][i])} for i in keep]
        # deployed config: append 6 role-composition dims for ban
        out = append_composition(out, d, table)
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
            # deployed ban arch = SetAttentionRanker
            model = v27.SetAttentionRanker(d_in)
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
    payload['scope'] = ('EXPLORATORY: ban head on REAL KPL data with real vs zero player '
                        'context; KPL-OOS test 2026-10; deployed config (wide+composition+attn); '
                        'paired cluster bootstrap by game; no winrate/quality claim.')
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print('wrote', REPORT)


if __name__ == '__main__':
    main()
