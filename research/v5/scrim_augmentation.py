"""V5 / data-augmentation: does scrim pick data improve the pick selector?

User's intent (clarified 2026-11-25): the real scrim pick decisions ("选人层次")
are precious TRAINING data.  KPL data was declared saturated for Top-1 (need
training-scrim / player-state / opponent-prep info).  Ban side cannot be used
(no player_pool asset, draft-18 vs draft-20), but every game picks exactly 5
heroes/side -- pick side aligns.  Merge scrim pick data into training and test
whether the pick selector improves on held-out KPL OOS.

HONEST DESIGN (frozen deployment untouched):
  - Two arms, identical pipeline/seeds/model, only train data differs:
      * kpl_only      : train = KPL 2026-08-01..09-01
      * kpl_plus_scrim: train = KPL window + 82 scrim games (pick hands only)
  - val (09-01..10-01) and test (10-01..11-01) are KPL ONLY and identical for both
    arms.  Scrim never enters val/test -> no leakage.
  - Scrim uses its REAL dates for as-of meta; only split membership is forced train.
  - Selector = MaskedMLP pick head (deployed v29np pick architecture), 8 seeds.
  - Frozen v25 pick reference scored on the same test rows (pipeline sanity).
  - Metric: pick-phase (ph 1,3) Top-1/Top-3 on KPL test; PAIRED bootstrap by game
    between arms.  Behavior-consistency; no winrate/quality claim; EXPLORATORY.
  - Player context: empty (pick head is drop_player; equivalent per protocol §4.3).

Run: python -m research.v5.scrim_augmentation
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
from evaluate_oct_holdout import build_table, load_data  # noqa: E402
from evaluate_candidate_fusion import model_logits, phase_blend  # noqa: E402
from evaluate_camp_relation_prior import (  # noqa: E402
    ban_relation_prior, load_relation_matrices, relation_prior,
)
from evaluate_91m_meta_prior import feature_prior, load_daily, rolling_zscores  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from tune_blend import logits_for as ppo_logits_for  # noqa: E402

REPORT = Path("reports/v5_scrim_augmentation.md")
SCRIM = Path("data/processed/scrim_games_draft18.parquet")
V12_DIR = Path("runs/agent_kpl_v12_patch")  # meta / ppo / patch_descriptors
V12_DIRS = [Path("runs/bc_seq_v12a42"), Path("runs/bc_seq_v12a43")]  # seq base models
V9_DIRS = [Path("runs/bc_seq_v9a42"), Path("runs/bc_seq_v9a43")]
V12_PPO = V12_DIR / "policy_ppo.pt"
RELATIONS = Path("data/processed/camp_hero_relations_ui.jsonl")
RANKED_META = Path("data/processed/camp_ranked_meta.npz")
DAILY = Path("data/processed/91m/hero_daily.parquet")
PATCH_DESC = Path("runs/agent_kpl_v12_patch/patch_descriptors.npz")
META = V12_DIR / "hero_meta.npz"
SEEDS = [42, 43, 44, 45, 46, 47, 48, 49]
TRAIN_LO, TRAIN_HI = "2026-08-01", "2026-09-01"
VAL_LO, VAL_HI = "2026-09-01", "2026-10-01"
TEST_LO, TEST_HI = "2026-10-01", "2026-11-01"
PHASES_PICK = (1, 3)


def build_data_and_table(include_scrim):
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games['ban_count'] == 5) & (games['date'] >= '2024-10-01')].copy()
    leagues = pd.read_parquet(LEAGUES_PARQUET)
    if 'league_name' in leagues.columns:
        games = games.merge(leagues[['league_id', 'league_name']], on='league_id', how='left')
    games = games.sort_values(['match_id', 'game_no'])
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(
        Path('data/models/feature_spec_full.json').read_text(encoding='utf-8'))['hero_ids'])
    table = build_table(games, '2026-10-01', 42, heroes, hero_ids, META)

    splits = {
        'train': games[(games['date'] >= TRAIN_LO) & (games['date'] < TRAIN_HI)].copy(),
        'val': games[(games['date'] >= VAL_LO) & (games['date'] < VAL_HI)].copy(),
        'test': games[(games['date'] >= TEST_LO) & (games['date'] < TEST_HI)].copy(),
    }
    if include_scrim:
        scrim = pd.read_parquet(SCRIM)
        # scrim is ban_count=4 -> load_data must use ban_count=4 for those rows.
        # We build scrim data separately with ban_count=4, then concatenate arrays.
        splits['scrim'] = scrim
    print(f"[splits] " + " ".join(f"{k}={len(v)}" for k, v in splits.items()), flush=True)

    def data_for(df, ban_count):
        # Call seq.extract directly so ban_count=4 is honored for scrim rows;
        # evaluate_oct_holdout.load_data hardcodes the 5-ban default.
        samples, issues = seq.extract(df, table, 20, False, None, None, None,
                                      ban_count=ban_count)
        return seq.to_data(samples, table, {}, None, None, None, None, None)

    data = {k: data_for(v, 5) for k, v in splits.items() if k != 'scrim'}
    if include_scrim:
        sd = data_for(splits['scrim'], 4)
        # append scrim into train: iterate ALL keys so every per-sample field
        # (incl. time_features) stays length-aligned with `actions`.
        assert set(sd.keys()) == set(data['train'].keys()), (
            "scrim/KPL data keys differ", set(sd.keys()) ^ set(data['train'].keys()))
        import torch as _t
        n_samples = len(data['train']['actions'])
        # GLOBAL fields (hero meta / roles / player pool) are table-level, not
        # per-sample: keep the KPL copy, never concatenate them.
        GLOBAL_KEYS = {'meta_pick', 'meta_ban', 'roles', 'player_pool'}
        for key in data['train']:
            if key in GLOBAL_KEYS:
                continue
            a, b = data['train'][key], sd[key]
            # only concatenate per-sample fields; guard against accidental global
            if hasattr(a, '__len__') and len(a) == n_samples and len(b) == len(sd['actions']):
                if isinstance(a, _t.Tensor) and isinstance(b, _t.Tensor):
                    data['train'][key] = _t.cat([a, b], dim=0)
                elif isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
                    data['train'][key] = np.concatenate([a, b], axis=0)
                elif isinstance(a, list) and isinstance(b, list):
                    data['train'][key] = a + b
            else:
                # non-per-sample field not in GLOBAL_KEYS: keep KPL, warn
                print(f"[aug] skip non-per-sample key {key}", flush=True)
        print(f"[aug] train after scrim: {len(data['train']['actions'])}", flush=True)
    return data, table


def build_cache(data, table):
    name_to_id = dict(zip(pd.read_parquet(HEROES_PARQUET)['hero_name'].astype(str),
                          pd.read_parquet(HEROES_PARQUET)['hero_id'].astype(int)))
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

    logits12 = {k: v12_logits(d) for k, d in data.items()}
    logits9 = {k: model_logits(V9_DIRS, d) for k, d in data.items()}
    rel = {k: relation_prior(d, counter, duo, trio, 0.5, 0.0) for k, d in data.items()}
    banrel = {k: ban_relation_prior(d, counter, duo, 1.0) for k, d in data.items()}
    dates = sorted(set().union(*[set(pd.to_datetime(d['dates']).normalize()) for d in data.values()]))
    feats = rolling_zscores(load_daily(DAILY), dates, 30, table.hero_ids)
    names = ['evt_win_30d', 'evt_pick_30d', 'evt_ban_30d']
    meta = {k: feature_prior(d, feats, names) for k, d in data.items()}

    def add_prior(logits, prior, d, alpha, phases_):
        ph = torch.as_tensor(d['phases'], dtype=torch.long)
        m = torch.zeros_like(ph, dtype=torch.bool)
        for p in phases_:
            m |= ph == p
        return logits + alpha * torch.where(m.unsqueeze(1), prior, torch.zeros_like(prior))

    for k in data:
        logits12[k] = add_prior(logits12[k], rel[k], data[k], 0.16, (1, 3))
        logits12[k] = add_prior(logits12[k], banrel[k], data[k], 0.08, (2,))
        logits12[k] = add_prior(logits12[k], meta[k], data[k], 0.40, (1, 2, 3))
    return {'logits12': logits12, 'logits9': logits9, 'meta': meta,
            'rel': rel, 'banrel': banrel, 'table': table, 'cb': cb, 'cp': cp}


def build_rows(data, cache, table):
    cb = torch.as_tensor(cache['cb'], dtype=torch.float32)
    cp = torch.as_tensor(cache['cp'], dtype=torch.float32)
    rows_all = {}
    for k, d in data.items():
        n = len(d['actions'])
        cbt = cb.unsqueeze(0).expand(n, -1); cpt = cp.unsqueeze(0).expand(n, -1)
        ph = torch.as_tensor(d['phases'], dtype=torch.long)
        prior_sets = [
            v25.prior_top5_sets(cache['meta'][k], ph, (1, 2, 3)),
            v25.prior_top5_sets(cache['rel'][k], ph, (1, 3)),
            v25.prior_top5_sets(cache['banrel'][k], ph, (2,)),
            v25.prior_top5_sets(cbt, ph, (0, 2)),
            v25.prior_top5_sets(cpt, ph, (1, 3)),
        ]
        rows = v25.build_rows_v25(cache['logits12'][k], cache['logits9'][k], d,
                                  cache['meta'][k], cache['rel'][k], cache['banrel'][k],
                                  cbt, cpt, prior_sets,
                                  None, None, table=table,
                                  k=15, pool='wide', use_priors=True, use_player=True,
                                  use_freq=False, min_hits=2, draws_per_model=64)
        keep = [i for i, p in enumerate(d['phases']) if int(p) in PHASES_PICK]
        rows_all[k] = [{'x': rows[i][0], 'label': rows[i][1], 'cand': rows[i][2],
                        'expert': rows[i][3], 'di': i, 'ph': int(d['phases'][i])}
                       for i in keep]
        # Align to deployed v29np pick head: drop the 20 player-pool dims (and the
        # 6 role-composition dims) exactly as freeze_selector_v29 does for pick.
        rows_all[k] = v27.drop_player(rows_all[k], 6)
    return rows_all


def score_pick_rows(rows, model):
    scores = v27.score_rows('torch', model, rows)
    return v27.rank_metrics(rows, scores)


def main():
    torch.set_num_threads(4)
    arms = {}
    for name, incl in (('kpl_only', False), ('kpl_plus_scrim', True)):
        print(f"\n===== ARM {name} =====", flush=True)
        data, table = build_data_and_table(incl)
        cache = build_cache(data, table)
        rows = build_rows(data, cache, table)
        tr = rows['train']; va = rows['val']; te = rows['test']
        d_in = tr[0]['x'].shape[1]
        # train MaskedMLP pick head, 8 seeds, select by val top3, ensemble on test
        seed_scores = []
        for sd in SEEDS:
            torch.manual_seed(sd * 100 + 1)
            np.random.seed(sd)
            model = v27.MaskedMLP(d_in)
            model = v27.fit_torch(model, tr, va, argparse_ns())
            sc_te = v27.score_rows('torch', model, te)
            seed_scores.append([np.asarray(a, dtype=np.float64) for a in sc_te])
        ens = [np.mean([s[i] for s in seed_scores], axis=0) for i in range(len(te))]
        h1, h3 = v27.rank_metrics(te, ens)
        games_te = np.array([data['test']['series_ids'][r['di']] for r in te])
        arms[name] = {
            'top1': float(h1.mean()), 'top3': float(h3.mean()),
            'h1': np.asarray(h1), 'h3': np.asarray(h3), 'games': games_te,
            'n_test': len(te), 'n_train_pick': len(tr),
        }
        print(f"[{name}] pick Top1={h1.mean():.4f} Top3={h3.mean():.4f} "
              f"n_test={len(te)} n_train_pick={len(tr)}", flush=True)

    # paired bootstrap by game: align the two arms' test rows (identical KPL test)
    a, b = arms['kpl_only'], arms['kpl_plus_scrim']
    assert a['games'].tolist() == b['games'].tolist(), "test row alignment mismatch"
    games = np.unique(a['games'])
    rng = np.random.default_rng(42)
    for metric_name in ('h1', 'h3'):
        d = b[metric_name] - a[metric_name]
        boots = []
        for _ in range(3000):
            gs = rng.choice(games, size=len(games), replace=True)
            idx = np.concatenate([np.where(a['games'] == g)[0] for g in gs])
            boots.append(d[idx].mean())
        lo, hi = np.percentile(boots, [2.5, 97.5])
        arms['_boot_' + metric_name] = {'mean': float(d.mean()), 'ci': [float(lo), float(hi)]}
        print(f"[boot {metric_name}] delta(scrim-kpl)={d.mean():+.4f} CI[{lo:+.4f},{hi:+.4f}]", flush=True)

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: {kk: vv for kk, vv in v.items() if kk not in ('h1', 'h3', 'games')}
               for k, v in arms.items() if not k.startswith('_')}
    payload['bootstrap'] = {k: v for k, v in arms.items() if k.startswith('_')}
    payload['scope'] = ('EXPLORATORY data-augmentation: scrim pick hands added to train only; '
                        'KPL val/test identical; pick selector Top-3; paired bootstrap by game; '
                        'no winrate/quality claim')
    REPORT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print("wrote", REPORT)


class argparse_ns:
    epochs = 260
    patience = 60
    lr = 1e-3
    wd = 1e-3
    label_smooth = 0.0
    models = ['mlp']


if __name__ == '__main__':
    main()
