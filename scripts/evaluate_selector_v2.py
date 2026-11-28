"""Selector v2: player/opponent-conditioned listwise gate over v9/v12 union.

Train on 2026-07..08, tune the confidence threshold on 2026-09, test on
2026-10.  Candidate features add the acting side's five player pools/forms and
the opponent's pools (denial value for bans).  The selector only overrides v12
when its top-1 margin exceeds a September-tuned threshold.

Controls: feature shuffle, label-shuffle training, no-player ablation, two seeds.
"""

from __future__ import annotations
import os

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from kplbp.env.draft import ROLE_NAMES  # noqa: E402
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, LEAGUES_PARQUET  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from evaluate_candidate_fusion import (  # noqa: E402
    ListwiseSelector,
    model_logits,
    paired,
    phase_blend,
    topk_hits,
    zscore,
)
from evaluate_camp_relation_prior import (  # noqa: E402
    ban_relation_prior,
    load_relation_matrices,
    relation_prior,
)
from evaluate_91m_meta_prior import feature_prior, load_daily, rolling_zscores  # noqa: E402
from evaluate_oct_holdout import build_table, load_data, metrics  # noqa: E402
from train_player_value_asof import POS_ROLE  # noqa: E402
import train_bc_seq as seq  # noqa: E402
from tune_blend import logits_for as ppo_logits_for  # noqa: E402


def player_features(data: dict, table, i: int, c: int) -> list[float]:
    ids = data.get("lineup_ids")
    if ids is None or "player_pool" not in data:
        return [0.0] * 20
    own_ids = ids[i, :5].clamp(min=0)
    opp_ids = ids[i, 5:10].clamp(min=0)
    pool = data["player_pool"]
    own = pool[own_ids]
    opp = pool[opp_ids]
    hero_role = ROLE_NAMES[int(table.role_onehot[c].argmax())]

    def block(rows, role_ids, form_rows):
        shares = rows[:, c].numpy()
        top = rows.argsort(dim=1, descending=True)[:, :3]
        top1 = float((top[:, 0] == c).sum())
        top3 = float((top == c).any(dim=1).sum())
        roles = [POS_ROLE.get(int(r), "") for r in role_ids.tolist()]
        role_match = float(sum(1 for r in roles if r == hero_role))
        if form_rows is None:
            fw = fk = fe = fd = 0.0
        else:
            f = form_rows.numpy()
            fw, fk, fe, fd = float(f[:, 0].mean()), float(f[:, 1].mean()), float(f[:, 4].mean()), float(f[:, 5].mean())
        return [
            float(shares.mean()), float(shares.max()), float(shares.min()),
            top1, top3, role_match, fw, fk, fe, fd,
        ]

    roles = data.get("lineup_roles")
    own_roles = roles[i, :5] if roles is not None else torch.zeros(5, dtype=torch.long)
    opp_roles = roles[i, 5:10] if roles is not None else torch.zeros(5, dtype=torch.long)
    form = data.get("lineup_form")
    own_form = form[i, :5] if form is not None else None
    opp_form = form[i, 5:10] if form is not None else None
    return block(own, own_roles, own_form) + block(opp, opp_roles, opp_form)


def matchup_features(data: dict, table, i: int, c: int, matchup) -> list[float]:
    if matchup is None:
        return [0.0, 0.0]
    side = int(data["sides"][i])
    ph = data["prefix_heroes"][i]
    pk = data["prefix_kind"][i]
    ps = data["prefix_side"][i]
    mask = (pk == 1) & (ps != side) & (ph >= 0)
    opp = ph[mask].tolist()
    role_name = ROLE_NAMES[int(table.role_onehot[c].argmax())]
    ri = matchup["role_index"].get(role_name)
    if ri is None:
        return [0.0, 0.0]
    vals = []
    for h in opp:
        j = matchup["hero_pos"].get(int(h))
        if j is not None and matchup["hero_role"][j] == role_name:
            vals.append(float(matchup["prior"][ri, c, j]))
    if not vals:
        return [0.0, 0.0]
    return [float(np.mean(vals)), float(len(vals)) / 5.0]


def build_rows(logits_a, logits_b, data, meta, rel, ban, table, k=5,
               use_priors=True, use_player=True, matchup=None):
    za, zb = zscore(logits_a, data["mask"]), zscore(logits_b, data["mask"])
    order_a = logits_a.argsort(dim=-1, descending=True)
    order_b = logits_b.argsort(dim=-1, descending=True)
    H = logits_a.shape[1]
    rank_a = torch.empty_like(order_a)
    rank_b = torch.empty_like(order_b)
    rank_a.scatter_(1, order_a, torch.arange(H).expand_as(order_a))
    rank_b.scatter_(1, order_b, torch.arange(H).expand_as(order_b))
    roles = torch.as_tensor(table.role_onehot, dtype=torch.float32)
    meta_pick = torch.as_tensor(table.meta_pick_rate, dtype=torch.float32)
    meta_ban = torch.as_tensor(table.meta_ban_rate, dtype=torch.float32)
    kinds, phases = data["kinds"], data["phases"]
    sides = data["sides"].tolist()
    rows = []
    for i in range(len(data["actions"])):
        cand = sorted(set(order_a[i, :k].tolist()) | set(order_b[i, :k].tolist()))
        if not cand:
            continue
        ph = int(phases[i])
        side = int(sides[i])
        pick = 1.0 if kinds[i] == "pick" else 0.0
        ph_oh = [1.0 if ph == j else 0.0 for j in range(4)]
        side_oh = [1.0 if side == j else 0.0 for j in range(2)]
        feats = []
        for c in cand:
            base = [
                float(za[i, c]), float(zb[i, c]),
                1.0 / (float(rank_a[i, c]) + 1.0), 1.0 / (float(rank_b[i, c]) + 1.0),
                *[float(x) for x in roles[c]],
                float(meta_pick[c]), float(meta_ban[c]),
                *ph_oh, *side_oh, pick,
            ]
            if use_priors:
                base = base[:4] + [float(meta[i, c]), float(rel[i, c]), float(ban[i, c])] + base[4:]
            if use_player:
                base.extend(player_features(data, table, i, c))
            if matchup is not None:
                base.extend(matchup_features(data, table, i, c, matchup))
            feats.append(base)
        expert = int(data["actions"][i])
        label = cand.index(expert) if expert in cand else -1
        rows.append((torch.tensor(feats, dtype=torch.float32), label, cand, expert))
    return rows


def pad_rows(rows):
    n = len(rows)
    d = rows[0][0].shape[1]
    length = max(len(r[0]) for r in rows)
    x = torch.zeros((n, length, d), dtype=torch.float32)
    y = torch.full((n,), -1, dtype=torch.long)
    for i, (xi, yi, _c, _e) in enumerate(rows):
        x[i, : len(xi)] = xi
        y[i] = yi
    return x, y


def train_model(train_rows, val_rows, epochs=260, lr=1e-3):
    rows = [r for r in train_rows if r[1] >= 0]
    if len(rows) < 100:
        return None
    model = ListwiseSelector(rows[0][0].shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    x, y = pad_rows(rows)
    if val_rows:
        vx, vy = pad_rows(val_rows)
    best = (float("inf"), None)
    for epoch in range(epochs):
        model.train()
        scores = model(x)
        loss = F.cross_entropy(scores, y, ignore_index=-1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if val_rows and epoch % 5 == 0:
            model.eval()
            with torch.no_grad():
                vloss = float(F.cross_entropy(model(vx), vy, ignore_index=-1))
            if vloss < best[0]:
                best = (vloss, {k: t.detach().clone() for k, t in model.state_dict().items()})
    if best[1] is not None:
        model.load_state_dict(best[1])
    model.eval()
    return model


def selector_hits(model, rows, shuffle=False):
    h1, h3, margins = [], [], []
    with torch.no_grad():
        for x, _y, cand, expert in rows:
            if shuffle:
                x = x[torch.randperm(len(x))]
            scores = model(x)
            order = scores.argsort(descending=True)
            pred = cand[int(order[0])]
            h1.append(int(pred == expert))
            h3.append(int(expert in [cand[int(j)] for j in order[:3]]))
            margins.append(float(scores[order[0]] - scores[order[1]]) if len(order) > 1 else 0.0)
    return np.asarray(h1), np.asarray(h3), np.asarray(margins)


def gated_hits(model, rows, base_logits, threshold, shuffle=False):
    h1, h3 = [], []
    with torch.no_grad():
        for i, (x, _y, cand, expert) in enumerate(rows):
            if shuffle:
                x = x[torch.randperm(len(x))]
            scores = model(x)
            order = scores.argsort(descending=True)
            margin = float(scores[order[0]] - scores[order[1]]) if len(order) > 1 else 0.0
            if margin >= threshold:
                chosen = [cand[int(j)] for j in order[:3]]
            else:
                bo = base_logits[i].argsort(descending=True)
                chosen = [int(bo[j]) for j in range(3)]
            h1.append(int(chosen[0] == expert))
            h3.append(int(expert in chosen))
    return np.asarray(h1), np.asarray(h3)


def boot_delta(base, after):
    diff = after - base
    rng = np.random.default_rng(0)
    boots = np.asarray([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)])
    return {
        "delta": float(diff.mean()),
        "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
        "base": float(base.mean()),
        "after": float(after.mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v12-dir", type=Path, default=Path("runs/bc_seq_v12a42"))
    ap.add_argument("--v12-dir2", type=Path, default=Path("runs/bc_seq_v12a43"))
    ap.add_argument("--v12-ppo", type=Path, default=Path("runs/agent_kpl_v12_patch/policy_ppo.pt"))
    ap.add_argument("--v9-dir", type=Path, default=Path("runs/bc_seq_v9a42"))
    ap.add_argument("--v9-dir2", type=Path, default=Path("runs/bc_seq_v9a43"))
    ap.add_argument("--meta", type=Path, default=Path("runs/agent_kpl_v12_patch/hero_meta.npz"))
    ap.add_argument("--matchup-prior", type=Path, default=None, help="optional 91m matchup_prior.npz")
    ap.add_argument("--relations", type=Path, default=Path("data/processed/camp_hero_relations_ui.jsonl"))
    ap.add_argument("--daily", type=Path, default=Path("data/processed/91m/hero_daily.parquet"))
    ap.add_argument("--patch-descriptors", type=Path, default=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"))
    ap.add_argument("--raw-games", type=Path, default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    ap.add_argument("--train-start", default="2026-07-01")
    ap.add_argument("--train-end", default="2026-09-01")
    ap.add_argument("--val-start", default="2026-09-01")
    ap.add_argument("--val-end", default="2026-10-01")
    ap.add_argument("--test-start", default="2026-10-01")
    ap.add_argument("--test-end", default="2026-11-01")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--phase", choices=["all", "ban", "pick"], default="all")
    ap.add_argument("--feature-mode", choices=["full", "simple"], default="full")
    ap.add_argument("--out", type=Path, default=Path("reports/selector_v2.json"))
    ap.add_argument("--model-out", type=Path, default=Path("runs/selector_v2.pt"))
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2024-10-01")].copy()
    leagues = pd.read_parquet(LEAGUES_PARQUET)
    if "league_name" in leagues.columns:
        games = games.merge(leagues[["league_id", "league_name"]], on="league_id", how="left")
    games = games.sort_values(["match_id", "game_no"])
    train = games[(games["date"] >= args.train_start) & (games["date"] < args.train_end)].copy()
    val = games[(games["date"] >= args.val_start) & (games["date"] < args.val_end)].copy()
    test = games[(games["date"] >= args.test_start) & (games["date"] < args.test_end)].copy()
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    name_to_id = dict(zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int)))
    table = build_table(games, "2026-10-01", 42, heroes, hero_ids, args.meta)
    lineups_map, player_vocab, player_pool, form_map = seq.build_player_context(args.raw_games, table, "2026-07-01")
    patch_desc = seq.load_patch_descriptors(args.patch_descriptors)
    train_data, _ = load_data(train, table, 20, lineups_map, player_vocab, player_pool, form_map, patch_descriptors=patch_desc)
    val_data, _ = load_data(val, table, 20, lineups_map, player_vocab, player_pool, form_map, patch_descriptors=patch_desc)
    test_data, _ = load_data(test, table, 20, lineups_map, player_vocab, player_pool, form_map, patch_descriptors=patch_desc)

    ppo = DraftPolicy.load(args.v12_ppo)

    def v12_logits(data):
        return phase_blend(ppo_logits_for(ppo, data), model_logits([args.v12_dir, args.v12_dir2], data), data)

    train12, val12, test12 = v12_logits(train_data), v12_logits(val_data), v12_logits(test_data)
    train9 = model_logits([args.v9_dir, args.v9_dir2], train_data)
    val9 = model_logits([args.v9_dir, args.v9_dir2], val_data)
    test9 = model_logits([args.v9_dir, args.v9_dir2], test_data)

    counter, duo, trio, _ = load_relation_matrices(args.relations, table.hero_ids, name_to_id)
    rel_tr = relation_prior(train_data, counter, duo, trio, 0.5, 0.0)
    rel_va = relation_prior(val_data, counter, duo, trio, 0.5, 0.0)
    rel_te = relation_prior(test_data, counter, duo, trio, 0.5, 0.0)
    ban_tr = ban_relation_prior(train_data, counter, duo, 1.0)
    ban_va = ban_relation_prior(val_data, counter, duo, 1.0)
    ban_te = ban_relation_prior(test_data, counter, duo, 1.0)
    dates = sorted(
        set(pd.to_datetime(train_data["dates"]).normalize())
        | set(pd.to_datetime(val_data["dates"]).normalize())
        | set(pd.to_datetime(test_data["dates"]).normalize())
    )
    daily = load_daily(args.daily)
    feats = rolling_zscores(daily, dates, 30, table.hero_ids)
    names = ["evt_win_30d", "evt_pick_30d", "evt_ban_30d"]
    meta_tr = feature_prior(train_data, feats, names)
    meta_va = feature_prior(val_data, feats, names)
    meta_te = feature_prior(test_data, feats, names)

    def add_prior(logits, prior, data, alpha, phases):
        ph = torch.as_tensor(data["phases"], dtype=torch.long)
        mask = torch.zeros_like(ph, dtype=torch.bool)
        for p in phases:
            mask |= ph == p
        return logits + alpha * torch.where(mask.unsqueeze(1), prior, torch.zeros_like(prior))

    def combined(base, rel, ban, meta, data):
        out = add_prior(base, rel, data, 0.16, (1, 3))
        out = add_prior(out, ban, data, 0.08, (2,))
        return add_prior(out, meta, data, 0.40, (1, 2, 3))

    train12 = combined(train12, rel_tr, ban_tr, meta_tr, train_data)
    val12 = combined(val12, rel_va, ban_va, meta_va, val_data)
    test12 = combined(test12, rel_te, ban_te, meta_te, test_data)
    train12_orig, val12_orig, test12_orig = train12, val12, test12

    matchup = None
    if args.matchup_prior is not None:
        z = np.load(args.matchup_prior, allow_pickle=False)
        prior_ids = [int(x) for x in z["hero_ids"].tolist()]
        tpos = {int(h): i for i, h in enumerate(table.hero_ids)}
        matchup = {
            "prior": z["prior_shrunk"] if "prior_shrunk" in z else z["prior"],
            "hero_pos": {h: i for i, h in enumerate(prior_ids)},
            "role_index": {str(r): i for i, r in enumerate(z["role_names"].tolist())},
            "hero_role": [
                ROLE_NAMES[int(table.role_onehot[tpos[h]].argmax())] if h in tpos else ""
                for h in prior_ids
            ],
        }

    def rows(use_priors, use_player):
        return (
            build_rows(train12_orig, train9, train_data, meta_tr, rel_tr, ban_tr, table, use_priors=use_priors, use_player=use_player, matchup=matchup),
            build_rows(val12_orig, val9, val_data, meta_va, rel_va, ban_va, table, use_priors=use_priors, use_player=use_player, matchup=matchup),
            build_rows(test12_orig, test9, test_data, meta_te, rel_te, ban_te, table, use_priors=use_priors, use_player=use_player, matchup=matchup),
        )

    tr_rows, va_rows, te_rows = rows(args.feature_mode == "full", args.feature_mode == "full")
    phase_set = {"all": {0, 1, 2, 3}, "ban": {0, 2}, "pick": {1, 3}}[args.phase]

    def select_phase(rows_in, data):
        mask = np.asarray([int(p) in phase_set for p in data["phases"]], dtype=bool)
        return [r for r, keep in zip(rows_in, mask) if keep], mask

    tr_rows, tr_mask = select_phase(tr_rows, train_data)
    va_rows, va_mask = select_phase(va_rows, val_data)
    te_rows, te_mask = select_phase(te_rows, test_data)
    val12 = val12[torch.as_tensor(va_mask)]
    test12 = test12[torch.as_tensor(te_mask)]
    actions_te = test_data["actions"][torch.as_tensor(te_mask)]

    model = train_model(tr_rows, va_rows)
    h1_te, h3_te, margins_te = selector_hits(model, te_rows)
    h1_va, h3_va, margins_va = selector_hits(model, va_rows)

    # tune confidence threshold on September
    best_t, best_key = 0.0, None
    for t in np.round(np.arange(0.0, 3.01, 0.1), 2):
        v1, v3 = gated_hits(model, va_rows, val12, float(t))
        key = (float(v3.mean()), float(v1.mean()))
        if best_key is None or key > best_key:
            best_key = key
            best_t = float(t)
    g1, g3 = gated_hits(model, te_rows, test12, best_t)
    base1 = topk_hits(test12, actions_te, 1).numpy()
    base3 = topk_hits(test12, actions_te, 3).numpy()

    tr_np, va_np, te_np = rows(args.feature_mode == "full", False)
    tr_np, _ = select_phase(tr_np, train_data)
    va_np, _ = select_phase(va_np, val_data)
    te_np, _ = select_phase(te_np, test_data)
    model_np = train_model(tr_np, va_np)
    nh1, nh3, _ = selector_hits(model_np, te_np)

    # label-shuffle control
    rng = np.random.default_rng(args.seed + 999)
    shuf_rows = []
    for x, y, cand, expert in tr_rows:
        y2 = int(rng.integers(0, len(cand))) if y >= 0 else -1
        shuf_rows.append((x, y2, cand, expert))
    model_shuf = train_model(shuf_rows, va_rows)
    sh1, sh3, _ = selector_hits(model_shuf, te_rows)

    # feature-shuffle control
    fh1, fh3, _ = selector_hits(model, te_rows, shuffle=True)

    result = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "base": {
            "n": int(len(actions_te)),
            "top1": float(base1.mean()),
            "top3": float(base3.mean()),
        },
        "coverage": {
            "val": float(np.mean([r[1] >= 0 for r in va_rows])),
            "test": float(np.mean([r[1] >= 0 for r in te_rows])),
        },
        "val_selector": {"top1": float(h1_va.mean()), "top3": float(h3_va.mean())},
        "test_selector": {"top1": float(h1_te.mean()), "top3": float(h3_te.mean())},
        "threshold": best_t,
        "val_gated": {"top1": float(best_key[1]), "top3": float(best_key[0])},
        "test_gated": {"top1": float(g1.mean()), "top3": float(g3.mean())},
        "no_player": {
            "top1": float(nh1.mean()) if model_np is not None else None,
            "top3": float(nh3.mean()) if model_np is not None else None,
        },
        "label_shuffle": {
            "top1": float(sh1.mean()) if model_shuf is not None else None,
            "top3": float(sh3.mean()) if model_shuf is not None else None,
        },
        "feature_shuffle": {"top1": float(fh1.mean()), "top3": float(fh3.mean())},
        "paired_selector_top1": boot_delta(base1, h1_te),
        "paired_selector_top3": boot_delta(base3, h3_te),
        "paired_gated_top1": boot_delta(base1, g1),
        "paired_gated_top3": boot_delta(base3, g3),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    if model is not None:
        torch.save({"state_dict": model.state_dict(), "input_dim": tr_rows[0][0].shape[1],
                    "use_priors": args.feature_mode == "full",
                    "use_player": args.feature_mode == "full",
                    "threshold": best_t}, args.model_out)
    print(json.dumps({k: result[k] for k in (
        "base", "coverage", "val_selector", "test_selector", "threshold",
        "val_gated", "test_gated", "no_player", "label_shuffle",
        "feature_shuffle", "paired_selector_top1", "paired_selector_top3",
        "paired_gated_top1", "paired_gated_top3",
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
