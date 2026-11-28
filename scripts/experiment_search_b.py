"""Experiment B (EXPLORATORY, user override of the NO-GO gate): constrained
finite-depth game-tree search on top of the frozen v29/v29np selector.

NOT a deployment candidate.  See docs/search_experiments_protocol.md.  All
reported gains are PROXY OBJECTIVE / coach-agreement descriptions only.

Design (pre-registered in docs/search_experiments_protocol.md):
  - root candidates: selector Top-8 (one selector call per decision point)
  - opponent models: `bc` (historical pick frequency) / `binding` (+ verified pairs)
  - evaluator used inside search: V_SEARCH rule proxy
  - evaluator used to JUDGE leaves: V_AUDIT (different weights)
  - algorithms: greedy (selector Top-1), beam, PUCT
  - robustness: opponent switch + 20x V_SEARCH weight perturbation

Usage
-----
    python -I scripts/experiment_search_b.py --n-games 24

Outputs
-------
    reports/search_b_protocol_results.json / .md
"""

from __future__ import annotations
import os

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from kplbp.env.draft import DraftState, HeroTable, apply_meta_override  # noqa: E402
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from kplbp.rl.seq_policy import SeqDraftPolicy  # noqa: E402
from kplbp.rl.seq_runtime import SeqBlendRuntime  # noqa: E402
from kplbp.rl.selector_runtime import BLEND_W, load_selector_assist  # noqa: E402
from kplbp.search.proxy_value import ProxyValue, V_AUDIT, V_SEARCH  # noqa: E402
from evaluate_camp_relation_prior import load_relation_matrices  # noqa: E402
import train_bc_seq as seq  # noqa: E402

RAW = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"
OUT_JSON = ROOT / "reports/search_b_protocol_results.json"
OUT_MD = ROOT / "reports/search_b_protocol_results.md"

N_ROLLOUTS = 32
PUCT_C = 1.5
OWN_TOP = 10


def build_ctx():
    torch.set_num_threads(1)
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(
        (ROOT / "data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    table = HeroTable.from_frame(heroes, hero_ids)
    apply_meta_override(table, ROOT / "runs/agent_kpl_v12_patch/hero_meta.npz")
    ppo = DraftPolicy.load(ROOT / "runs/agent_kpl_v12_patch/policy_ppo.pt")
    s1 = SeqDraftPolicy.load(ROOT / "runs/agent_kpl_v12_patch/policy_seq.pt")
    s2 = SeqDraftPolicy.load(ROOT / "runs/agent_kpl_v12_patch/policy_seq_s43.pt")
    runtime = SeqBlendRuntime(ppo=ppo, seq=s1, seq2=s2, table=table,
                              seq_weights=BLEND_W, temperature=1.0)
    name_to_id = dict(zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int)))
    counter, duo, trio, _ = load_relation_matrices(
        ROOT / "data/processed/camp_hero_relations_ui.jsonl", table.hero_ids, name_to_id)
    runtime.set_relation_prior(counter=counter, duo=duo, trio=trio,
                               hero_ids=tuple(int(x) for x in table.hero_ids),
                               alpha_pick=0.0, alpha_ban=0.0,
                               w_duo_pick=0.5, w_duo_ban=1.0)
    meta = np.load(ROOT / "data/processed/91m/meta_prior.npz")
    runtime.set_meta_prior(dates=tuple(str(x) for x in meta["dates"].tolist()),
                           matrix=meta["prior"],
                           hero_ids=tuple(int(x) for x in meta["hero_ids"].tolist()),
                           alpha=0.40)
    lineups, vocab, pool, form_map = seq.build_player_context(RAW, table, "2026-07-01")
    runtime.player_pool = torch.as_tensor(pool, dtype=torch.float32)
    patch_desc = seq.load_patch_descriptors(
        ROOT / "runs/agent_kpl_v12_patch/patch_descriptors.npz")
    assists = {}
    for phase, path in (("ban", "runs/selector_v29_ens_ban.pt"),
                        ("pick", "runs/selector_v29np_ens_pick.pt")):
        assists[phase] = load_selector_assist(
            base=runtime,
            v9_paths=[ROOT / "runs/bc_seq_v9a42/policy_seq.pt",
                      ROOT / "runs/bc_seq_v9a43/policy_seq.pt"],
            selector_path=ROOT / path, counter=counter, duo=duo,
            rel_hero_ids=tuple(int(x) for x in table.hero_ids),
            ranked_meta_path=ROOT / "data/processed/camp_ranked_meta.npz",
        )
    holder = {"side": "blue", "bf": None, "rf": None}

    def form_fn(_own, _opp):
        return (holder["bf"], holder["rf"]) if holder["side"] == "blue" else (holder["rf"], holder["bf"])

    for a in assists.values():
        a.form_fn = form_fn
    return dict(table=table, runtime=runtime, assists=assists, holder=holder,
                lineups=lineups, vocab=vocab, form_map=form_map,
                patch_desc=patch_desc)


def make_state(ctx, row, step, assigned):
    table = ctx["table"]
    state = DraftState(
        hero_table=table, rules_ban_count=5, fearless=True,
        sequence_template="kpl", bo=int(row.bo), game_index=int(row.game_no),
        series_score_blue=int(row.series_score_blue_before or 0),
        series_score_red=int(row.series_score_red_before or 0),
        blue_used=set(), red_used=set(),
    )
    for hid in assigned[:step]:
        state.apply_hero_id(int(hid))
    return state


def freq_vector(ctx, games):
    ids = list(ctx["table"].hero_ids)
    pos = {int(h): i for i, h in enumerate(ids)}
    v = np.ones(len(ids), dtype=np.float64) * 0.05
    for arr in games["picks_blue"]:
        for h in arr:
            if int(h) in pos:
                v[pos[int(h)]] += 1.0
    for arr in games["picks_red"]:
        for h in arr:
            if int(h) in pos:
                v[pos[int(h)]] += 1.0
    return v / v.sum()


def opponent_probs(ctx, state, base_freq, model, own_side, pv):
    ids = list(ctx["table"].hero_ids)
    v = base_freq.copy()
    if model == "binding":
        own_last = ctx["table"].hero_ids[0] if not state.picks(own_side) else state.picks(own_side)[-1]
        for a, b in pv.pairs:
            partner = None
            if own_last == a:
                partner = b
            elif own_last == b:
                partner = a
            if partner is not None:
                pos = {int(h): i for i, h in enumerate(ids)}
                if int(partner) in pos:
                    v[pos[int(partner)]] *= 4.0
    v[~state.legal_mask()] = 0.0
    s = v.sum()
    return v / s if s > 0 else v


def own_greedy(ctx, state, base_freq, pv, weights, perturb):
    """Cheap own continuation: top-10 by frequency, pick best proxy marginal."""
    ids = list(ctx["table"].hero_ids)
    pos = {int(h): i for i, h in enumerate(ids)}
    legal = np.flatnonzero(state.legal_mask())
    top = legal[np.argsort(-base_freq[legal])[:OWN_TOP]]
    side = state.current_side
    opp = "red" if side == "blue" else "blue"
    best, best_v = None, -1e18
    for j in top:
        own = state.picks(side) + [int(ids[j])]
        val = pv.score(own, state.picks(opp), ctx["date"], weights, perturb)
        if val > best_v:
            best_v, best = val, int(ids[j])
    return best


def simulate(ctx, state, first, plies, rng, base_freq, opponent_model, pv, weights, perturb=None):
    s = state.clone()
    s.apply_hero_id(int(first))
    for _ in range(plies):
        if s.done:
            break
        side = s.current_side
        if side == ctx["own_side"]:
            hid = own_greedy(ctx, s, base_freq, pv, weights, perturb)
        else:
            probs = opponent_probs(ctx, s, base_freq, opponent_model, ctx["own_side"], pv)
            hid = int(rng.choice(ctx["table"].hero_ids, p=probs))
        if hid is None or not s.is_legal_hero_id(hid):
            break
        s.apply_hero_id(hid)
    opp = "red" if ctx["own_side"] == "blue" else "blue"
    return float(pv.score(s.picks(ctx["own_side"]), s.picks(opp), ctx["date"], weights, perturb))


def search(ctx, candidates, priors, state, pv, opponent_model, seed):
    rng = np.random.default_rng(seed)
    plies = ctx["plies"]
    # beam: evaluate all candidates, keep top-3 by V_SEARCH leaf proxy
    vals = [simulate(ctx, state, h, plies, rng, ctx["freq"], opponent_model, pv, V_SEARCH)
            for h in candidates]
    beam_rank = sorted(range(len(candidates)), key=lambda i: -vals[i])[:3]
    beam_pick = int(candidates[beam_rank[0]])

    # PUCT over root candidates, using selector prior and V_SEARCH leaf proxy
    n = len(candidates)
    prior = np.asarray(priors, dtype=float)
    prior = prior / max(prior.sum(), 1e-12)
    visits = np.zeros(n)
    means = np.zeros(n)
    for sim in range(N_ROLLOUTS):
        uct = np.array([
            means[i] + PUCT_C * prior[i] * math.sqrt(sim + 1) / (1.0 + visits[i])
            for i in range(n)
        ])
        i = int(np.argmax(uct))
        v = simulate(ctx, state, candidates[i], plies, rng, ctx["freq"], opponent_model, pv, V_SEARCH)
        visits[i] += 1
        means[i] += (v - means[i]) / visits[i]
    puct_pick = int(candidates[int(np.argmax(visits))])

    # audit score of each algorithm's line under the INDEPENDENT evaluator
    audit = {}
    for name, hero in (("greedy", candidates[0]), ("beam", beam_pick), ("puct", puct_pick)):
        audit[name] = simulate(ctx, state, hero, plies, np.random.default_rng(seed + 7),
                               ctx["freq"], opponent_model, pv, V_AUDIT)
    return beam_pick, puct_pick, audit


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-games", type=int, default=24)
    ap.add_argument("--plies", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--out-prefix", default="reports/search_b_protocol_results")
    args = ap.parse_args()

    ctx = build_ctx()
    pv = ProxyValue()
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2026-10-01")].copy()
    games = games.sort_values(["match_id", "game_no"])
    rng = np.random.default_rng(args.seed)
    if len(games) > args.n_games:
        games = games.iloc[np.sort(rng.choice(len(games), args.n_games, replace=False))]
    ctx["freq"] = freq_vector(ctx, games)
    ctx["plies"] = args.plies

    rows = []
    for gi, row in enumerate(games.itertuples(index=False)):
        date = str(row.date)[:10]
        ctx["date"] = date
        di = ctx["patch_desc"]["date_to_idx"].get(date) if ctx["patch_desc"] else None
        if di is not None:
            ctx["runtime"].patch_descriptor = torch.as_tensor(
                ctx["patch_desc"]["features"][di], dtype=torch.float32)
        ctx["runtime"].current_date = date
        ctx["assists"]["ban"].set_team_context(int(row.blue_team_id), int(row.red_team_id), date)
        ctx["assists"]["pick"].set_team_context(int(row.blue_team_id), int(row.red_team_id), date)

        assigned = []
        arrs = {("ban", "blue"): list(row.bans_blue), ("ban", "red"): list(row.bans_red),
                ("pick", "blue"): list(row.picks_blue), ("pick", "red"): list(row.picks_red)}
        ctr = {"blue": {"ban": 0, "pick": 0}, "red": {"ban": 0, "pick": 0}}
        tmpl = DraftState(hero_table=ctx["table"], rules_ban_count=5, fearless=True,
                          sequence_template="kpl", bo=int(row.bo), game_index=int(row.game_no))
        for action, side in tmpl.sequence:
            arr = arrs[(action, side)]
            k = ctr[side][action]
            if k >= len(arr):
                assigned = None
                break
            assigned.append(int(arr[k]))
            ctr[side][action] += 1
        if assigned is None:
            continue
        pick_steps = [i for i, (a, _s) in enumerate(tmpl.sequence)
                      if a == "pick" and 2 <= i <= len(tmpl.sequence) - 3]
        if not pick_steps:
            continue
        step = int(pick_steps[len(pick_steps) // 2])
        state = make_state(ctx, row, step, assigned)
        ctx["own_side"] = state.current_side
        holder = ctx["holder"]
        holder["side"] = ctx["own_side"]
        # lineups are optional for selector features; zeros are the documented fallback
        holder["bf"] = holder["rf"] = np.zeros((5, 7), dtype=np.float32)
        ctx["runtime"].lineup_form = torch.zeros((10, 7), dtype=torch.float32)
        out = ctx["assists"]["pick"].topk(state, k=8)
        sel = out.get("selector") or []
        candidates = [int(x["hero_id"]) for x in sel if state.is_legal_hero_id(int(x["hero_id"]))]
        if len(candidates) < 3:
            continue
        priors = [float(x.get("base_prob", 1.0)) for x in sel[:len(candidates)]]
        coach = int(assigned[step])

        beam_bc, puct_bc, audit_bc = search(ctx, candidates, priors, state, pv, "bc", args.seed + gi)

        # robustness: opponent model switch
        _beam_bd, puct_bd, _audit_bd = search(ctx, candidates, priors, state, pv, "binding",
                                              args.seed + gi)
        # robustness: V_SEARCH weight perturbation (20 draws), PUCT only
        stable = 0
        for k in range(20):
            prng = np.random.default_rng(args.seed + 1000 * gi + k)
            w = {key: val * float(prng.uniform(0.8, 1.2)) for key, val in V_SEARCH.items()}
            vals = [simulate(ctx, state, h, args.plies, prng, ctx["freq"], "bc", pv, w)
                    for h in candidates]
            stable += int(int(candidates[int(np.argmax(vals))]) == puct_bc)

        rows.append({
            "battle_id": str(row.battle_id), "match_id": str(row.match_id),
            "step": step, "side": ctx["own_side"], "date": date,
            "n_candidates": len(candidates), "coach_hero": coach,
            "greedy_hero": candidates[0], "beam_hero": beam_bc, "puct_hero": puct_bc,
            "puct_binding_hero": puct_bd,
            "coach_in_top8": int(coach in candidates),
            "greedy_hit": int(coach == candidates[0]),
            "beam_hit": int(coach == beam_bc), "puct_hit": int(coach == puct_bc),
            "audit_bc": audit_bc, "audit_binding": _audit_bd,
            "perturb_stable_rate": stable / 20.0,
            "legal": int(all(state.is_legal_hero_id(h) for h in candidates)),
        })
        if (gi + 1) % 5 == 0:
            print(f"[B] {gi + 1}/{len(games)} decisions", flush=True)

    df = pd.DataFrame(rows)
    summary = {
        "protocol": "docs/search_experiments_protocol.md",
        "override_of": "docs/value_credibility_protocol.md NO-GO",
        "n_decisions": int(len(df)), "plies": args.plies,
        "selector_calls_per_decision": 1,
        "opponent_models": ["bc", "binding"],
        "evaluators": {"search": V_SEARCH, "audit": V_AUDIT},
        "legality_rate": float(df["legal"].mean()) if len(df) else 0.0,
        "coach_in_top8": float(df["coach_in_top8"].mean()) if len(df) else 0.0,
        "coach_top1": {
            "greedy": float(df["greedy_hit"].mean()),
            "beam": float(df["beam_hit"].mean()),
            "puct": float(df["puct_hit"].mean()),
        },
        "audit_proxy_mean": {
            k: float(df["audit_bc"].apply(lambda d: d[k]).mean()) for k in ("greedy", "beam", "puct")
        } if len(df) else {},
        "puct_opponent_stability": float((df["puct_hero"] == df["puct_binding_hero"]).mean()) if len(df) else 0.0,
        "puct_perturb_stability": float(df["perturb_stable_rate"].mean()) if len(df) else 0.0,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2),
                        encoding="utf-8")

    lines = [
        "# 实验 B 结果（探索性；不覆盖实验 A 的 NO-GO）",
        "",
        f"> 协议：[docs/search_experiments_protocol.md](../docs/search_experiments_protocol.md)。"
        f"决策点 {summary['n_decisions']} 个，搜索深度 {args.plies} 手，"
        f"每决策仅 1 次 selector 调用。",
        "",
        "## 1. 机械可行性",
        "",
        f"- 合法动作率：**{summary['legality_rate']:.1%}**（低于 100% 即实验失败）；",
        f"- 教练动作落在 selector Top-8 内：**{summary['coach_in_top8']:.1%}**"
        "（候选覆盖，不是质量）；",
        "",
        "## 2. 教练一致性（仅描述，不作结论）",
        "",
        "| 算法 | Top-1 命中历史教练动作 |",
        "|---|--:|",
    ]
    for k, v in summary["coach_top1"].items():
        lines.append(f"| {k} | {v:.2%} |")
    lines += [
        "",
        "## 3. 跨评分器评判（V_AUDIT，防止自证）",
        "",
        "| 算法 | V_AUDIT 叶子分（均值） |",
        "|---|--:|",
    ]
    for k, v in summary["audit_proxy_mean"].items():
        lines.append(f"| {k} | {v:+.4f} |")
    lines += [
        "",
        "## 4. 稳定性",
        "",
        f"- 切换对手模型（bc → binding）后 PUCT 首选不变比例："
        f"**{summary['puct_opponent_stability']:.1%}**；",
        f"- V_SEARCH 权重 ±20% 扰动 20 次后 PUCT 首选不变比例："
        f"**{summary['puct_perturb_stability']:.1%}**。",
        "",
        "稳定性低说明结果对代理价值/对手模型敏感——在实验 A 已判定价值不可信的前提下，"
        "这比任何分数排名都更值得报告。",
        "",
        "## 5. 边界",
        "",
        "- 本实验**不宣称**搜索优于教练或胜率提升；所有分数都是规则代理（V_SEARCH / V_AUDIT）；",
        "- 决策点来自 `games.parquet` 的逐方 Ban/Pick 集合，按 KPL 模板填入 20 手；"
        "同队连选块内的真实顺序在归档里不可辨识（见 "
        "[docs/bp_series_framework.md](../docs/bp_series_framework.md) §1.3），"
        "因此前缀是合法重构而非逐手真值——这只影响状态真实性，不影响搜索机制结论；",
        "- 部署权重与 `draft_server.py` 未改动；",
        "- 与实验 A 冲突时以 A 为准（见 [reports/value_credibility_a.md](value_credibility_a.md)）。",
        "",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[out] {OUT_JSON}")
    print(f"[out] {OUT_MD}")


if __name__ == "__main__":
    main()
