"""Experiment C (EXPLORATORY, user override of the NO-GO gate): per-game greedy
vs series-aware hero-resource search in BO5/BO7.

No outcome simulator and no learned value model is used as a judge; game wins
are sampled by ConstantSimulator(blue_edge=0) so they cannot be mistaken for a
benefit.  Everything reported is a PROXY OBJECTIVE.

See docs/search_experiments_protocol.md.  Never deploy from this experiment.

Usage
-----
    python -I scripts/experiment_search_c.py --n-series 30

Outputs
-------
    reports/search_c_protocol_results.json / .md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kplbp.env.draft import HeroTable, apply_meta_override  # noqa: E402
from kplbp.env.series import make_series  # noqa: E402
from kplbp.env.series_value import game_marginal, series_win_prob  # noqa: E402
from kplbp.env.simulator import ConstantSimulator  # noqa: E402
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET  # noqa: E402
from kplbp.search.proxy_value import ProxyValue, V_AUDIT, V_SEARCH  # noqa: E402


def build_table():
    heroes = pd.read_parquet(HEROES_PARQUET)
    ids = sorted(int(h) for h in json.loads(
        (ROOT / "data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    table = HeroTable.from_frame(heroes, ids)
    apply_meta_override(table, ROOT / "runs/agent_kpl_v12_patch/hero_meta.npz")
    return table


def stakes(score_a: int, score_b: int, wins_needed: int) -> float:
    v = game_marginal([0.5] * (2 * wins_needed - 1), wins_needed,
                      score=(score_a, score_b))
    return float(np.clip(v / 0.25, 0.0, 1.0))


def act(state, team, mode, opponent_style, pv, table, date, w_res, perturb=None):
    ids = list(table.hero_ids)
    mask = state.legal_mask()
    action = str(state.current_action)
    side = state.team_side(team)
    opp_side = "red" if side == "blue" else "blue"
    scores = np.full(len(ids), -1e18)
    own_picks = state.draft.picks(side) if state.draft is not None else []
    opp_picks = state.draft.picks(opp_side) if state.draft is not None else []

    for i in np.flatnonzero(mask):
        h = int(ids[i])
        if action == "ban":
            # ban what the opponent would value most (meta denial)
            v = pv._meta([h], date)
            if mode == "aware" and state.used.get(state.other_team):
                v += 0.5 * float(h in state.used[state.other_team])
        else:
            v = pv.score(own_picks + [h], opp_picks, date, perturb or V_SEARCH)
            if opponent_style == "counter" and mode == "greedy":
                v += 0.3 * float(np.mean([pv._meta([h], date)
                                          for _ in range(1)]))
            if mode == "aware":
                remaining = max(1, 7 - state.game_index + 1)
                opp_cost = max(0.0, pv._meta([h], date)) * remaining * w_res
                v -= opp_cost * (1.0 - stakes(state.score[team],
                                              state.score[state.other_team],
                                              state.max_wins))
        scores[i] = v
    return int(np.argmax(scores))


def run_series(table, pv, bo, date, seed, our_mode, opponent_style, w_res, perturb=None):
    state = make_series(table, ConstantSimulator(blue_edge=0.0), bo=bo,
                        seed=seed, first_blue="A")
    team = "A"
    score_before = []
    while not state.done:
        sb = (state.score[team], state.score[state.other_team])
        idx = act(state, team, our_mode, opponent_style, pv, table, date, w_res, perturb)
        res = state.step(idx)
        if res.game_over:
            ent = state.history[-1]
            blue, red = ent["blue_picks"], ent["red_picks"]
            if state.blue_team == team:
                own, opp = blue, red
            else:
                own, opp = red, blue
            score_before.append(sb)
            yield {
                "game_index": ent["game_index"], "blind": ent["blind"],
                "own": list(own), "opp": list(opp), "score_before": sb,
                "margin_audit": pv.score(list(own), list(opp), date, V_AUDIT),
                "margin_search": pv.score(list(own), list(opp), date, V_SEARCH),
            }


def aggregate(rows, bo, date, pv):
    wins_needed = bo // 2 + 1
    weights = [game_marginal([0.5] * (2 * wins_needed - 1), wins_needed, score=sb)
               for sb in [r["score_before"] for r in rows]]
    margin_sum = float(np.dot(weights, [r["margin_audit"] for r in rows]))
    ps = [1.0 / (1.0 + np.exp(-max(-5.0, min(5.0, r["margin_audit"])))) for r in rows]
    # series_win_prob needs at least need_a+need_b-1 entries; pad remaining
    # games with a neutral 0.5 (explicitly a modeling choice, not a prediction).
    need = 2 * wins_needed - 1
    ps = (ps + [0.5] * need)[:need]
    series_value = float(series_win_prob(ps, wins_needed=wins_needed))
    late = [r for r in rows if r["game_index"] >= 3]
    top20 = {h for h, _ in sorted(
        ((int(h), pv._meta([int(h)], date)) for h in
         {x for r in late for x in r["own"]}), key=lambda kv: -kv[1])[:20]}
    late_high = float(np.mean([sum(1 for h in r["own"] if int(h) in top20)
                               for r in late])) if late else 0.0
    return {"proxy_margin_sum": margin_sum, "proxy_series_value": series_value,
            "late_high_value_count": late_high, "n_games": len(rows)}


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(1, len(a | b))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-series", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--out-prefix", default="reports/search_c_protocol_results")
    args = ap.parse_args()

    table = build_table()
    pv = ProxyValue()
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2025-01-01")
                  & games["bo"].isin([5, 7])].copy()
    series_ids = sorted(games["match_id"].astype(str).unique())
    rng = np.random.default_rng(args.seed)
    if len(series_ids) > args.n_series:
        series_ids = list(np.sort(rng.choice(series_ids, args.n_series, replace=False)))

    records = []
    for si, mid in enumerate(series_ids):
        g = games[games["match_id"].astype(str) == mid].sort_values("game_no")
        bo = int(g["bo"].iloc[0])
        date = str(g["date"].min())[:10]
        first_blue = str(g["blue_team_id"].iloc[0])
        # historical reference of team A (blue in game 1)
        coach_by_game = {}
        for row in g.itertuples(index=False):
            if str(row.blue_team_id) == first_blue:
                coach_by_game[int(row.game_no)] = list(row.picks_blue)
            else:
                coach_by_game[int(row.game_no)] = list(row.picks_red)

        for opponent_style in ("meta", "counter"):
            for w_res in (0.0, 0.5, 1.0):
                runs = {}
                for mode in ("greedy", "aware"):
                    rows = list(run_series(table, pv, bo, date, args.seed + si,
                                           mode, opponent_style, w_res))
                    agg = aggregate(rows, bo, date, pv)
                    agg["jaccard_coach"] = float(np.mean([
                        jaccard(r["own"], coach_by_game.get(r["game_index"], []))
                        for r in rows if not r["blind"]
                    ])) if any(not r["blind"] for r in rows) else 0.0
                    runs[mode] = agg
                records.append({
                    "match_id": mid, "bo": bo, "opponent_style": opponent_style,
                    "w_res": w_res,
                    "greedy": runs["greedy"], "aware": runs["aware"],
                    "aware_minus_greedy_margin": (runs["aware"]["proxy_margin_sum"]
                                                  - runs["greedy"]["proxy_margin_sum"]),
                    "aware_minus_greedy_late": (runs["aware"]["late_high_value_count"]
                                                - runs["greedy"]["late_high_value_count"]),
                })
        if (si + 1) % 10 == 0:
            print(f"[C] {si + 1}/{len(series_ids)} series", flush=True)

    df = pd.DataFrame(records)
    # paired bootstrap by series
    rng = np.random.default_rng(args.seed)
    n = len(df)
    boots = np.array([df["aware_minus_greedy_margin"].to_numpy()[
        rng.integers(0, n, n)].mean() for _ in range(2000)]) if n else np.array([0.0])

    # evaluator-weight perturbation stability (10 draws, one condition only)
    stable = 0
    perturb_trials = 10
    for si, mid in enumerate(series_ids[:10]):
        g = games[games["match_id"].astype(str) == mid].sort_values("game_no")
        bo, date = int(g["bo"].iloc[0]), str(g["date"].min())[:10]
        base = None
        for k in range(perturb_trials):
            prng = np.random.default_rng(args.seed + 7000 * si + k)
            w = {key: val * float(prng.uniform(0.8, 1.2)) for key, val in V_SEARCH.items()}
            a = sum(r["margin_audit"] for r in run_series(table, pv, bo, date,
                                                          args.seed + si, "aware", "meta", 0.5, w))
            q = sum(r["margin_audit"] for r in run_series(table, pv, bo, date,
                                                          args.seed + si, "greedy", "meta", 0.5, w))
            sign = int(a > q)
            stable += int(base is None or sign == base)
            base = sign
    stability = stable / (len(series_ids[:10]) * perturb_trials) if series_ids else 0.0

    summary = {
        "protocol": "docs/search_experiments_protocol.md",
        "override_of": "docs/value_credibility_protocol.md NO-GO",
        "n_series": int(len(series_ids)), "n_condition_records": n,
        "conditions_per_series": 6,
        "simulator": "ConstantSimulator(blue_edge=0) -- wins are NOT a result metric",
        "proxy_search": V_SEARCH, "proxy_audit": V_AUDIT,
        "aware_minus_greedy_margin": float(df["aware_minus_greedy_margin"].mean()) if n else 0.0,
        "margin_ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
        "aware_minus_greedy_late_high_value": float(df["aware_minus_greedy_late"].mean()) if n else 0.0,
        "jaccard_with_coach": {
            m: float(df[m].apply(lambda d: d["jaccard_coach"]).mean()) for m in ("greedy", "aware")
        } if n else {},
        "proxy_series_value": {
            m: float(df[m].apply(lambda d: d["proxy_series_value"]).mean()) for m in ("greedy", "aware")
        } if n else {},
        "perturb_stability": stability,
        "by_condition": {
            f"{style}|{w}": float(df[(df.opponent_style == style) & (df.w_res == w)][
                "aware_minus_greedy_margin"].mean())
            for style in ("meta", "counter") for w in (0.0, 0.5, 1.0)
        } if n else {},
    }
    OUT = ROOT / args.out_prefix
    OUT.parent.mkdir(parents=True, exist_ok=True)
    (ROOT / (args.out_prefix + ".json")).write_text(
        json.dumps({"summary": summary, "records": records}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    lines = [
        "# 实验 C 结果（探索性；不覆盖实验 A 的 NO-GO）",
        "",
        f"> 协议：[docs/search_experiments_protocol.md](../docs/search_experiments_protocol.md)。"
        f"{summary['n_series']} 个 BO5/BO7 大场 × 6 条件（2 对手风格 × 3 资源权重），"
        f"共 {summary['n_condition_records']} 条条件记录。"
        "赛果由 ConstantSimulator(blue_edge=0) 采样，**不是结果指标**。",
        "",
        "## 1. 代理收益（V_AUDIT，按比分 DP 加权）",
        "",
        f"- aware − greedy 代理分：**{summary['aware_minus_greedy_margin']:+.4f}**，"
        f"大场级 bootstrap 95% CI "
        f"[{summary['margin_ci95'][0]:+.4f}, {summary['margin_ci95'][1]:+.4f}]；",
        f"- 辅助指标代理系列赛价值：greedy "
        f"{summary['proxy_series_value']['greedy']:.4f} vs aware "
        f"{summary['proxy_series_value']['aware']:.4f}；",
        "",
        "| 条件（对手风格｜资源权重） | aware − greedy 代理分 |",
        "|---|--:|",
    ]
    for k, v in summary["by_condition"].items():
        lines.append(f"| {k} | {v:+.4f} |")
    lines += [
        "",
        "## 2. 资源一致性与教练偏离",
        "",
        f"- 后期局（第 3 局起）高价值英雄数 aware − greedy："
        f"**{summary['aware_minus_greedy_late_high_value']:+.3f}**；",
        f"- 与历史教练阵容的 Jaccard：greedy "
        f"{summary['jaccard_with_coach']['greedy']:.4f}，aware "
        f"{summary['jaccard_with_coach']['aware']:.4f}（仅描述）。"
        "注意：ConstantSimulator 的赛果与历史不同，模拟系列赛的比分与局数会偏离真实进程，"
        "因此按局号对齐的 Jaccard 天然很低，**不能解释为与教练分歧**。",
        "",
        "## 3. 稳定性",
        "",
        f"- V_SEARCH 权重 ±20% 扰动 10 次后 aware/greedy 代理分排序不变比例："
        f"**{summary['perturb_stability']:.1%}**。",
        "",
        "## 4. 边界",
        "",
        "- 所有数字都是**代理分 / 代理系列赛价值，非真实胜率**；",
        "- 不宣称系列感知优于教练，不宣称胜率提升；",
        "- 部署权重与 serve 脚本未改动；与实验 A 冲突时以 A 为准"
        "（[reports/value_credibility_a.md](value_credibility_a.md)）。",
        "",
    ]
    (ROOT / (args.out_prefix + ".md")).write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[out] {args.out_prefix}.json / .md")


if __name__ == "__main__":
    main()
