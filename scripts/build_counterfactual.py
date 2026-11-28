"""Build counterfactual draft-value labels from Tianyuan Zhiyi pair statistics.

For a KPL game with a known 10-hero lineup, we ask: **if one pick were swapped
for another hero in the same lane, would the composition be stronger or weaker
in the current public-match meta?**  The answer is a continuous label

    delta = value(new_hero | context) - value(old_hero | context)

where ``value`` combines the site's same-team (synergy) and opposite-team
(counter) win rates conditioned on the rest of the draft.  These labels can be
used as an auxiliary reward / value target for the BP agent.

Outputs
-------
data/processed/counterfactual_labels.parquet
    battle_id, date, side, position, original_hero_id, candidate_hero_id,
    delta_value, syn_score, cnt_score, n_syn, n_cnt
reports/counterfactual_report.md
    Coverage and sanity statistics (no code changes to the RL training yet).

Usage
-----
    python scripts/build_counterfactual.py --min-picks 10
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

from kplbp.data.tyzy import NAME_TO_POSITION  # noqa: E402
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, PROCESSED_DIR, REPORTS_DIR  # noqa: E402

PAIR_STATS = PROCESSED_DIR / "tyzy_pair_stats.parquet"
SITE_HEROES = PROCESSED_DIR / "tyzy_heroes.parquet"
OUT_LABELS = PROCESSED_DIR / "counterfactual_labels.parquet"
OUT_REPORT = REPORTS_DIR / "counterfactual_report.md"

KPL_ROLE_TO_POS = {
    "对抗路": 0,
    "中路": 1,
    "发育路": 2,
    "打野": 3,
    "游走": 4,
}
POS_NAMES = {0: "对抗路", 1: "中路", 2: "发育路", 3: "打野", 4: "游走"}


# ---------------------------------------------------------------------------
# Position inference
# ---------------------------------------------------------------------------


def build_position_prior(pair_stats: pd.DataFrame) -> dict[int, np.ndarray]:
    """From the site's lane tables, derive P(position | hero) weights."""
    sub = pair_stats[pair_stats["relation"] == "matchup"]
    prior: dict[int, np.ndarray] = {}
    for hero_id, group in sub.groupby("hero_id"):
        weights = np.zeros(5, dtype=float)
        for row in group.itertuples(index=False):
            weights[int(row.position)] += row.n_matches
        if weights.sum() > 0:
            prior[int(hero_id)] = weights / weights.sum()
    return prior


def hero_position_scores(
    hero_ids: list[int],
    kpl_roles: dict[int, str],
    site_prior: dict[int, np.ndarray],
) -> np.ndarray:
    """Score matrix (n_heroes, 5): higher = more likely position."""
    scores = np.full((len(hero_ids), 5), 0.05, dtype=float)
    for i, hid in enumerate(hero_ids):
        role = kpl_roles.get(hid)
        if role in KPL_ROLE_TO_POS:
            scores[i, KPL_ROLE_TO_POS[role]] = 1.0
        prior = site_prior.get(hid)
        if prior is not None:
            scores[i] += 0.5 * prior
    return scores


def assign_positions(hero_ids: list[int], scores: np.ndarray) -> list[int]:
    """Optimal one-to-one hero -> lane assignment (Hungarian algorithm)."""
    rows, cols = linear_sum_assignment(-scores)
    result = [0] * len(hero_ids)
    for row, col in zip(rows, cols):
        result[row] = int(col)
    return result


# ---------------------------------------------------------------------------
# Win-rate lookups
# ---------------------------------------------------------------------------


def build_wr_lookup(pair_stats: pd.DataFrame, relation: str) -> dict[tuple[int, int], tuple[float, int]]:
    sub = pair_stats[
        (pair_stats["relation"] == relation)
        & pair_stats["other_hero_id"].notna()
    ]
    lookup: dict[tuple[int, int], tuple[float, int]] = {}
    for row in sub.itertuples(index=False):
        key = (int(row.hero_id), int(row.other_hero_id))
        n = int(row.n_matches)
        prev = lookup.get(key)
        if prev is None or n > prev[1]:
            lookup[key] = (float(row.win_rate), n)
    return lookup


def context_value(
    hero_id: int,
    teammates: list[int],
    opponents: list[int],
    syn: dict[tuple[int, int], tuple[float, int]],
    cnt: dict[tuple[int, int], tuple[float, int]],
    cap: int = 3000,
) -> tuple[float, float, int, int]:
    """Win-rate-based draft value for ``hero_id`` given the other 9 heroes."""
    syn_num = syn_den = 0.0
    syn_n = 0
    for mate in teammates:
        item = syn.get((hero_id, mate))
        if item is None:
            continue
        wr, n = item
        w = float(min(n, cap))
        syn_num += wr * w
        syn_den += w
        syn_n += n
    cnt_num = cnt_den = 0.0
    cnt_n = 0
    for foe in opponents:
        item = cnt.get((hero_id, foe))
        if item is None:
            continue
        wr, n = item
        w = float(min(n, cap))
        cnt_num += wr * w
        cnt_den += w
        cnt_n += n
    syn_score = syn_num / syn_den if syn_den else 0.5
    cnt_score = cnt_num / cnt_den if cnt_den else 0.5
    # Equal weight on fitting with own team and beating the enemy lane.
    value = 0.5 * syn_score + 0.5 * cnt_score
    return value, syn_score, cnt_score, syn_n, cnt_n


# ---------------------------------------------------------------------------
# Main build
# ---------------------------------------------------------------------------


def build_labels(min_picks: int = 10, min_samples: int = 100, max_games: int | None = None) -> pd.DataFrame:
    games = pd.read_parquet(GAMES_PARQUET)
    kpl_heroes = pd.read_parquet(HEROES_PARQUET)
    pair_stats = pd.read_parquet(PAIR_STATS)
    site_heroes = pd.read_parquet(SITE_HEROES)

    kpl_roles = dict(zip(kpl_heroes.hero_id, kpl_heroes.role))
    site_prior = build_position_prior(pair_stats)
    syn = build_wr_lookup(pair_stats, "synergy")
    cnt = build_wr_lookup(pair_stats, "matchup")

    # Candidate pool: recent KPL meta heroes, mapped to their main lane.
    pool_df = kpl_heroes[kpl_heroes["n_picks_2025_26"] >= min_picks].copy()
    site_ids = set(site_heroes.hero_id.astype(int))
    pool_df = pool_df[pool_df.hero_id.isin(site_ids)]
    candidates_by_pos: dict[int, list[int]] = defaultdict(list)
    for row in pool_df.itertuples(index=False):
        scores = hero_position_scores([int(row.hero_id)], kpl_roles, site_prior)
        pos = int(np.argmax(scores[0]))
        candidates_by_pos[pos].append(int(row.hero_id))
    print("[cf] candidate pool per lane:", {POS_NAMES[k]: len(v) for k, v in sorted(candidates_by_pos.items())})

    recent = games[games["year"] >= 2025].copy()
    if max_games:
        recent = recent.head(max_games)
    print(f"[cf] {len(recent)} KPL games")

    rows: list[dict] = []
    for game in recent.itertuples(index=False):
        for side, pick_ids in (("blue", list(game.picks_blue)), ("red", list(game.picks_red))):
            if len(pick_ids) != 5:
                continue
            scores = hero_position_scores(pick_ids, kpl_roles, site_prior)
            positions = assign_positions(pick_ids, scores)
            pos_to_hero = {pos: pick_ids[i] for i, pos in enumerate(positions)}
            for pos in range(5):
                own = pos_to_hero[pos]
                teammates = [pos_to_hero[q] for q in range(5) if q != pos]
                opponents = list(game.picks_red) if side == "blue" else list(game.picks_blue)
                base, _, _, _, _ = context_value(own, teammates, opponents, syn, cnt)
                for cand in candidates_by_pos[pos]:
                    if cand == own:
                        continue
                    value, syn_score, cnt_score, n_syn, n_cnt = context_value(
                        cand, teammates, opponents, syn, cnt
                    )
                    if n_syn + n_cnt < min_samples:
                        continue
                    rows.append(
                        {
                            "battle_id": game.battle_id,
                            "date": game.date,
                            "side": side,
                            "position": pos,
                            "position_name": POS_NAMES[pos],
                            "original_hero_id": int(own),
                            "candidate_hero_id": int(cand),
                            "original_value": base,
                            "candidate_value": value,
                            "delta_value": value - base,
                            "syn_score": syn_score,
                            "cnt_score": cnt_score,
                            "n_syn": n_syn,
                            "n_cnt": n_cnt,
                        }
                    )
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No counterfactual labels were produced")
    return df


def write_report(df: pd.DataFrame) -> None:
    lines = [
        "# 反事实 BP 价值标签报告",
        "",
        "数据源：天元之弈 `/api/hero/lane-matchups`（近期巅峰赛大盘，30 天窗口）。",
        "",
        f"- 标签行数：**{len(df):,}**",
        f"- 覆盖 KPL 对局：**{df.battle_id.nunique():,}**（2025-2026）",
        f"- 候选替换数 / 位置：{df.groupby('position_name').candidate_hero_id.nunique().to_dict()}",
        "",
        "## delta_value 分布（候选 - 原选择）",
        "",
        "```",
        df.delta_value.describe().to_string(),
        "```",
        "",
        "## 各位置统计",
        "",
        "| 位置 | 标签数 | delta 均值 | delta>0 比例 |",
        "|---|---:|---:|---:|",
    ]
    for pos, g in df.groupby("position_name"):
        lines.append(
            f"| {pos} | {len(g):,} | {g.delta_value.mean():+.4f} | {(g.delta_value > 0).mean():.3f} |"
        )
    lines += [
        "",
        "## 使用说明",
        "",
        "- `delta_value > 0` 表示在该对局上下文中，换成候选英雄在大盘数据里更强。",
        "- 这是**公开赛数据**的统计代理标签，不是 KPL 职业赛的因果结论；",
        "  训练时建议作为辅助 reward / value 目标，而非直接监督微调。",
        "- 样本量列 `n_syn` / `n_cnt` 可用于置信度加权。",
        "",
        "## 数据边界",
        "",
        "- 站点 `match/find` 接口实测：单个阵营 ≤3 英雄时样本充足（3 英雄约 200 场/30 天），",
        "  4-5 英雄组合返回 0 场；`days` 上限为 30。因此**无法直接检索完整 10 人阵容**。",
        "- 本标签改用站点 `/api/hero/lane-matchups` 的成对胜率（每对样本通常 100~28,000 场），",
        "  在 KPL 对局上下文中组合成对胜率，作为反事实价值的统计代理。",
        "- 分路由 KPL 英雄角色表 + 站点对位先验经匈牙利算法唯一分配；",
        "  候选英雄限定为 2025-2026 出场 ≥10 次且站点有数据的英雄。",
        "",
    ]
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-picks", type=int, default=10)
    parser.add_argument("--min-samples", type=int, default=100)
    parser.add_argument("--max-games", type=int, default=None)
    args = parser.parse_args()

    df = build_labels(args.min_picks, args.min_samples, args.max_games)
    df.to_parquet(OUT_LABELS, index=False)
    print(f"[cf] wrote {OUT_LABELS} ({len(df):,} rows)")
    write_report(df)
    print(f"[cf] wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()
