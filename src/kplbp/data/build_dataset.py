"""Build the clean KPL draft dataset used by the simulator and RL environment.

Inputs (read-only, from the KPL Insight project)
------------------------------------------------
* ``prematch_games_raw.jsonl``: one record per game, 2020-03 .. 2026-10.
  Each record has ``picks1``/``picks2`` (5 each) and ``bans1``/``bans2``.
* ``prematch_series_raw.csv``: one record per series, 2019-03 .. 2026-11,
  with the final series winner (including BO7 game 7, which is absent from
  the game-level file).
* ``leagues.json``: league id -> name / dates.
* ``players.csv``: 2026 player-level rows, used only to derive hero roles.

Outputs
-------
* ``games.parquet``: flat game table with list columns of hero ids.
* ``series.parquet``: series table with pre-series Elo and final winner.
* ``heroes.parquet``: hero dictionary and pick/ban frequencies.
* ``leagues.parquet``: league metadata and observed ban count.
* ``reports/data_audit.{json,md}``: reproducible data audit.

Design notes
------------
The source interface uses ``camp1`` as the blue / first-pick side.  In 9,857
games the identity ``camp1 == first-pick side`` holds except for two rows,
which are flagged instead of silently fixed.

KPL uses a per-team, series-wide "global BP" restriction for games 1-6:
a team cannot pick a hero it has already picked earlier in the same series.
Cross-team reuse is allowed, bans reset every game, and BO7 game 7
(巅峰对决) is a blind pick with no bans and no restriction.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..paths import (
    AUDIT_JSON,
    AUDIT_MD,
    GAMES_PARQUET,
    HEROES_PARQUET,
    LEAGUES_PARQUET,
    PROCESSED_DIR,
    SERIES_PARQUET,
    SOURCE_GAMES,
    SOURCE_LEAGUES,
    SOURCE_PLAYERS,
    SOURCE_SERIES,
    ensure_dirs,
)

# ---------------------------------------------------------------------------
# Low-level readers
# ---------------------------------------------------------------------------


def iter_jsonl(path: Path):
    """Read a UTF-8-BOM JSONL file, one JSON object per line."""
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def _hero_ids(items: list[dict] | None) -> list[int]:
    return [int(x["hero_id"]) for x in (items or [])]


def _hero_names(items: list[dict] | None) -> list[str]:
    return [str(x["hero_name"]) for x in (items or [])]


# ---------------------------------------------------------------------------
# Games
# ---------------------------------------------------------------------------


def load_games(path: Path = SOURCE_GAMES) -> pd.DataFrame:
    rows: list[dict] = []
    for d in iter_jsonl(path):
        camp1_is_team1 = bool(d["camp1_is_team1"])
        first_pick_team1 = bool(d["first_pick_team1"])
        # camp1 is the blue side; in this dataset blue also has first pick.
        blue_is_team1 = camp1_is_team1
        team1_id = str(d["team1_id"])
        team2_id = str(d["team2_id"])
        blue_team_id = team1_id if blue_is_team1 else team2_id
        red_team_id = team2_id if blue_is_team1 else team1_id
        blue_team = d["team1"] if blue_is_team1 else d["team2"]
        red_team = d["team2"] if blue_is_team1 else d["team1"]
        team1_win = int(d["y"])
        blue_win = team1_win if blue_is_team1 else 1 - team1_win

        s1 = d.get("series_score1_before")
        s2 = d.get("series_score2_before")
        if s1 is None or s2 is None:
            s1, s2 = 0, 0
        blue_score_before = int(s1) if blue_is_team1 else int(s2)
        red_score_before = int(s2) if blue_is_team1 else int(s1)

        bans1 = d.get("bans1") or []
        bans2 = d.get("bans2") or []
        game_index = d.get("series_game_index") or d.get("game_no") or 0

        rows.append(
            {
                "battle_id": d["battle_id"],
                "match_id": str(d["match_id"]),
                "date": d["date"],
                "year": int(d["year"]),
                "league_id": str(d["league_id"]),
                "stage": d.get("stage"),
                "bo": int(d.get("bo") or 0),
                "game_no": int(d.get("game_no") or 0),
                "game_index": int(game_index),
                "series_score1_before": int(s1),
                "series_score2_before": int(s2),
                "series_score_blue_before": blue_score_before,
                "series_score_red_before": red_score_before,
                "prev_game_win1": d.get("prev_game_win1"),
                "team1_id": team1_id,
                "team1": d["team1"],
                "team2_id": team2_id,
                "team2": d["team2"],
                "team1_win": team1_win,
                "blue_win": blue_win,
                "blue_is_team1": blue_is_team1,
                "blue_team_id": blue_team_id,
                "blue_team": blue_team,
                "red_team_id": red_team_id,
                "red_team": red_team,
                "first_pick_team1": first_pick_team1,
                "last_pick_team1": bool(d.get("last_pick_team1")),
                "blue_has_first_pick": bool(first_pick_team1 == blue_is_team1),
                "ban_count": len(bans1),
                "picks_blue": _hero_ids(d.get("picks1") if blue_is_team1 else d.get("picks2")),
                "picks_red": _hero_ids(d.get("picks2") if blue_is_team1 else d.get("picks1")),
                "picks_blue_names": _hero_names(
                    d.get("picks1") if blue_is_team1 else d.get("picks2")
                ),
                "picks_red_names": _hero_names(
                    d.get("picks2") if blue_is_team1 else d.get("picks1")
                ),
                "bans_blue": _hero_ids(bans1 if blue_is_team1 else bans2),
                "bans_red": _hero_ids(bans2 if blue_is_team1 else bans1),
                "bans_blue_names": _hero_names(bans1 if blue_is_team1 else bans2),
                "bans_red_names": _hero_names(bans2 if blue_is_team1 else bans1),
            }
        )

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.sort_values(["date", "match_id", "game_index"]).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Series + Elo
# ---------------------------------------------------------------------------


def load_series(path: Path = SOURCE_SERIES) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        dtype={"match_id": str, "team1_id": str, "team2_id": str, "league_id": str},
    )
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["year"] = df["year"].astype(int)
    df["bo"] = df["bo"].astype(int)
    df["y"] = df["y"].astype(int)
    df["battle_count"] = pd.to_numeric(df.get("battle_count"), errors="coerce").fillna(0).astype(int)
    df = df.sort_values(["date", "match_id"]).reset_index(drop=True)
    return df


def add_elo(series: pd.DataFrame, k: float = 24.0, base: float = 1500.0) -> pd.DataFrame:
    """Pre-series Elo, updated once per series.

    Only series results are used, so the rating entering a series never sees
    any game inside that series.  2019 series are included even though the
    game-level archive starts in 2020: they are useful prior information.
    """
    ratings: dict[str, float] = {}
    elo1_pre: list[float] = []
    elo2_pre: list[float] = []
    expected: list[float] = []
    elo1_post: list[float] = []
    elo2_post: list[float] = []

    for row in series.itertuples(index=False):
        t1, t2 = row.team1_id, row.team2_id
        r1 = ratings.get(t1, base)
        r2 = ratings.get(t2, base)
        e1 = 1.0 / (1.0 + 10.0 ** ((r2 - r1) / 400.0))
        result = float(row.y)
        new1 = r1 + k * (result - e1)
        new2 = r2 - k * (result - e1)
        ratings[t1] = new1
        ratings[t2] = new2
        elo1_pre.append(r1)
        elo2_pre.append(r2)
        expected.append(e1)
        elo1_post.append(new1)
        elo2_post.append(new2)

    out = series.copy()
    out["elo1_pre"] = elo1_pre
    out["elo2_pre"] = elo2_pre
    out["elo_expected"] = expected
    out["elo1_post"] = elo1_post
    out["elo2_post"] = elo2_post
    out["elo_diff"] = out["elo1_pre"] - out["elo2_pre"]
    return out


def attach_series_to_games(games: pd.DataFrame, series: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "match_id",
        "winner_id",
        "elo1_pre",
        "elo2_pre",
        "elo_diff",
        "games_team1_wins",
        "games_team2_wins",
        "decided_on_game7",
    ]
    out = games.merge(series[cols], on="match_id", how="left", validate="many_to_one")

    out["elo_blue"] = np.where(out["blue_is_team1"], out["elo1_pre"], out["elo2_pre"])
    out["elo_red"] = np.where(out["blue_is_team1"], out["elo2_pre"], out["elo1_pre"])
    out["elo_diff_blue"] = out["elo_blue"] - out["elo_red"]
    out["blue_is_favorite"] = (out["elo_diff_blue"] > 0).astype(int)
    return out


# ---------------------------------------------------------------------------
# Heroes
# ---------------------------------------------------------------------------


def _hero_role_map(players_path: Path) -> dict[int, str]:
    if not players_path.exists():
        return {}
    p = pd.read_csv(players_path, usecols=["hero_id", "position_desc"])
    p = p.dropna(subset=["hero_id", "position_desc"])
    p["hero_id"] = p["hero_id"].astype(int)
    modes = p.groupby("hero_id")["position_desc"].agg(lambda s: s.mode().iloc[0])
    return {int(k): str(v) for k, v in modes.items()}


def load_heroes(games: pd.DataFrame, players_path: Path = SOURCE_PLAYERS) -> pd.DataFrame:
    picks: Counter[int] = Counter()
    bans: Counter[int] = Counter()
    names: dict[int, str] = {}
    first_year: dict[int, int] = {}
    last_year: dict[int, int] = {}
    picks_2526: Counter[int] = Counter()
    games_2526 = 0

    for row in games.itertuples(index=False):
        year = row.year
        for hid, name in zip(row.picks_blue, row.picks_blue_names):
            picks[hid] += 1
            names[hid] = name
            first_year[hid] = min(first_year.get(hid, year), year)
            last_year[hid] = max(last_year.get(hid, year), year)
            if year >= 2025:
                picks_2526[hid] += 1
        for hid, name in zip(row.picks_red, row.picks_red_names):
            picks[hid] += 1
            names[hid] = name
            first_year[hid] = min(first_year.get(hid, year), year)
            last_year[hid] = max(last_year.get(hid, year), year)
            if year >= 2025:
                picks_2526[hid] += 1
        for hid, name in zip(row.bans_blue, row.bans_blue_names):
            bans[hid] += 1
            names[hid] = name
            first_year[hid] = min(first_year.get(hid, year), year)
            last_year[hid] = max(last_year.get(hid, year), year)
        for hid, name in zip(row.bans_red, row.bans_red_names):
            bans[hid] += 1
            names[hid] = name
            first_year[hid] = min(first_year.get(hid, year), year)
            last_year[hid] = max(last_year.get(hid, year), year)
        if year >= 2025:
            games_2526 += 1

    roles = _hero_role_map(players_path)
    n_games = len(games)
    rows = []
    for hid in sorted(names):
        rows.append(
            {
                "hero_id": hid,
                "hero_name": names[hid],
                "role": roles.get(hid, "unknown"),
                "n_picks": int(picks[hid]),
                "n_bans": int(bans[hid]),
                "pick_rate": picks[hid] / max(1, n_games),
                "ban_rate": bans[hid] / max(1, n_games),
                "first_year": int(first_year[hid]),
                "last_year": int(last_year[hid]),
                "n_picks_2025_26": int(picks_2526[hid]),
                "pick_rate_2025_26": picks_2526[hid] / max(1, games_2526),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Leagues
# ---------------------------------------------------------------------------


def load_leagues(path: Path = SOURCE_LEAGUES, games: pd.DataFrame | None = None) -> pd.DataFrame:
    with open(path, encoding="utf-8-sig") as fh:
        raw = json.load(fh)
    df = pd.DataFrame(raw)
    df["league_id"] = df["league_id"].astype(str)
    df = df.rename(
        columns={
            "league_name": "league_name",
            "league_type": "league_type",
            "start_time": "start_time",
            "end_time": "end_time",
        }
    )

    if games is not None and len(games):
        stats = (
            games.groupby("league_id")
            .agg(
                n_games=("battle_id", "nunique"),
                n_series=("match_id", "nunique"),
                ban_count=("ban_count", lambda s: int(s.mode().iloc[0])),
                first_date=("date", "min"),
                last_date=("date", "max"),
            )
            .reset_index()
        )
        df = df.merge(stats, on="league_id", how="outer")
    else:
        df["n_games"] = 0
        df["n_series"] = 0
        df["ban_count"] = np.nan

    df["year"] = pd.to_datetime(df["start_time"], errors="coerce").dt.year
    df["era"] = np.where(df["ban_count"] == 5, "five_ban", "four_ban")
    return df.sort_values("start_time").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------


def audit(games: pd.DataFrame, series: pd.DataFrame, heroes: pd.DataFrame) -> dict:
    per_year = (
        games.groupby("year")
        .agg(
            games=("battle_id", "nunique"),
            series=("match_id", "nunique"),
            ban_count=("ban_count", lambda s: int(s.mode().iloc[0])),
            blue_win_rate=("blue_win", "mean"),
            elo_auc=("elo_diff_blue", lambda s: float("nan")),
        )
        .reset_index()
    )

    # Elo AUC by year (quick sanity check, not a model).
    def _auc(y: np.ndarray, score: np.ndarray) -> float:
        try:
            from sklearn.metrics import roc_auc_score

            return float(roc_auc_score(y, score))
        except Exception:
            return float("nan")

    aucs = []
    for year, g in games.groupby("year"):
        mask = g["elo_diff_blue"].notna()
        aucs.append(_auc(g.loc[mask, "blue_win"].to_numpy(), g.loc[mask, "elo_diff_blue"].to_numpy()))
    per_year["elo_auc"] = aucs

    # Fearless-rule violations: the restriction follows the TEAM, not the side.
    # A team may switch from blue to red between games, so tracking by side
    # would falsely report ~10% violations.
    violations = 0
    checked_picks = 0
    violation_examples: list[dict] = []
    violations_by_league: Counter[str] = Counter()
    picks_by_league: Counter[str] = Counter()
    by_series = games.groupby("match_id", sort=False)
    for match_id, g in by_series:
        g = g.sort_values("game_index")
        used: dict[str, set[int]] = {}
        for row in g.itertuples(index=False):
            if row.game_index >= 7:
                continue
            for team_id, picks in (
                (row.blue_team_id, row.picks_blue),
                (row.red_team_id, row.picks_red),
            ):
                team_used = used.setdefault(team_id, set())
                for hid in picks:
                    checked_picks += 1
                    picks_by_league[row.league_id] += 1
                    if hid in team_used:
                        violations += 1
                        violations_by_league[row.league_id] += 1
                        if len(violation_examples) < 10:
                            violation_examples.append(
                                {
                                    "match_id": match_id,
                                    "game_index": int(row.game_index),
                                    "team_id": team_id,
                                    "hero_id": int(hid),
                                }
                            )
                    team_used.add(hid)

    bo7 = games[games["bo"] == 7].groupby("match_id").agg(
        n_games=("battle_id", "size"),
        team1_wins=("team1_win", "sum"),
        team2_wins=("team1_win", lambda s: int(len(s) - s.sum())),
    )
    bo7_33 = bo7[(bo7["team1_wins"] == 3) & (bo7["team2_wins"] == 3)]

    ban_counts = games["ban_count"].value_counts().sort_index().to_dict()
    hero_pool = (
        games[games["year"] >= 2025]
        .assign(heroes=lambda d: d["picks_blue"] + d["picks_red"])
        .explode("heroes")["heroes"]
        .nunique()
    )

    return {
        "n_games": int(games["battle_id"].nunique()),
        "n_series": int(games["match_id"].nunique()),
        "date_min": str(games["date"].min()),
        "date_max": str(games["date"].max()),
        "years": sorted(int(y) for y in games["year"].unique()),
        "leagues": int(games["league_id"].nunique()),
        "ban_count_distribution": {int(k): int(v) for k, v in ban_counts.items()},
        "blue_has_first_pick_rate": float(games["blue_has_first_pick"].mean()),
        "blue_win_rate": float(games["blue_win"].mean()),
        "duplicate_battle_ids": int(games["battle_id"].duplicated().sum()),
        "games_with_duplicate_heroes": int(
            sum(
                1
                for r in games.itertuples(index=False)
                if len(
                    set(
                        list(r.picks_blue)
                        + list(r.picks_red)
                        + list(r.bans_blue)
                        + list(r.bans_red)
                    )
                )
                != len(
                    list(r.picks_blue)
                    + list(r.picks_red)
                    + list(r.bans_blue)
                    + list(r.bans_red)
                )
            )
        ),
        "fearless_rule": {
            "picks_checked": checked_picks,
            "violations": violations,
            "violation_rate": violations / max(1, checked_picks),
            "examples": violation_examples,
            "by_league": {
                lid: {
                    "picks": picks_by_league[lid],
                    "violations": violations_by_league[lid],
                    "rate": violations_by_league[lid] / max(1, picks_by_league[lid]),
                }
                for lid in sorted(picks_by_league)
                if violations_by_league[lid]
            },
        },
        "bo7": {
            "series": int(bo7.shape[0]),
            "games_distribution": {int(k): int(v) for k, v in bo7["n_games"].value_counts().sort_index().items()},
            "series_at_3_3_with_missing_game7": int(bo7_33.shape[0]),
        },
        "hero_pool_2025_26": int(hero_pool),
        "heroes_total": int(len(heroes)),
        "heroes_with_10plus_picks_2025_26": int((heroes["n_picks_2025_26"] >= 10).sum()),
        "per_year": per_year.to_dict(orient="records"),
        "series_decided_on_game7": int(series["decided_on_game7"].sum()),
    }


def _format_audit_md(a: dict) -> str:
    lines = [
        "# KPL-BP-RL 数据审计",
        "",
        "由 `scripts/prepare_data.py` 自动生成。",
        "",
        "## 总览",
        "",
        f"- 对局数：**{a['n_games']:,}**",
        f"- 系列赛数：**{a['n_series']:,}**",
        f"- 时间范围：{a['date_min']} → {a['date_max']}",
        f"- 赛事数：{a['leagues']}",
        f"- 蓝方（首选方）胜率：{a['blue_win_rate']:.3f}",
        f"- `camp1 == 首选方` 比例：{a['blue_has_first_pick_rate']:.4f}",
        f"- 重复 battle_id：{a['duplicate_battle_ids']}",
        f"- 同局英雄重复：{a['games_with_duplicate_heroes']}",
        "",
        "## Ban 数",
        "",
        "| Ban/方 | 对局数 |",
        "|---:|---:|",
    ]
    for k, v in a["ban_count_distribution"].items():
        lines.append(f"| {k} | {v:,} |")

    lines += [
        "",
        "## 全局 BP 规则核验",
        "",
        f"- 检查 Pick 数：{a['fearless_rule']['picks_checked']:,}",
        f"- 同队重复 Pick：{a['fearless_rule']['violations']:,} "
        f"（{a['fearless_rule']['violation_rate'] * 100:.3f}%）",
        "",
        "> 规则结论：同一系列赛前 6 局，同一队伍不能重复选择同一英雄；"
        "对方选过的英雄仍可选；Ban 每局重置；第 7 局巅峰对决为盲选，"
        "无 Ban、无全局 BP 限制。",
        "",
    ]
    if a["fearless_rule"]["by_league"]:
        lines += [
            "| 赛事 | 检查 Pick | 违例 | 违例率 |",
            "|---|---:|---:|---:|",
        ]
        for lid, r in a["fearless_rule"]["by_league"].items():
            lines.append(
                f"| {lid} | {r['picks']:,} | {r['violations']:,} | {r['rate'] * 100:.2f}% |"
            )
        lines.append("")

    lines += [
        "## BO7",
        "",
        f"- BO7 系列赛：{a['bo7']['series']}",
        f"- 局数分布：{a['bo7']['games_distribution']}",
        f"- 3-3 但 game-level 缺少第 7 局的系列赛："
        f"{a['bo7']['series_at_3_3_with_missing_game7']}",
        "",
        "## 英雄池",
        "",
        f"- 全量英雄：{a['heroes_total']}",
        f"- 2025-2026 出场英雄：{a['hero_pool_2025_26']}",
        f"- 2025-2026 出场 ≥10 次：{a['heroes_with_10plus_picks_2025_26']}",
        "",
        "## 分年统计",
        "",
        "| 年份 | 对局 | 系列赛 | Ban/方 | 蓝方胜率 | Elo AUC |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in a["per_year"]:
        lines.append(
            f"| {r['year']} | {r['games']:.0f} | {r['series']:.0f} | "
            f"{r['ban_count']} | {r['blue_win_rate']:.3f} | {r['elo_auc']:.3f} |"
        )
    lines += [
        "",
        "## 数据边界",
        "",
        "- 2019 只有系列赛结果，没有 game-level BP。",
        "- 2016-2018 有独立的 Ban/Pick 数据，但规则（3 Ban）与当前不同，"
        "不作为主训练集，可用于行为克隆/预训练。",
        "- BO7 第 7 局在 game-level 文件中缺失；系列赛最终胜者已从 "
        "`prematch_series_raw.csv` 补回。",
        "- 2022 挑战者杯存在少量同队重复 Pick（7.3%），其余 KPL 赛事接近 0；"
        "环境默认对所有系列赛启用全局 BP，并在实验报告中标注该例外。",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def build(
    games_path: Path = SOURCE_GAMES,
    series_path: Path = SOURCE_SERIES,
    leagues_path: Path = SOURCE_LEAGUES,
    players_path: Path = SOURCE_PLAYERS,
    out_dir: Path = PROCESSED_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ensure_dirs()
    print(f"[data] reading games: {games_path}")
    games = load_games(games_path)
    print(f"[data] {len(games):,} games, {games['match_id'].nunique():,} series")

    print("[data] reading series and computing Elo")
    series = load_series(series_path)
    series = add_elo(series)

    # Series-level game score (from games, not from battle_count).
    gw = games.groupby("match_id").agg(
        games_team1_wins=("team1_win", "sum"),
        games_team2_wins=("team1_win", lambda s: int(len(s) - s.sum())),
        n_games=("battle_id", "size"),
    )
    gw["decided_on_game7"] = (gw["games_team1_wins"] == 3) & (gw["games_team2_wins"] == 3) & (
        series.set_index("match_id")["bo"].reindex(gw.index).fillna(0) == 7
    ).astype(int).astype(bool)
    series = series.merge(gw, on="match_id", how="left")
    series["games_team1_wins"] = series["games_team1_wins"].fillna(0).astype(int)
    series["games_team2_wins"] = series["games_team2_wins"].fillna(0).astype(int)
    series["n_games"] = series["n_games"].fillna(0).astype(int)
    series["decided_on_game7"] = series["decided_on_game7"].fillna(False).astype(bool)
    series["winner_id"] = np.where(series["y"] == 1, series["team1_id"], series["team2_id"])
    series["loser_id"] = np.where(series["y"] == 1, series["team2_id"], series["team1_id"])

    games = attach_series_to_games(games, series)

    print("[data] building hero table")
    heroes = load_heroes(games, players_path)

    print("[data] building league table")
    leagues = load_leagues(leagues_path, games)

    out_dir.mkdir(parents=True, exist_ok=True)
    games.to_parquet(GAMES_PARQUET, index=False)
    series.to_parquet(SERIES_PARQUET, index=False)
    heroes.to_parquet(HEROES_PARQUET, index=False)
    leagues.to_parquet(LEAGUES_PARQUET, index=False)
    print(f"[data] wrote {GAMES_PARQUET}")
    print(f"[data] wrote {SERIES_PARQUET}")
    print(f"[data] wrote {HEROES_PARQUET}")
    print(f"[data] wrote {LEAGUES_PARQUET}")

    print("[data] auditing")
    a = audit(games, series, heroes)
    AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON.write_text(json.dumps(a, ensure_ascii=False, indent=2), encoding="utf-8")
    AUDIT_MD.write_text(_format_audit_md(a), encoding="utf-8")
    print(f"[data] wrote {AUDIT_JSON}")
    print(f"[data] wrote {AUDIT_MD}")
    print(
        f"[audit] games={a['n_games']:,} series={a['n_series']:,} "
        f"fearless_violations={a['fearless_rule']['violations']} "
        f"bo7_3_3={a['bo7']['series_at_3_3_with_missing_game7']}"
    )
    return games, series, heroes, leagues


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=Path, default=SOURCE_GAMES)
    parser.add_argument("--series", type=Path, default=SOURCE_SERIES)
    parser.add_argument("--leagues", type=Path, default=SOURCE_LEAGUES)
    parser.add_argument("--players", type=Path, default=SOURCE_PLAYERS)
    args = parser.parse_args()
    build(args.games, args.series, args.leagues, args.players)


if __name__ == "__main__":
    main()
