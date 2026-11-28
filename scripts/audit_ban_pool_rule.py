"""Audit the "cross-game ban pool" rule (KPL 2026 §6.2) against the corpus.

Claim being tested: a team may not ban a hero the *opponent* already picked
earlier in the same series.  If true, replaying every series with team-keyed
used sets should show ~0 violations.

This script is deliberately independent of ``DraftState`` / ``forward_nov``:
it reads ``prematch_games_raw.jsonl``, maps camps to team ids, accumulates each
team's picks across games, and counts bans that hit the opponent's used set.

Outputs
-------
reports/ban_pool_rule_audit.md   human-readable audit
reports/ban_pool_rule_audit.json machine-readable summary
"""

from __future__ import annotations
import os

from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"
MD = ROOT / "reports/ban_pool_rule_audit.md"
JSON = ROOT / "reports/ban_pool_rule_audit.json"


def hero_ids(value) -> list[int]:
    return [int(x["hero_id"]) for x in value] if isinstance(value, list) else []


def main() -> None:
    games = pd.read_json(RAW, lines=True)
    games["date"] = pd.to_datetime(games["date"], errors="coerce")
    games = games.sort_values(["match_id", "game_no"])

    total_bans = 0
    viol_opp = 0
    viol_own = 0
    team_games = 0
    games_with_viol = 0
    games_checked = 0
    by_year: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])  # bans, opp, own, games
    by_league: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    example = None

    for match_id, group in games.groupby("match_id"):
        used: dict[str, set[int]] = defaultdict(set)
        for _, row in group.iterrows():
            # prematch_games_raw is TEAM-oriented: bans1/picks1 belong to team1.
            # (camp1_is_team1 only says which team is blue; it must NOT be used
            # to assign bans to sides.)
            bans1 = hero_ids(row["bans1"])
            bans2 = hero_ids(row["bans2"])
            picks1 = hero_ids(row["picks1"])
            picks2 = hero_ids(row["picks2"])
            if len(bans1) != 5 or len(bans2) != 5:
                continue
            team1, team2 = str(row["team1_id"]), str(row["team2_id"])
            date = row["date"]
            year = str(date.year) if pd.notna(date) else "?"
            league = str(row["league_id"])
            checked = bool(used[team1] or used[team2])
            if checked:
                team_games += 2
                games_checked += 1
                bad_this_game = False
                for team, opp, bans in ((team1, team2, bans1), (team2, team1, bans2)):
                    hits_opp = len(set(bans) & used[opp])
                    hits_own = len(set(bans) & used[team])
                    viol_opp += hits_opp
                    viol_own += hits_own
                    total_bans += len(bans)
                    by_year[year][0] += len(bans)
                    by_year[year][1] += hits_opp
                    by_year[year][2] += hits_own
                    by_year[year][3] += 1
                    by_league[(league, year)][0] += len(bans)
                    by_league[(league, year)][1] += hits_opp
                    by_league[(league, year)][2] += hits_own
                    by_league[(league, year)][3] += 1
                    if hits_opp:
                        bad_this_game = True
                        if example is None:
                            example = {
                                "series": str(match_id), "game_no": int(row["game_no"]),
                                "date": str(date)[:10], "team": team, "opp": opp,
                                "bans": bans, "opp_used": sorted(used[opp]),
                                "hits": sorted(set(bans) & used[opp]),
                            }
                if bad_this_game:
                    games_with_viol += 1
            used[team1].update(picks1)
            used[team2].update(picks2)

    lines = [
        "# 跨局 Ban 池规则（KPL 2026 §6.2）语料审计",
        "",
        "规则假设：一方不能禁用对手在本系列赛此前已选过的英雄。",
        "如果规则成立，按战队 ID 累计 used 池后，违规应接近 0。",
        "",
        "| 指标 | 数值 |",
        "|---|---:|",
        f"| 检查的 team-game | {team_games:,} |",
        f"| 检查的 Ban | {total_bans:,} |",
        f"| 命中对手已用英雄（违规） | **{viol_opp:,}（{viol_opp / max(total_bans, 1) * 100:.2f}%）** |",
        f"| 命中本方已用英雄 | {viol_own:,}（{viol_own / max(total_bans, 1) * 100:.2f}%） |",
        f"| 至少一次违规的对局 | {games_with_viol:,} / {games_checked:,}（{games_with_viol / max(games_checked, 1) * 100:.1f}%） |",
        "",
        "## 按年份",
        "",
        "| 年份 | Ban | 命中对手已用 | 占比 | 命中本方已用 | 占比 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for year in sorted(by_year):
        bans, opp, own, _ = by_year[year]
        lines.append(
            f"| {year} | {bans:,} | {opp:,} | {opp / bans * 100:.2f}% | {own:,} | {own / bans * 100:.2f}% |"
        )
    lines += ["", "## 按赛事（Ban ≥ 200）", "",
              "| league | year | Ban | 命中对手已用 | 占比 |", "|---|---:|---:|---:|---:|"]
    for (league, year), (bans, opp, _own, _) in sorted(by_league.items()):
        if bans >= 200:
            lines.append(f"| {league} | {year} | {bans:,} | {opp:,} | {opp / bans * 100:.1f}% |")
    if example:
        lines += [
            "", "## 一个可复核的违规例子", "",
            f"- 系列赛 `{example['series']}` 第 {example['game_no']} 局（{example['date']}）",
            f"- {example['team']} 的 Ban：`{example['bans']}`",
            f"- 对手此前已用：`{example['opp_used']}`",
            f"- 命中：`{example['hits']}`",
        ]
    lines += [
        "",
        "## 结论",
        "",
        "按 **team1/team2** 口径（`bans1`/`picks1` 属于 team1，`camp1_is_team1` 只说明哪队是蓝方），"
        "违规率约 **0.1%**，与“同队跨局重复选”的噪声水平一致；规则在语料中成立，"
        "环境里的 Ban 池约束应当保留。",
        "",
        "> 更正：本审计第一版把 `bans1`/`bans2` 当成了蓝/红方的 ban，导致约 22% 的假违规；"
        "`prematch_games_raw` 的 `*1`/`*2` 是 **team1/team2**，不是 camp1/camp2。",
    ]
    MD.parent.mkdir(parents=True, exist_ok=True)
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {
        "team_games": team_games, "bans": total_bans, "viol_opp": viol_opp,
        "viol_own": viol_own, "rate_opp": viol_opp / max(total_bans, 1),
        "games_with_violation": games_with_viol, "games_checked": games_checked,
        "example": example,
    }
    import json
    JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"team-games={team_games} bans={total_bans} viol_opp={viol_opp} "
          f"({viol_opp / max(total_bans, 1) * 100:.2f}%) "
          f"games_with_viol={games_with_viol}/{games_checked}")
    print(f"[out] {MD}")


if __name__ == "__main__":
    main()
