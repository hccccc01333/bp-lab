"""Parse in-game statistics from Tianyuan match/detail caches into a tidy table.

Each cached detail JSON contains:
  teamSummary.camp1/camp2: resultText, teamKDA, totalEconomy,
      resourceStats {towers, dragons}, averagePinnacleScore
  playerPerformances.camp1/camp2[5]: hero, kda, gameScore, statsOverview,
      detailedStats (damage/economy/teamfight)

This produces one row per (game, camp) with lineup, result and process stats.
All values are POST-GAME outcomes — safe as historical labels/statistics,
NEVER as BP-time input features (future-information leakage).

Outputs:
  data/processed/tyzy_ingame_camps.parquet
  reports/ingame_features_report.md
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from kplbp.paths import PROCESSED_DIR, REPORTS_DIR  # noqa: E402

CACHE = Path("data/raw/tyzy_cache")
OUT = PROCESSED_DIR / "tyzy_ingame_camps.parquet"
OUT_REPORT = REPORTS_DIR / "ingame_features_report.md"


def parse_kda(s: str) -> tuple[int, int, int]:
    m = re.match(r"(\d+)/(\d+)/(\d+)", str(s))
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else (0, 0, 0)


def num(v) -> float:
    if isinstance(v, (int, float)):
        return float(v)
    m = re.search(r"([\d.]+)\s*([kK])?", str(v))
    if not m:
        return float("nan")
    x = float(m.group(1))
    return x * 1000 if m.group(2) else x


def parse_detail(o: dict) -> list[dict]:
    info = o.get("matchDisplayInfo") or {}
    dur = str(info.get("duration", ""))
    dm = re.search(r"(\d+)", dur)
    duration_min = int(dm.group(1)) if dm else np.nan
    teams = o.get("teamSummary") or {}
    players = o.get("playerPerformances") or {}
    out = []
    for camp in ("camp1", "camp2"):
        t = teams.get(camp) or {}
        k, d, a = parse_kda(t.get("teamKDA", ""))
        rs = t.get("resourceStats") or {}
        heroes = []
        for p in players.get(camp, []) or []:
            h = p.get("hero") or {}
            if h.get("id") is not None:
                heroes.append(int(h["id"]))
        out.append(
            {
                "game_id": str(o.get("gameId")),
                "match_type": info.get("type"),
                "duration_min": duration_min,
                "camp": camp,
                "win": int(t.get("resultType") == "victory"),
                "lineup": heroes,
                "kills": k, "deaths": d, "assists": a,
                "total_economy": t.get("totalEconomy"),
                "towers": rs.get("towers"),
                "dragons": rs.get("dragons"),
                "avg_pinnacle": t.get("averagePinnacleScore"),
            }
        )
    return out


def main() -> None:
    rows = []
    files = sorted(CACHE.glob("api_match_detail_*.json"))
    for f in files:
        try:
            o = json.loads(f.read_text(encoding="utf-8"))
            rows.extend(parse_detail(o))
        except Exception as e:
            print(f"[warn] {f.name}: {e}")
    df = pd.DataFrame(rows)
    df = df[df.lineup.map(lambda x: len(x) == 5)].reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)

    # camps within a game should have opposite results
    g = df.groupby("game_id").agg(n=("camp", "size"), wins=("win", "sum"))
    balanced = int(((g.n == 2) & (g.wins == 1)).sum())
    lines = [
        "# 天元之翼对局内特征解析", "",
        f"- detail 缓存文件：{len(files):,}",
        f"- 有效阵营记录（5 人阵容完整）：{len(df):,}",
        f"- 对局数：{df.game_id.nunique():,}",
        f"- 胜负配对完整的对局：{balanced:,}",
        f"- 数据类型：{df.match_type.value_counts().to_dict()}",
        "",
        "## 字段与缺失", "",
    ]
    for c in ["kills", "deaths", "assists", "total_economy", "towers", "dragons", "avg_pinnacle", "duration_min"]:
        lines.append(f"- {c}: 非空 {int(df[c].notna().sum()):,}/{len(df):,}，均值 {df[c].mean():.2f}")
    lines += [
        "",
        "## 胜负与过程指标的相关性（连续指标信息量检验）", "",
        "| 指标 | 与 win 的相关 |", "|---|---:|",
    ]
    for c in ["kills", "total_economy", "towers", "dragons", "avg_pinnacle"]:
        if df[c].notna().sum() > 10:
            lines.append(f"| {c} | {df[[c, 'win']].corr().iloc[0, 1]:+.3f} |")
    lines += [
        "",
        "## 边界（重要）", "",
        "- 这些是**赛后结果指标**，只能作为历史统计标签，绝不可作为 BP 时刻的输入特征。",
        "- 数据来自巅峰赛（公众对局），非职业赛；只能说对齐当前版本，不能推断 KPL 因果。",
        "- 时间快照为 2026-11，与 KPL 历史对局不同期。",
        "",
    ]
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"[ingame] wrote {OUT} ({len(df)} camp-rows) and {OUT_REPORT}", flush=True)
    print("\n".join(lines[6:18]), flush=True)


if __name__ == "__main__":
    main()
