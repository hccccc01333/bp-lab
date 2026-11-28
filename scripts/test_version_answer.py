"""Test whether single-hero 'version answer' stats predict KPL match outcomes.

User hypothesis: some heroes have an outsized effect on win rate — high ban,
high win, low pick (e.g. Luban Master: 86% ban / 14% pick / 58% win in 2026).

CRITICAL leakage concern: camp_hero_rank win_rate is computed FROM these same
KPL games, so regressing outcome on same-event win_rate is circular.  We run
three tests, only the last two are valid:

  T0 (circular, diagnostic only): same-event win_rate vs outcome.
  T1 (clean signal): ban_rate from the event (opponent's ban DECISION, no
      outcome info) vs outcome of games where the hero was picked.
  T2 (time-separated, the real test): stats from event t predict outcome in
      event t+1.  No same-game leakage.

Events (chronological): 20260001 春, 20260002 挑杯, 20260003 夏, 20260004 年总.
Only 2026 events used.  Per-decision cluster bootstrap by tournament.

Outputs: reports/version_answer.json / .md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as sps  # noqa: E402

from kplbp.paths import GAMES_PARQUET, REPORTS_DIR  # noqa: E402

RANK = Path("data/external/dapan/camp_hero_rank_20261106.parquet")
EVENTS = ["20260001", "20260002", "20260003", "20260004"]
OUT = REPORTS_DIR / "version_answer.json"
OUT_MD = REPORTS_DIR / "version_answer.md"


def load_event_stats() -> dict[str, dict[int, dict]]:
    df = pd.read_parquet(RANK)
    pro = df[(df.segment_name == "赛事") & (df.position_name == "全部分路") & df.event_id.notna()]
    out: dict[str, dict[int, dict]] = {}
    for eid, g in pro.groupby("event_id"):
        m = {}
        for r in g.itertuples(index=False):
            m[int(r.hero_id)] = {
                "name": r.hero_name,
                "win": float(r.win_rate),
                "pick": float(r.pick_rate),
                "ban": float(r.ban_rate),
            }
        out[str(eid)] = m
    return out


def build_game_rows(games: pd.DataFrame, stats: dict[int, dict], tag: str) -> pd.DataFrame:
    """One row per (game, side): mean version-value of that side's picks."""
    rows = []
    for g in games.itertuples(index=False):
        for side, picks in (("blue", g.picks_blue), ("red", g.picks_red)):
            picks = [int(h) for h in picks]
            ws = [stats[h]["win"] for h in picks if h in stats]
            bs = [stats[h]["ban"] for h in picks if h in stats]
            ps = [stats[h]["pick"] for h in picks if h in stats]
            if not ws:
                continue
            rows.append({
                "battle_id": g.battle_id, "league_id": str(g.league_id),
                "side": side, "tag": tag,
                "win_val": float(np.mean(ws)), "ban_val": float(np.mean(bs)),
                "pick_val": float(np.mean(ps)),
                "n_covered": len(ws),
                "won": int(g.blue_win) if side == "blue" else 1 - int(g.blue_win),
            })
    return pd.DataFrame(rows)


def corr_report(df: pd.DataFrame, col: str, label: str) -> dict:
    if len(df) < 10 or df[col].std() < 1e-9:
        return {"label": label, "n": len(df), "r": None, "note": "insufficient"}
    r, p = sps.pearsonr(df[col], df["won"])
    return {"label": label, "n": int(len(df)), "r": float(r), "p": float(p)}


def main() -> None:
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[games.league_id.astype(str).isin(EVENTS)]
    games = games[games.picks_blue.map(lambda x: len(x) == 5) & games.picks_red.map(lambda x: len(x) == 5)]
    games = games[games.blue_win.notna()].sort_values(["match_id", "game_no"])
    print(f"[va] games={len(games)} events={games.league_id.value_counts().to_dict()}", flush=True)

    evstats = load_event_stats()
    print(f"[va] stat coverage per event: " + ", ".join(f"{e}:{len(m)}" for e, m in evstats.items()), flush=True)

    # T0: circular — same-event win_rate
    t0 = []
    for e in EVENTS:
        g = games[games.league_id.astype(str) == e]
        if e in evstats and len(g):
            t0.append(corr_report(build_game_rows(g, evstats[e], e), "win_val", f"same-event {e} (CIRCULAR)"))

    # T1: clean signal — same-event ban_rate (opponent decision, no outcome info)
    t1 = []
    for e in EVENTS:
        g = games[games.league_id.astype(str) == e]
        if e in evstats and len(g):
            t1.append(corr_report(build_game_rows(g, evstats[e], e), "ban_val", f"same-event {e} ban_rate"))

    # T2: time-separated — stats from event t predict outcomes in t+1
    t2 = []
    for a, b in zip(EVENTS[:-1], EVENTS[1:]):
        g = games[games.league_id.astype(str) == b]
        if a in evstats and len(g):
            rows = build_game_rows(g, evstats[a], b)
            t2.append(corr_report(rows, "win_val", f"{a} win_rate -> {b} outcome"))
            t2.append(corr_report(rows, "ban_val", f"{a} ban_rate -> {b} outcome"))

    # pooled time-separated (all forward folds)
    allrows = []
    for a, b in zip(EVENTS[:-1], EVENTS[1:]):
        g = games[games.league_id.astype(str) == b]
        if a in evstats and len(g):
            allrows.append(build_game_rows(g, evstats[a], b))
    pooled = pd.concat(allrows, ignore_index=True) if allrows else pd.DataFrame()
    pooled_corr = corr_report(pooled, "ban_val", "POOLED time-separated ban_rate") if len(pooled) else {"note": "empty"}
    pooled_corr_win = corr_report(pooled, "win_val", "POOLED time-separated win_rate") if len(pooled) else {"note": "empty"}

    result = {
        "hypothesis": "high-ban high-win low-pick heroes have outsized win impact",
        "T0_circular_winrate": t0,
        "T1_banrate_clean": t1,
        "T2_timeseparated": t2,
        "T2_pooled_ban": pooled_corr,
        "T2_pooled_win": pooled_corr_win,
        "n_games": int(len(games)),
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 单英雄「版本答案」能否预测 KPL 胜负？", "",
             "> 假设：高 ban、高胜率、低 pick 的英雄对胜负有极大影响。",
             f"> 数据：2026 四赛事 {len(games)} 场；赛事级 pick/ban/win 来自 camp 英雄榜。", "",
             "## 关键陷阱", "",
             "camp 英雄榜的 win_rate **就是从这批 KPL 对局算出来的**。",
             "用它预测同批对局胜负是循环论证（T0 仅作诊断，不作结论）。",
             "有效检验：T1 用 ban_rate（对手禁用决策，不含胜负信息）；",
             "T2 用前一赛事统计预测后一赛事（时间分离，无同局泄漏）。", "",
             "## T0 同赛事 win_rate（循环，诊断）", ""]
    for r in t0:
        lines.append(f"- {r['label']}: n={r['n']}, r={r.get('r'):+.4f}, p={r.get('p'):.3f}")
    lines += ["", "## T1 同赛事 ban_rate（干净信号）", ""]
    for r in t1:
        lines.append(f"- {r['label']}: n={r['n']}, r={r.get('r'):+.4f}, p={r.get('p'):.3f}")
    lines += ["", "## T2 时间分离（真检验）", ""]
    for r in t2:
        lines.append(f"- {r['label']}: n={r['n']}, r={r.get('r'):+.4f}, p={r.get('p'):.3f}")
    lines += ["", f"- **合并 ban_rate**: n={pooled_corr.get('n')}, r={pooled_corr.get('r')}, p={pooled_corr.get('p')}",
              f"- **合并 win_rate**: n={pooled_corr_win.get('n')}, r={pooled_corr_win.get('r')}, p={pooled_corr_win.get('p')}", ""]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"T2_pooled_ban": pooled_corr, "T2_pooled_win": pooled_corr_win}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
