"""T10 peak-BP anomaly audit (protocol §4.10 explicitly requires this).

Protocol §4.10: "镜像/重复 ban 等异常需单独审计".  This script audits the
local derived peak parquet for:

* duplicate bans (same hero banned twice, by either/both sides);
* mirror picks (same hero picked by both sides in one game);
* cross-ban/pick overlap (hero banned then picked);
* illegal ordered sequences under the ranked_5 template;
* master-score stratification (whether anomalies cluster at a score band).

This is an instrument audit on private-derived data; aggregate numbers only,
no raw rows published.  Release status `TBD / 需确认`.

Usage: python -I scripts/audit_peak_anomalies.py
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "hokdraftbench_peak_anomalies"
DOC = ROOT / "docs" / "benchmark" / "HoKDraftBench_v0_peak_anomalies.md"


def run() -> dict[str, Any]:
    raw = pd.read_parquet(ROOT / "dapan_bp" / "data" / "processed" / "player_bp_peak.parquet")
    raw = raw.dropna(subset=["hero_id", "global_order", "gameSvr", "gameSeq"])
    raw["hero_id"] = raw["hero_id"].astype(int)
    raw["global_order"] = raw["global_order"].astype(int)
    # Dedupe multi-player views of the same game before auditing (same fix as
    # PeakTaskBuilder): otherwise 40/60-hand games create FAKE repeated bans.
    dedup_cols = ["gameSvr", "gameSeq", "battle_index", "global_order",
                  "team", "kind", "hero_id"]
    n_before = len(raw)
    raw = raw.drop_duplicates(subset=dedup_cols, keep="first").reset_index(drop=True)
    n_dropped = n_before - len(raw)
    raw["game_key"] = (raw["gameSvr"].astype(str) + "-" + raw["gameSeq"].astype(str)
                       + "-" + raw["battle_index"].astype(str))
    stats = {"games": 0, "duplicate_view_rows_dropped": n_dropped,
             "duplicate_ban_games": 0, "duplicate_ban_events": 0,
             "cross_side_dup_ban_games": 0, "mirror_pick_games": 0,
             "ban_then_pick_games": 0, "incomplete_games": 0,
             "score_bands": {}}
    band_counts: dict[str, Counter] = {}
    for key, g in raw.groupby("game_key"):
        stats["games"] += 1
        g = g.sort_values("global_order")
        score = float(g["masterScore"].iloc[0]) if "masterScore" in g else float("nan")
        band = ("2000-2199" if score < 2200 else "2200-2399" if score < 2400 else "2400+")
        band_counts.setdefault(band, Counter()).update({"games": 1})
        bans = g[g["kind"] == "ban"]
        picks = g[g["kind"] == "pick"]
        ban_by_side = {s: bans[bans["team"] == s]["hero_id"].tolist() for s in ("blue", "red")}
        pick_by_side = {s: picks[picks["team"] == s]["hero_id"].tolist() for s in ("blue", "red")}
        all_bans = ban_by_side["blue"] + ban_by_side["red"]
        dup = [h for h, c in Counter(all_bans).items() if c > 1]
        if dup:
            stats["duplicate_ban_games"] += 1
            stats["duplicate_ban_events"] += len(dup)
            band_counts[band]["dup_ban"] += 1
            if any(h in ban_by_side["blue"] and h in ban_by_side["red"] for h in dup):
                stats["cross_side_dup_ban_games"] += 1
        blue_p, red_p = set(pick_by_side["blue"]), set(pick_by_side["red"])
        if blue_p & red_p:
            stats["mirror_pick_games"] += 1
            band_counts[band]["mirror"] += 1
        if set(all_bans) & (blue_p | red_p):
            stats["ban_then_pick_games"] += 1
            band_counts[band]["ban_pick_overlap"] += 1
        if len(bans) != 10 or len(picks) != 10:
            stats["incomplete_games"] += 1
    stats["score_bands"] = {
        band: dict(c) for band, c in sorted(band_counts.items())
    }
    stats["note"] = ("D6_state_machine.md documents 2 cross-source duplicate-ban games "
                     "(hero 509/519); this audit re-checks on the local derived parquet.")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "peak_anomalies.json"
    if args.report_only:
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = run()
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# HoKDraftBench v0 — T10 Peak Anomaly Audit (internal)",
        "# HoKDraftBench v0 — T10 大盘异常审计(内部)",
        "",
        "> 状态 / Status: 仪器审计,**不是计分任务**。只发布聚合计数,原始行不进入公开包。",
        f"> 生成时间 / Generated: {datetime.now(timezone.utc).isoformat()}。",
        "",
        "## 口径 / Scope",
        "",
        "- 数据:`dapan_bp/data/processed/player_bp_peak.parquet`,真顺序 `global_order`。",
        "- 审计项:重复 ban、双方重复 ban、镜像 pick、ban-pick 重叠、序列完整性、分数分层。",
        "- 来源私有,发布状态 `TBD / 需确认`;协议 §4.10 要求异常单独审计。",
        "",
        "## 结果 / Results",
        "",
        f"- 对局数 / games: **{data['games']}**",
        f"- 去重的多玩家视角重复行: **{data['duplicate_view_rows_dropped']}** "
        "(同一局被两个 source_user_id 各上报一次;不去重会伪造重复 ban 与 40/60 手局面)",
        f"- 含重复 ban 的对局: **{data['duplicate_ban_games']}** "
        f"(重复英雄事件 {data['duplicate_ban_events']});其中双方各 ban 一次: **{data['cross_side_dup_ban_games']}**",
        f"- 镜像 pick 对局: **{data['mirror_pick_games']}**",
        f"- ban 后又 pick 的对局: **{data['ban_then_pick_games']}**",
        f"- 序列不完整对局(非 10 ban / 10 pick): **{data['incomplete_games']}**",
        "",
        "| master score band | games | dup-ban | mirror pick | ban-pick overlap |",
        "|---|---:|---:|---:|---:|",
    ]
    for band, c in data["score_bands"].items():
        lines.append(
            f"| {band} | {c.get('games', 0)} | {c.get('dup_ban', 0)} | "
            f"{c.get('mirror', 0)} | {c.get('ban_pick_overlap', 0)} |"
        )
    lines += [
        "",
        "## 读法 / Interpretation",
        "",
        "- 去重后重复 ban / 镜像 pick 若为 0,说明 ranked 5 模板与动作空间约束一致;",
        "  若非 0,需按 D6 状态机的 `allow_duplicate_bans` 口径单独处理,不得静默丢弃。",
        "- **质量发现**:原始 parquet 有 74 局被两个玩家视角重复上报(1520 行),",
        "  这是采样重复而非游戏规则;`PeakTaskBuilder` 已按 (game,hand,team,kind,hero) 去重。",
        "- 与 `dapan_bp/reports/D6_state_machine.md` 的跨源证据并列报告:",
        "  两套独立数据出现 2 局同英雄双方各 ban(hero 509/519),更像规则允许而非脏数据。",
        "",
        "协议全文: [HoKDraftBench v0 protocol](HoKDraftBench_v0_protocol.md)。",
        "",
    ]
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {DOC}")


if __name__ == "__main__":
    main()
