"""拉取单局的复盘数据：/game/battlereplay（BP+关键事件）+ /game/winningtrend（胜率曲线）。

阵容胜率 = winningtrend 返回的 winRate 在 BP 阶段的起始值（对应 H5 文案
"关键事件：禁选英雄阶段，我方阵容胜率XX%"）。

用法:
    python scripts/probe_battlereplay.py --games 2 --sleep 12 --dump
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

TOOLS = os.environ.get("KPL_CAMP_TOOLS")
if not TOOLS or not Path(TOOLS).is_dir():
    raise SystemExit("set KPL_CAMP_TOOLS to the directory containing camp_client.py")
sys.path.insert(0, TOOLS)
import camp_client  # noqa: E402

PEAK_REPO = Path(os.environ.get("KPL_PEAK_REPO", "peak_bp_data_local"))


def iter_games(limit: int):
    for f in sorted((PEAK_REPO / "games").glob("*.jsonl"))[: limit * 3]:
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            parts = str(o.get("game_key", "")).split("-")
            if len(parts) != 3:
                continue
            yield {
                "gameSeq": parts[0],
                "gameSvrId": parts[1],
                "relaySvrId": parts[2],
                "roleId": str(o.get("source_role_id") or ""),
                "battle_time": o.get("battle_time"),
            }
            break


def body_for(game: dict) -> dict:
    return {
        "battleType": 16,
        "gameSeq": game["gameSeq"],
        "gameSvr": game["gameSvrId"],
        "relaySvr": game["relaySvrId"],
        "targetRoleId": game["roleId"],
    }


def call(path: str, body: dict) -> dict:
    r = camp_client.call(path, body)
    b = r.get("body") or {}
    return {"code": r.get("returnCode"), "msg": str(b.get("returnMsg") or "")[:80],
            "data": b.get("data")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=2)
    ap.add_argument("--sleep", type=float, default=12.0)
    ap.add_argument("--out", type=Path, default=Path("reports/battlereplay_probe.json"))
    ap.add_argument("--dump", action="store_true", help="打印关键字段结构")
    args = ap.parse_args()

    results = []
    for i, g in enumerate(iter_games(args.games)):
        body = body_for(g)
        rep = call("/game/battlereplay", body)
        time.sleep(args.sleep)
        wt = call("/game/winningtrend", body)
        time.sleep(args.sleep)

        rec = {"game": g, "replay": {"code": rep["code"], "msg": rep["msg"]},
               "trend": {"code": wt["code"], "msg": wt["msg"]}}
        d = rep.get("data") or {}
        if isinstance(d, dict):
            rec["replay_keys"] = sorted(d.keys())
            rec["key_events"] = d.get("keyEvents")
            rec["blue_bp"] = d.get("blueBpInfo")
            rec["red_bp"] = d.get("redBpInfo")
        t = wt.get("data") or {}
        if isinstance(t, dict):
            rec["trend_keys"] = sorted(t.keys())
            wr = t.get("winRate")
            rec["winRate_len"] = len(wr) if isinstance(wr, (list, str)) else wr
            rec["winRate_head"] = wr[:12] if isinstance(wr, list) else str(wr)[:200]
            rec["keyPointIndex"] = t.get("keyPointIndex")
        results.append(rec)

        print(f"[{i+1}] replay={rep['code'] or 'ok'} trend={wt['code'] or 'ok'} "
              f"trend_keys={rec.get('trend_keys')}")
        print(f"     winRate_len={rec.get('winRate_len')} head={rec.get('winRate_head')}")
        if args.dump and rec.get("key_events"):
            print("     keyEvents sample:",
                  json.dumps(rec["key_events"], ensure_ascii=False)[:600])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
