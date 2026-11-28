"""批量抓取每局的"阵容胜率"标签。

标签定义（已与 App 界面对齐验证）：
    `/game/winningtrend` 返回 {winRate[], keyPointIndex[]}
    winRate[0] 即"禁选英雄阶段，我方阵容胜率XX%"——只看双方阵容、不含对局过程。
    视角为 `targetRoleId` 所在阵营（该局记录者）。

依赖私有的赛训营地客户端（登录态 + XXTEA 解密）：
    KPL_CAMP_TOOLS=/path/to/scrim-project/tools
    KPL_PEAK_REPO=/path/to/peak-bp-data

用法:
    python scripts/fetch_lineup_winrate.py --sleep 2.0
断点续跑：已完成的 game_key 记在 --checkpoint，重复运行自动跳过。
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

ROOT = Path(__file__).resolve().parents[1]
PEAK_REPO = Path(os.environ.get("KPL_PEAK_REPO", "peak_bp_data_local"))
RATE_CODES = {"-30107", "-30108"}  # 操作频繁 / 需等待


def iter_games() -> list[dict]:
    games, seen = [], set()
    for f in (PEAK_REPO / "games").glob("*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                o = json.loads(line)
            except ValueError:
                continue
            if not o.get("bp_complete"):
                continue
            key = str(o.get("game_key") or "")
            if key in seen:
                continue
            parts = key.split("-", 2)          # relaySvr 可能为负，必须 maxsplit=2
            if len(parts) != 3:
                continue
            seen.add(key)
            games.append({
                "game_key": key,
                "gameSeq": parts[0],
                "gameSvr": parts[1],
                "relaySvr": parts[2],
                "roleId": str(o.get("source_role_id") or ""),
                "battle_time": o.get("battle_time"),
                "master_score": o.get("master_score"),
                "target_won": o.get("target_won"),
            })
    return games


def fetch_one(g: dict) -> dict:
    body = {"battleType": 16, "gameSeq": g["gameSeq"], "gameSvr": g["gameSvr"],
            "relaySvr": g["relaySvr"], "targetRoleId": g["roleId"]}
    r = camp_client.call("/game/winningtrend", body)
    b = r.get("body") or {}
    code = r.get("returnCode")
    d = b.get("data") if isinstance(b, dict) else None
    out = {"game_key": g["game_key"], "code": code,
           "msg": str(b.get("returnMsg") or "")[:60] if isinstance(b, dict) else ""}
    if isinstance(d, dict) and isinstance(d.get("winRate"), list) and d["winRate"]:
        out["lineup_winrate"] = d["winRate"][0]
        out["winrate_curve"] = d["winRate"]
        out["key_point_index"] = d.get("keyPointIndex")
        out["n_points"] = len(d["winRate"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sleep", type=float, default=2.0)
    ap.add_argument("--limit", type=int, default=0, help="0 = 全部")
    ap.add_argument("--checkpoint", type=Path,
                    default=ROOT / "data/processed/lineup_winrate.jsonl")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "data/processed/lineup_winrate.parquet")
    ap.add_argument("--max-backoff", type=float, default=120.0)
    args = ap.parse_args()

    games = iter_games()
    done = set()
    if args.checkpoint.exists():
        for line in args.checkpoint.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("lineup_winrate") is not None:
                done.add(rec["game_key"])
    todo = [g for g in games if g["game_key"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[plan] total={len(games)} done={len(done)} todo={len(todo)} "
          f"eta={len(todo)*args.sleep/3600:.2f}h", flush=True)

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    ok = fail = 0
    with args.checkpoint.open("a", encoding="utf-8") as fh:
        for i, g in enumerate(todo, 1):
            backoff = args.sleep
            for attempt in range(4):
                try:
                    rec = fetch_one(g)
                except SystemExit as e:
                    print(f"[auth] {e}", flush=True)
                    raise
                except Exception as e:  # 网络抖动
                    rec = {"game_key": g["game_key"], "code": "EXC", "msg": str(e)[:60]}
                if rec.get("lineup_winrate") is not None:
                    break
                if str(rec.get("code")) in RATE_CODES or rec.get("code") == "EXC":
                    time.sleep(backoff)
                    backoff = min(backoff * 2, args.max_backoff)
                    continue
                break
            rec.update({"battle_time": g["battle_time"], "roleId": g["roleId"],
                        "master_score": g["master_score"], "target_won": g["target_won"]})
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if rec.get("lineup_winrate") is not None:
                ok += 1
            else:
                fail += 1
            if i % 25 == 0:
                print(f"[{i}/{len(todo)}] ok={ok} fail={fail} "
                      f"last={rec.get('game_key')} wr={rec.get('lineup_winrate')}", flush=True)
            time.sleep(args.sleep)

    # 汇总成 parquet
    import pandas as pd
    rows = []
    for line in args.checkpoint.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    df = pd.DataFrame(rows)
    df.to_parquet(args.out, index=False)
    print(f"[done] ok={ok} fail={fail} rows={len(df)} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
