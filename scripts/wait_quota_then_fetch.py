"""等待营地接口配额恢复，然后自动补抓剩余局。

背景：批量抓取（fetch_lineup_winrate.py）因账号级限流（-30107）中断，
且限流有较长的恢复窗口。本脚本每 --interval 秒用一次探针请求检测配额，
一旦恢复就直接把 fetch_lineup_winrate 跑起来（它按 game_key 断点续跑）。

用法:
    python scripts/wait_quota_then_fetch.py
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

TOOLS = os.environ.get("KPL_CAMP_TOOLS")
if not TOOLS or not Path(TOOLS).is_dir():
    raise SystemExit("set KPL_CAMP_TOOLS to the directory containing camp_client.py")
sys.path.insert(0, TOOLS)
import camp_client  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KPL_REPLAYS = Path(os.environ.get("KPL_REPLAYS_DIR", ""))
STATUS = ROOT / "data/processed/quota_wait_status.json"


def probe() -> tuple[str, str]:
    """用一局 KPL 对局当探针（不影响巅峰赛标签的业务语义）。"""
    dirs = sorted([p for p in KPL_REPLAYS.iterdir() if p.is_dir() and p.name.startswith("camp-")]) \
        if KPL_REPLAYS.is_dir() else []
    if not dirs:
        return "NOREPLAY", "KPL_REPLAYS_DIR not set or empty"
    m = json.loads((dirs[0] / "meta.json").read_text(encoding="utf-8"))
    body = {"battleType": 16, "gameSeq": str(m["gameSeq"]), "gameSvr": str(m["gameSvr"]),
            "relaySvr": str(m["relaySvr"]), "targetRoleId": str(m.get("playerId") or "")}
    try:
        r = camp_client.call("/game/winningtrend", body)
    except SystemExit as e:
        return "AUTH", str(e)[:60]
    code = str(r.get("returnCode") or "")
    b = r.get("body") or {}
    msg = str(b.get("returnMsg") or "")[:60]
    return code or "OK", msg


def write_status(payload: dict) -> None:
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=300.0)
    ap.add_argument("--max-wait-hours", type=float, default=8.0)
    ap.add_argument("--fetch-sleep", type=float, default=3.0)
    args = ap.parse_args()

    started = time.time()
    attempt = 0
    while time.time() - started < args.max_wait_hours * 3600:
        attempt += 1
        code, msg = probe()
        waiting = code in ("-30107", "-30108")
        write_status({"attempt": attempt, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                      "code": code, "msg": msg, "waiting": waiting,
                      "elapsed_min": round((time.time() - started) / 60, 1)})
        print(f"[{attempt}] probe code={code} msg={msg!r} waiting={waiting}", flush=True)
        if not waiting:
            print("[go] quota available -> start backfill", flush=True)
            cmd = [sys.executable, str(ROOT / "scripts/fetch_lineup_winrate.py"),
                   "--sleep", str(args.fetch_sleep)]
            rc = subprocess.call(cmd)
            print(f"[fetch] exit={rc}", flush=True)
            write_status({"attempt": attempt, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                          "code": "FETCH_DONE", "msg": f"exit={rc}", "waiting": False})
            return
        time.sleep(args.interval)

    write_status({"attempt": attempt, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                  "code": "TIMEOUT", "msg": "quota never recovered", "waiting": True})
    print("[timeout] quota did not recover within window", flush=True)


if __name__ == "__main__":
    main()
