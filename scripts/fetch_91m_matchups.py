"""Crawl 91m peak-ladder hero-vs-hero matchup stats.

The public ``getExplorer`` endpoint takes two camps of up to 5 heroes.  With a
single hero per camp it returns the number of games where that hero was on the
blue side in a given position against the other hero on the red side:

    POST https://api.91m.top/hero/app?type=getExplorer&gameType=wzry
    extraData={"blueCamp":[{"id":509,"position":4}],
               "redCamp":[{"id":525,"position":4}]}

Response ``data.base`` contains ``allPickTimes``, ``campWinTimes_1`` and
``campWinRate_1`` (blue-side win rate).  Querying both directions lets us build
a side-adjusted matchup matrix.

Only same-role pairs are crawled.  Role pools come from ``getRanking`` with
``cid=1..5`` (对抗路/中路/发育路/打野/游走).  Raw rows are appended to shard
JSONL files so an interrupted run resumes without repeating requests.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
API = "https://api.91m.top/hero/app"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
    "Referer": "https://pvp.91m.top/explorer",
}
ROLE_BY_CID = {1: "对抗路", 2: "中路", 3: "发育路", 4: "打野", 5: "游走"}
POSITION_BY_CID = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}


def session() -> requests.Session:
    s = requests.Session()
    s.headers.update(HEADERS)
    return s


def get_json(s: requests.Session, params: dict, retries: int = 3) -> dict:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            r = s.get(API, params={"gameType": "wzry", **params}, timeout=45)
            r.raise_for_status()
            return r.json()
        except Exception as exc:  # noqa: BLE001 - network retries
            last = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"GET failed {params}: {last}")


def fetch_role_pools(s: requests.Session, cids: Iterable[int]) -> dict[int, list[dict]]:
    pools: dict[int, list[dict]] = {}
    for cid in cids:
        payload = get_json(
            s,
            {"type": "getRanking", "aid": 0, "bid": 0, "cid": cid, "did": 0, "eid": "b"},
        )
        rows = ((payload.get("data") or {}).get("result") or {}).get("rows") or []
        seen: set[int] = set()
        pool = []
        for row in rows:
            hid = row.get("id")
            if hid is None:
                continue
            hid = int(hid)
            if hid in seen:
                continue
            seen.add(hid)
            pool.append({"hero_id": hid, "hero_name": row.get("name") or str(hid)})
        pools[cid] = pool
        print(f"[role] cid={cid} {ROLE_BY_CID[cid]}: {len(pool)} heroes", flush=True)
        time.sleep(0.3)
    return pools


def fetch_pair(s: requests.Session, cid: int, blue_id: int, red_id: int, retries: int = 4) -> dict:
    position = POSITION_BY_CID[cid]
    payload = {
        "blueCamp": [{"id": blue_id, "position": position}],
        "redCamp": [{"id": red_id, "position": position}],
    }
    body = {"extraData": json.dumps(payload, ensure_ascii=False)}
    last: Exception | None = None
    for attempt in range(retries):
        try:
            r = s.post(
                API,
                params={"type": "getExplorer", "gameType": "wzry"},
                data=body,
                timeout=45,
            )
            r.raise_for_status()
            doc = r.json()
            status = doc.get("status") or {}
            data = doc.get("data")
            if status.get("code") != 200 or not isinstance(data, dict) or "base" not in data:
                raise RuntimeError(f"api code={status.get('code')} data={str(data)[:80]}")
            base = data["base"]
            return {
                "cid": cid,
                "position": position,
                "blue_id": blue_id,
                "red_id": red_id,
                "n": int(base.get("allPickTimes") or 0),
                "blue_wins": int(base.get("campWinTimes_1") or 0),
                "red_wins": int(base.get("campWinTimes_2") or 0),
                "blue_win_rate": base.get("campWinRate_1"),
                "red_win_rate": base.get("campWinRate_2"),
                "status": "ok",
            }
        except Exception as exc:  # noqa: BLE001 - network/API retries
            last = exc
            time.sleep(1.2 * (attempt + 1) + random.random() * 0.4)
    return {
        "cid": cid,
        "position": position,
        "blue_id": blue_id,
        "red_id": red_id,
        "n": 0,
        "status": "error",
        "error": str(last)[:300],
    }


def load_done(paths: list[Path]) -> set[str]:
    done: set[str] = set()
    for path in paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("status") != "ok":
                    continue
                done.add(f"{row['cid']}:{row['blue_id']}:{row['red_id']}")
    return done


def task_key(cid: int, blue_id: int, red_id: int) -> str:
    return f"{cid}:{blue_id}:{red_id}"


def crawl(args: argparse.Namespace) -> None:
    cids = [int(x) for x in args.roles.split(",") if x.strip()]
    args.raw.mkdir(parents=True, exist_ok=True)
    s = session()
    pools = fetch_role_pools(s, cids)
    (args.raw / "role_pools.json").write_text(
        json.dumps(pools, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    tasks: list[tuple[int, int, int]] = []
    for cid in cids:
        pool = pools[cid]
        if args.limit_per_role:
            pool = pool[: args.limit_per_role]
        ids = [int(h["hero_id"]) for h in pool]
        for a in ids:
            for b in ids:
                if a != b:
                    tasks.append((cid, a, b))

    shard_paths = [args.raw / f"matchups_{i:02d}.jsonl" for i in range(max(1, args.workers))]
    done = load_done(shard_paths)
    pending = [t for t in tasks if task_key(*t) not in done]
    print(
        f"[crawl] tasks={len(tasks)} done={len(tasks) - len(pending)} pending={len(pending)} "
        f"workers={args.workers} delay={args.delay}s",
        flush=True,
    )
    if args.max_requests:
        pending = pending[: args.max_requests]
        print(f"[crawl] capped to {len(pending)} requests", flush=True)

    lock = threading.Lock()
    counters = {"ok": 0, "error": 0, "zero": 0}
    started = time.time()

    def run(task: tuple[int, int, int], slot: int) -> dict:
        cid, a, b = task
        time.sleep(args.delay + random.random() * args.delay)
        return fetch_pair(s, cid, a, b) | {"slot": slot}

    slot_paths = {i: p for i, p in enumerate(shard_paths)}
    handles = {i: p.open("a", encoding="utf-8", buffering=1) for i, p in slot_paths.items()}
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(run, t, i % len(shard_paths)): t
                for i, t in enumerate(pending)
            }
            for i, fut in enumerate(as_completed(futures), 1):
                row = fut.result()
                slot = row.pop("slot")
                handles[slot].write(json.dumps(row, ensure_ascii=False) + "\n")
                with lock:
                    if row["status"] == "ok":
                        counters["ok"] += 1
                        if row["n"] == 0:
                            counters["zero"] += 1
                    else:
                        counters["error"] += 1
                if i % 100 == 0 or i == len(pending):
                    elapsed = time.time() - started
                    rate = i / max(elapsed, 1e-6)
                    eta = (len(pending) - i) / max(rate, 1e-6)
                    print(
                        f"[crawl] {i}/{len(pending)} ok={counters['ok']} "
                        f"zero={counters['zero']} err={counters['error']} "
                        f"{rate:.2f} req/s eta={eta / 60:.1f}min",
                        flush=True,
                    )
    finally:
        for fh in handles.values():
            fh.close()


def load_raw(paths: list[Path]) -> pd.DataFrame:
    rows = []
    for path in paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    if not rows:
        raise SystemExit("no raw matchup rows")
    df = pd.DataFrame(rows)
    df = df[df["status"] == "ok"].copy()
    df["key"] = df["cid"].astype(str) + ":" + df["blue_id"].astype(str) + ":" + df["red_id"].astype(str)
    df = df.drop_duplicates("key", keep="last")
    return df


def build(args: argparse.Namespace) -> None:
    pools_doc = json.loads((args.raw / "role_pools.json").read_text(encoding="utf-8"))
    pools = {int(k): v for k, v in pools_doc.items()}
    df = load_raw(sorted(args.raw.glob("matchups_*.jsonl")))

    hero_ids = sorted({int(h["hero_id"]) for pool in pools.values() for h in pool})
    hidx = {h: i for i, h in enumerate(hero_ids)}
    n_roles, n_heroes = len(ROLE_BY_CID), len(hero_ids)
    win = np.full((n_roles, n_heroes, n_heroes), np.nan, dtype=np.float32)
    cnt = np.zeros((n_roles, n_heroes, n_heroes), dtype=np.int32)
    blue_wins = np.zeros((n_roles, n_heroes, n_heroes), dtype=np.int32)
    pool_mask = np.zeros((n_roles, n_heroes), dtype=bool)

    for cid, pool in pools.items():
        r = cid - 1
        for h in pool:
            pool_mask[r, hidx[int(h["hero_id"])]] = True

    for row in df.itertuples(index=False):
        r = int(row.cid) - 1
        a, b = hidx[int(row.blue_id)], hidx[int(row.red_id)]
        cnt[r, a, b] = int(row.n)
        blue_wins[r, a, b] = int(row.blue_wins)
        if row.n and row.blue_win_rate is not None:
            win[r, a, b] = float(row.blue_win_rate) / 100.0

    # Side-adjusted estimate for unordered pairs: blue(A vs B) + red(A vs B).
    combined = np.full_like(win, np.nan)
    combined_n = np.zeros_like(cnt)
    for r in range(n_roles):
        for a in range(n_heroes):
            for b in range(a + 1, n_heroes):
                n_ab, w_ab = int(cnt[r, a, b]), int(blue_wins[r, a, b])
                n_ba, w_ba = int(cnt[r, b, a]), int(blue_wins[r, b, a])
                n = n_ab + n_ba
                if n == 0:
                    continue
                # A wins when blue in (a,b) and when red in (b,a).
                wins_a = w_ab + (n_ba - w_ba)
                p_a = wins_a / n
                combined[r, a, b] = p_a
                combined[r, b, a] = 1.0 - p_a
                combined_n[r, a, b] = combined_n[r, b, a] = n

    # Beta-binomial shrinkage toward 50% (or toward the pair's combined rate).
    k = float(args.shrink_k)
    with np.errstate(invalid="ignore", divide="ignore"):
        shrunk = (win * cnt + 0.5 * k) / (cnt + k)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        hero_ids=np.asarray(hero_ids, dtype=np.int64),
        role_cids=np.asarray(sorted(pools), dtype=np.int64),
        role_names=np.asarray([ROLE_BY_CID[c] for c in sorted(pools)]),
        pool_mask=pool_mask,
        win_rate=win,
        n=cnt,
        blue_wins=blue_wins,
        combined_win=combined,
        combined_n=combined_n,
        shrunk=shrunk,
    )

    summary = {
        "raw_rows": len(df),
        "heroes": len(hero_ids),
        "roles": {ROLE_BY_CID[c]: len(pools[c]) for c in sorted(pools)},
        "cells": {},
        "examples": {},
    }
    names = {int(h["hero_id"]): h["hero_name"] for pool in pools.values() for h in pool}
    for cid in sorted(pools):
        r = cid - 1
        m = cnt[r] > 0
        summary["cells"][ROLE_BY_CID[cid]] = {
            "directed_pairs_with_games": int(m.sum()),
            "pairs_n_ge_100": int((cnt[r] >= 100).sum()),
            "pairs_n_ge_1000": int((cnt[r] >= 1000).sum()),
            "median_n": float(np.median(cnt[r][m])) if m.any() else 0.0,
        }
    for hid in args.example_heroes:
        hid = int(hid)
        if hid not in hidx:
            continue
        idx = hidx[hid]
        rows = []
        for r, cid in enumerate(sorted(pools)):
            if not pool_mask[r, idx]:
                continue
            for j in np.where(combined_n[r, idx] >= args.example_min_n)[0]:
                rows.append(
                    {
                        "role": ROLE_BY_CID[cid],
                        "opponent": names.get(hero_ids[j], str(hero_ids[j])),
                        "n": int(combined_n[r, idx, j]),
                        "win": round(float(combined[r, idx, j]), 4),
                    }
                )
        rows.sort(key=lambda x: -x["win"])
        summary["examples"][names.get(hid, str(hid))] = {
            "best": rows[:5],
            "worst": rows[-5:][::-1],
        }
    summary["built_at"] = datetime.now().isoformat(timespec="seconds")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roles", default="1,2,3,4,5", help="role cids (1=对抗路 ... 5=游走)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--delay", type=float, default=0.25, help="per-request sleep before sending")
    ap.add_argument("--limit-per-role", type=int, default=0, help="debug: only first N heroes per role")
    ap.add_argument("--max-requests", type=int, default=0, help="debug: cap total requests")
    ap.add_argument("--shrink-k", type=float, default=100.0)
    ap.add_argument("--example-heroes", default="509,519,140,502,521")
    ap.add_argument("--example-min-n", type=int, default=100)
    ap.add_argument("--raw", type=Path, default=ROOT / "data/processed/91m/matchup_raw")
    ap.add_argument("--out", type=Path, default=ROOT / "data/processed/91m/matchup_matrix.npz")
    ap.add_argument("--report", type=Path, default=ROOT / "reports/91m_matchups.json")
    ap.add_argument("--build-only", action="store_true")
    args = ap.parse_args()
    args.example_heroes = [x for x in args.example_heroes.split(",") if x.strip()]

    if not args.build_only:
        crawl(args)
    build(args)


if __name__ == "__main__":
    main()
