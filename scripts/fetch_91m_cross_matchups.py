"""Crawl a cross-role 91m matchup slice (default: jungle vs marksman).

``getExplorer`` accepts a position per camp, so we can ask:

    blue jungler (position 3) vs red marksman (position 2)

and the reverse orientation.  Combining both gives a side-adjusted estimate of
"jungler J's team beats marksman A's team".  This is a team-level cross-role
signal, not a pure lane counter.

Outputs a compact NPZ plus coverage/example report.  Raw JSONL shards allow an
interrupted run to resume.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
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
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"GET failed {params}: {last}")


def fetch_pool(s: requests.Session, cid: int) -> list[dict]:
    payload = get_json(
        s, {"type": "getRanking", "aid": 0, "bid": 0, "cid": cid, "did": 0, "eid": "b"}
    )
    rows = ((payload.get("data") or {}).get("result") or {}).get("rows") or []
    seen: set[int] = set()
    pool: list[dict] = []
    for row in rows:
        hid = row.get("id")
        if hid is None or int(hid) in seen:
            continue
        seen.add(int(hid))
        pool.append({"hero_id": int(hid), "hero_name": row.get("name") or str(hid)})
    return pool


def fetch_pair(
    s: requests.Session,
    blue_cid: int,
    red_cid: int,
    blue_id: int,
    red_id: int,
    retries: int = 4,
) -> dict:
    payload = {
        "blueCamp": [{"id": blue_id, "position": POSITION_BY_CID[blue_cid]}],
        "redCamp": [{"id": red_id, "position": POSITION_BY_CID[red_cid]}],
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
                "blue_cid": blue_cid,
                "red_cid": red_cid,
                "blue_id": blue_id,
                "red_id": red_id,
                "n": int(base.get("allPickTimes") or 0),
                "blue_wins": int(base.get("campWinTimes_1") or 0),
                "red_wins": int(base.get("campWinTimes_2") or 0),
                "blue_win_rate": base.get("campWinRate_1"),
                "red_win_rate": base.get("campWinRate_2"),
                "status": "ok",
            }
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.2 * (attempt + 1) + random.random() * 0.4)
    return {
        "blue_cid": blue_cid,
        "red_cid": red_cid,
        "blue_id": blue_id,
        "red_id": red_id,
        "n": 0,
        "status": "error",
        "error": str(last)[:300],
    }


def key(row: dict) -> str:
    return f"{row['blue_cid']}:{row['red_cid']}:{row['blue_id']}:{row['red_id']}"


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
                done.add(key(row))
    return done


def crawl(args: argparse.Namespace) -> None:
    args.raw.mkdir(parents=True, exist_ok=True)
    s = session()
    pools = {cid: fetch_pool(s, cid) for cid in (args.role_a, args.role_b)}
    for cid, pool in pools.items():
        print(f"[cross] cid={cid} {ROLE_BY_CID[cid]}: {len(pool)} heroes", flush=True)
    (args.raw / "pools.json").write_text(
        json.dumps({str(k): v for k, v in pools.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    a_ids = [int(h["hero_id"]) for h in pools[args.role_a]]
    b_ids = [int(h["hero_id"]) for h in pools[args.role_b]]
    tasks: list[tuple[int, int, int, int]] = []
    for a in a_ids:
        for b in b_ids:
            if a == b:
                # Same hero on both sides is rejected by the API (mirror match).
                continue
            tasks.append((args.role_a, args.role_b, a, b))
            tasks.append((args.role_b, args.role_a, b, a))

    shard_paths = [args.raw / f"cross_{i:02d}.jsonl" for i in range(max(1, args.workers))]
    done = load_done(shard_paths)
    pending = [
        t for t in tasks
        if f"{t[0]}:{t[1]}:{t[2]}:{t[3]}" not in done
    ]
    print(
        f"[cross] tasks={len(tasks)} done={len(tasks) - len(pending)} pending={len(pending)} "
        f"workers={args.workers} delay={args.delay}s",
        flush=True,
    )
    if args.max_requests:
        pending = pending[: args.max_requests]
        print(f"[cross] capped to {len(pending)} requests", flush=True)

    handles = {
        i: p.open("a", encoding="utf-8", buffering=1)
        for i, p in enumerate(shard_paths)
    }
    counters = {"ok": 0, "zero": 0, "error": 0}
    lock = threading.Lock()
    started = time.time()

    def run(task: tuple[int, int, int, int], slot: int) -> dict:
        blue_cid, red_cid, blue_id, red_id = task
        time.sleep(args.delay + random.random() * args.delay)
        return fetch_pair(s, blue_cid, red_cid, blue_id, red_id) | {"slot": slot}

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
                    print(
                        f"[cross] {i}/{len(pending)} ok={counters['ok']} "
                        f"zero={counters['zero']} err={counters['error']} "
                        f"{rate:.2f} req/s eta={(len(pending) - i) / max(rate, 1e-6) / 60:.1f}min",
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
        raise SystemExit("no raw rows")
    df = pd.DataFrame(rows)
    df = df[df["status"] == "ok"].copy()
    df["key"] = (
        df["blue_cid"].astype(str) + ":" + df["red_cid"].astype(str)
        + ":" + df["blue_id"].astype(str) + ":" + df["red_id"].astype(str)
    )
    return df.drop_duplicates("key", keep="last")


def build(args: argparse.Namespace) -> None:
    pools_doc = json.loads((args.raw / "pools.json").read_text(encoding="utf-8"))
    pools = {int(k): v for k, v in pools_doc.items()}
    names = {int(h["hero_id"]): h["hero_name"] for p in pools.values() for h in p}
    df = load_raw(sorted(args.raw.glob("cross_*.jsonl")))

    a_ids = sorted(int(h["hero_id"]) for h in pools[args.role_a])
    b_ids = sorted(int(h["hero_id"]) for h in pools[args.role_b])
    aidx = {h: i for i, h in enumerate(a_ids)}
    bidx = {h: i for i, h in enumerate(b_ids)}
    shape = (len(a_ids), len(b_ids))
    n_ab = np.zeros(shape, dtype=np.int32)
    w_ab = np.zeros(shape, dtype=np.int32)
    n_ba = np.zeros(shape, dtype=np.int32)
    w_ba = np.zeros(shape, dtype=np.int32)
    rate_ab = np.full(shape, np.nan, dtype=np.float32)
    rate_ba = np.full(shape, np.nan, dtype=np.float32)

    for row in df.itertuples(index=False):
        if int(row.blue_cid) == args.role_a:
            i, j = aidx[int(row.blue_id)], bidx[int(row.red_id)]
            n_ab[i, j] = int(row.n)
            w_ab[i, j] = int(row.blue_wins)
            if row.n:
                rate_ab[i, j] = float(row.blue_win_rate) / 100.0
        else:
            i, j = aidx[int(row.red_id)], bidx[int(row.blue_id)]
            n_ba[i, j] = int(row.n)
            w_ba[i, j] = int(row.blue_wins)
            if row.n:
                rate_ba[i, j] = float(row.blue_win_rate) / 100.0

    total = n_ab + n_ba
    combined = np.full(shape, np.nan, dtype=np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        combined = np.where(total > 0, (w_ab + (n_ba - w_ba)) / total, np.nan)
    combined = combined.astype(np.float32)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        a_role=np.asarray([ROLE_BY_CID[args.role_a]]),
        b_role=np.asarray([ROLE_BY_CID[args.role_b]]),
        a_ids=np.asarray(a_ids, dtype=np.int64),
        b_ids=np.asarray(b_ids, dtype=np.int64),
        n_a_blue=n_ab,
        wins_a_blue=w_ab,
        n_b_blue=n_ba,
        wins_b_blue=w_ba,
        rate_a_blue=rate_ab,
        rate_b_blue=rate_ba,
        combined_win=combined,
        combined_n=total,
    )

    def top(hero_id: int, is_a: bool, k: int = 5, min_n: int = 200):
        rows = []
        if is_a:
            i = aidx.get(hero_id)
            if i is None:
                return []
            for j, other in enumerate(b_ids):
                if total[i, j] >= min_n and np.isfinite(combined[i, j]):
                    rows.append((names.get(other, other), int(total[i, j]), float(combined[i, j])))
        else:
            j = bidx.get(hero_id)
            if j is None:
                return []
            for i, other in enumerate(a_ids):
                if total[i, j] >= min_n and np.isfinite(combined[i, j]):
                    rows.append((names.get(other, other), int(total[i, j]), float(1.0 - combined[i, j])))
        rows.sort(key=lambda x: -x[2])
        return {"best": rows[:k], "worst": rows[-k:][::-1]}

    summary = {
        "a_role": ROLE_BY_CID[args.role_a],
        "b_role": ROLE_BY_CID[args.role_b],
        "a_heroes": len(a_ids),
        "b_heroes": len(b_ids),
        "pairs": int(shape[0] * shape[1]),
        "pairs_with_games": int((total > 0).sum()),
        "pairs_n_ge_100": int((total >= 100).sum()),
        "pairs_n_ge_1000": int((total >= 1000).sum()),
        "median_n": float(np.median(total[total > 0])) if (total > 0).any() else 0.0,
        "examples": {},
        "built_at": datetime.now().isoformat(timespec="seconds"),
    }
    for hid in args.example_a:
        summary["examples"][names.get(hid, str(hid))] = top(hid, True)
    for hid in args.example_b:
        summary["examples"][names.get(hid, str(hid))] = top(hid, False)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--role-a", type=int, default=4, help="blue-side role cid (4=打野)")
    ap.add_argument("--role-b", type=int, default=3, help="red-side role cid (3=发育路)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--delay", type=float, default=0.2)
    ap.add_argument("--max-requests", type=int, default=0)
    ap.add_argument("--example-a", default="502,531,517,533,107")
    ap.add_argument("--example-b", default="519,584,548,199,111")
    ap.add_argument(
        "--raw",
        type=Path,
        default=ROOT / "data/processed/91m/cross_jungle_adc_raw",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data/processed/91m/cross_jungle_adc.npz",
    )
    ap.add_argument(
        "--report",
        type=Path,
        default=ROOT / "reports/91m_cross_jungle_adc.json",
    )
    ap.add_argument("--build-only", action="store_true")
    args = ap.parse_args()
    args.example_a = [int(x) for x in args.example_a.split(",") if x.strip()]
    args.example_b = [int(x) for x in args.example_b.split(",") if x.strip()]
    if not args.build_only:
        crawl(args)
    build(args)


if __name__ == "__main__":
    main()
