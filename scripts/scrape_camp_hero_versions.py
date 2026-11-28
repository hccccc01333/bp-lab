"""Fetch Camp hero balance-change history (public H5 endpoint).

Endpoint:
    POST https://kohcamp.qq.com/hero/getheroversionlist
    {"cSystem":"android","h5Get":1,"heroId":<id>}

No login is required.  Output is one JSON list per hero under
``data/external/camp_hero_versions``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = "https://kohcamp.qq.com/hero/getheroversionlist"
OUT = ROOT / "data/external/camp_hero_versions"


def fetch(hero_id: int) -> dict:
    body = {"cSystem": "android", "h5Get": 1, "heroId": hero_id}
    req = urllib.request.Request(
        API,
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json, text/plain, */*",
            "Origin": "https://camp.qq.com",
            "Referer": "https://camp.qq.com/",
            "User-Agent": "Mozilla/5.0 (Linux; Android 13) AppleWebKit/537.36 Mobile Safari/537.36;GameHelper;",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--sleep", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    spec = json.loads((ROOT / "data/models/feature_spec_full.json").read_text(encoding="utf-8"))
    hero_ids = [int(x) for x in spec["hero_ids"]]
    if args.limit:
        hero_ids = hero_ids[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    ok = 0
    for i, hid in enumerate(hero_ids, 1):
        try:
            payload = fetch(hid)
        except Exception as exc:
            print(f"[hero-version] {hid} ERR {exc}", flush=True)
            continue
        if str(payload.get("returnCode")) != "0":
            print(f"[hero-version] {hid} code={payload.get('returnCode')} {payload.get('returnMsg')}", flush=True)
            continue
        data = payload.get("data") or []
        (args.out / f"{hid}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        ok += 1
        if i % 20 == 0:
            print(f"[hero-version] {i}/{len(hero_ids)} ok={ok}", flush=True)
        time.sleep(args.sleep)
    print(f"[hero-version] done ok={ok} dir={args.out}", flush=True)


if __name__ == "__main__":
    main()
