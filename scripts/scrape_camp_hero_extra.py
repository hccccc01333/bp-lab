"""Fetch Camp hero relation data (counters / duo / triple combinations).

The endpoint is the Camp App hero-detail endpoint:

    POST https://ssl.kohsocialapp.qq.com:10001/hero/getheroextrainfo

It requires the account owner's Camp login state.  This script reads the local
auth file, never prints/saves the token, and makes one low-rate request per
hero.  Output is raw per-hero JSON plus a compact relation table.

Fields (confirmed from a public dated sample):
  kzInfo.list   -> heroes this hero counters, kzParam
  bkzInfo.list  -> heroes that counter this hero, bkzParam
  dfInfo.list   -> duo combinations, showRate/winRate
  tfInfo.list   -> triple combinations, showRate/winRate
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from camp_crypto import parse_json_response  # noqa: E402

API = "https://ssl.kohsocialapp.qq.com:10001/hero/getheroextrainfo"
DEFAULT_AUTH = ROOT / ".secrets/camp_auth.json"
DEFAULT_HEADERS = ROOT / ".secrets/camp_app_headers.json"
DEFAULT_OUT = ROOT / "data/external/camp_hero_extra"


def load_auth(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"auth file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def headers() -> dict[str, str]:
    return {
        "accept": "application/json, text/plain, */*",
        "origin": "https://image.ttwz.qq.com",
        "user-agent": (
            "Mozilla/5.0 (Linux; Android 9.0; MI 8) AppleWebKit/537.36 "
            "Mobile Safari/537.36;GameHelper; smobagamehelper;"
        ),
        "x-requested-with": "com.tencent.gamehelper.smoba",
        "q-ua2": (
            "QV=3&PL=ADR&PR=TRD&PP=com.tencent.gamehelper.smoba&PPVN=4.53.409"
            "&TBSVC=43697&CO=BK&COVC=044329&PB=GE&VE=GA&DE=PHONE&CHID=0"
            "&LCID=9422&MO= MI8 &RL=1080*2028&OS=9&API=28"
        ),
        "q-guid": "20ea838fc9e72cfe8f8faaee1d0688cb",
        "q-auth": "31045b957cf33acf31e40be2f3e71c5217597676a9729f1b",
    }


def params(auth: dict, hero_id: int) -> dict[str, str]:
    return {
        "heroid": str(hero_id),
        "heroId": str(hero_id),
        "appVersion": "2020453409",
        "role": "",
        "toOpenid": "",
        "serverName": str(auth.get("serverName", "")),
        "serverId": str(auth.get("gameServerId", "")),
        "wi": "1",
        "areaName": str(auth.get("areaName", "")),
        "nickname": str(auth.get("nickname", "")),
        "qi": "1",
        "roleLevel": "30",
        "gameId": "20001",
        "roleId": str(auth.get("roleId", "")),
        "uniqueRoleId": str(auth.get("roleId", "")),
        "appVersionName": "4.53.409",
        "userId": str(auth.get("userId", "")),
        "gameOpenid": str(auth.get("gameOpenId", "")),
        "token": str(auth.get("token", "")),
        "isMainRole": "1",
        "appOpenid": str(auth.get("openId", "")),
        "areaId": str(auth.get("areaId", "")),
        "zn": str(auth.get("areaName", "")),
        "platid": "1",
        "roleJob": str(auth.get("roleJob", "")),
        "roleName": str(auth.get("roleName", "")),
        "z": str(auth.get("gameServerId", "")),
        "algorithm": "v2",
        "appid": "wxf4b1e8a3e9aaf978",
        "encode": "2",
        "openid": str(auth.get("openId", "")),
        "sig": "",
        "source": "smoba_zhushou",
        "timestamp": "",
        "version": "3.1.96a",
        "msdkEncodeParam": "",
        "gameOpenId": str(auth.get("gameOpenId", "")),
        "cSystem": "android",
        "msdkToken": "",
        "h5Get": "1",
    }


def load_app_request(path: Path) -> tuple[str, dict[str, str], dict[str, str]] | None:
    """Load a captured App request: URL/params/headers.

    Accepted shapes:
      {"url": "...", "headers": {...}}
      {"params": {...}, "headers": {...}}
      {"headers": {...}, ...}  (params are the remaining top-level keys)
    """
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return None
    headers = raw.get("headers") or raw.get("header") or {}
    if not isinstance(headers, dict):
        headers = {}
    headers = {
        str(k): str(v)
        for k, v in headers.items()
        if not str(k).startswith(":") and str(k).lower() not in ("content-length",)
    }
    url = str(raw.get("url") or API)
    params = {}
    parsed = urllib.parse.urlsplit(url)
    for k, vals in urllib.parse.parse_qs(parsed.query).items():
        params[k] = vals[-1]
    extra = raw.get("params") or {}
    if isinstance(extra, dict):
        params.update({str(k): str(v) for k, v in extra.items()})
    if not headers and not params:
        return None
    return url, headers, params


def fetch_one(
    hero_id: int,
    *,
    url: str = API,
    request_headers: dict[str, str] | None = None,
    base_params: dict[str, str] | None = None,
    auth: dict | None = None,
    user_key: str | None = None,
) -> dict:
    params = dict(base_params or (params(auth, hero_id) if auth else {}))
    params["heroid"] = str(hero_id)
    params["heroId"] = str(hero_id)
    req = urllib.request.Request(
        url + ("&" if "?" in url else "?") + urllib.parse.urlencode(params),
        headers=request_headers or headers(),
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        return parse_json_response(resp.read(), user_key)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--auth-file", type=Path, default=DEFAULT_AUTH)
    ap.add_argument("--headers-file", type=Path, default=DEFAULT_HEADERS,
                    help="captured App request JSON: url/params/headers")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--sleep", type=float, default=2.0)
    ap.add_argument("--limit", type=int, default=0, help="0 = all heroes in feature spec")
    args = ap.parse_args()

    auth = load_auth(args.auth_file)
    app_request = load_app_request(args.headers_file)
    if app_request is not None:
        req_url, req_headers, req_params = app_request
        print(f"[hero-extra] using captured App headers: {args.headers_file} (values hidden)", flush=True)
    else:
        req_url, req_headers, req_params = API, headers(), {}
        print(f"[hero-extra] no captured headers; using H5 auth (may be rejected): {args.headers_file}", flush=True)
    spec = json.loads((ROOT / "data/models/feature_spec_full.json").read_text(encoding="utf-8"))
    hero_ids = [int(x) for x in spec["hero_ids"]]
    if args.limit:
        hero_ids = hero_ids[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)

    ok = 0
    for i, hid in enumerate(hero_ids, 1):
        try:
            payload = fetch_one(
                hid,
                url=req_url,
                request_headers=req_headers if app_request is not None else None,
                base_params=req_params if app_request is not None else None,
                auth=None if app_request is not None else auth,
                user_key=auth.get("userKey"),
            )
        except Exception as exc:
            print(f"[hero-extra] {hid} ERR {exc}", flush=True)
            continue
        code = payload.get("returnCode", payload.get("result"))
        if str(code) not in ("0", "None"):
            print(f"[hero-extra] {hid} code={code} msg={payload.get('returnMsg')}", flush=True)
            if str(code) in ("-30003", "-30314"):
                print("[hero-extra] login expired; re-run scripts/camp_qr_login.py", flush=True)
                break
            continue
        data = payload.get("data") or {}
        (args.out / f"{hid}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        ok += 1
        if i % 10 == 0:
            print(f"[hero-extra] {i}/{len(hero_ids)} ok={ok}", flush=True)
        time.sleep(args.sleep)
    print(f"[hero-extra] done ok={ok} dir={args.out}", flush=True)


if __name__ == "__main__":
    main()
