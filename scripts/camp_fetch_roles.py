"""Fetch Camp role list and fill roleId/gameOpenId into camp_auth.json.

The QR login response does not always include gameRoleId/gameOpenId.  This
script calls the role-list endpoint with the saved login token, selects a
role, and writes the fields required by /game/morebattlelist and
/game/battledetail.

Usage:
    python scripts/camp_fetch_roles.py
    python scripts/camp_fetch_roles.py --role-id 3216683835
"""

from __future__ import annotations

import argparse
import json
import sys
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from camp_crypto import parse_json_response

ROLE_URL = "https://ssl.kohsocialapp.qq.com:10001/game/allrolelistv3"
CLIENT_HEADERS = {
    "cChannelId": "10003391",
    "cClientVersionCode": "2057957801",
    "cClientVersionName": "10.111.0323",
    "cCurrentGameId": "20001",
    "cGameId": "20001",
    "cGzip": "1",
    "cIsArm64": "true",
    "cSupportArm64": "true",
    "cSystem": "android",
    "cSystemVersionCode": "34",
    "cSystemVersionName": "14",
    "cpuHardware": "qcom",
    "gameId": "20001",
    "tinkerId": "2057957801_64_0",
}


def _mask(value: str, keep: int = 3) -> str:
    value = str(value or "")
    return value[:keep] + "***" + value[-keep:] if len(value) > keep * 2 else "***"


def post_form(url: str, form: dict, headers: dict, timeout: int = 20) -> tuple[int, dict, str]:
    req = urllib.request.Request(
        url,
        data=urllib.parse.urlencode(form).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", "ignore")
            return resp.status, json.loads(text), text
    except urllib.error.HTTPError as exc:
        text = exc.read().decode("utf-8", "ignore")
        return exc.code, {"raw": text}, text


def fetch_roles(auth: dict) -> list[dict]:
    headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "NOENCRYPT": "1",
        "X-Client-Proto": "https",
        "User-Agent": "okhttp/4.9.1",
        "token": auth["token"],
        "userId": auth["userId"],
    }
    form = {
        "friendUserId": auth["userId"],
        "token": auth["token"],
        "userId": auth["userId"],
    }
    status, payload, text = post_form(ROLE_URL, form, headers)
    if status != 200 or str(payload.get("returnCode")) != "0":
        raise SystemExit(f"角色列表请求失败: status={status} {text[:600]}")
    roles = payload.get("data") or []
    if not isinstance(roles, list):
        raise SystemExit(f"角色列表格式异常: {text[:600]}")
    return roles


def validate(auth: dict) -> None:
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "okhttp/4.9.1",
        "Origin": "https://camp.qq.com",
        "Referer": "https://camp.qq.com/",
        "gameOpenId": auth.get("gameOpenId", ""),
        "openId": auth.get("openId", ""),
        "token": auth.get("token", ""),
        "gameRoleId": auth.get("roleId", ""),
        "userId": auth.get("userId", ""),
        **CLIENT_HEADERS,
    }
    body = {
        "lastTime": 0,
        "recommendPrivacy": 0,
        "apiVersion": 5,
        "friendRoleId": str(auth["roleId"]),
        "isMultiGame": 1,
        "friendUserId": str(auth["userId"]),
        "option": 0,
    }
    req = urllib.request.Request(
        "https://kohcamp.qq.com/game/morebattlelist",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read()
        payload = parse_json_response(raw, auth.get("userKey"))
    except urllib.error.HTTPError as exc:
        print("[validate] HTTP", exc.code, exc.read().decode("utf-8", "ignore")[:500])
        return
    except ValueError as exc:
        print("[validate] decrypt/parse failed:", exc)
        return
    code = str(payload.get("returnCode"))
    data = payload.get("data") or {}
    print(
        "[validate] morebattlelist returnCode=",
        code,
        "list=",
        len(data.get("list") or []),
        "invisible=",
        data.get("invisible"),
        "hasMore=",
        data.get("hasMore"),
    )
    if code == "-30314":
        print("[validate] -30314: auth headers still incomplete/mismatched")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--auth", type=Path, default=Path(".secrets/camp_auth.json"))
    parser.add_argument("--role-id", default=None, help="pick a specific roleId; default main/first")
    parser.add_argument("--no-validate", action="store_true")
    args = parser.parse_args()

    auth = json.loads(args.auth.read_text(encoding="utf-8"))
    roles = fetch_roles(auth)
    print(f"[roles] n={len(roles)}")
    for r in roles:
        print(
            "  roleId=",
            _mask(r.get("roleId")),
            "roleName=",
            r.get("roleName"),
            "roleJob=",
            r.get("roleJob"),
            "area=",
            r.get("areaId"),
            r.get("areaName"),
            "server=",
            r.get("serverId"),
            r.get("serverName"),
            "main=",
            r.get("isMainUin"),
        )
    if args.role_id:
        role = next((r for r in roles if str(r.get("roleId")) == str(args.role_id)), None)
        if role is None:
            raise SystemExit(f"roleId {args.role_id} not found")
    else:
        role = next((r for r in roles if r.get("isMainUin")), roles[0])

    auth.update(
        {
            "roleId": str(role.get("roleId") or ""),
            "gameOpenId": str(role.get("openid") or auth.get("gameOpenId") or ""),
            "openId": str(role.get("uin") or auth.get("openId") or ""),
            "gameServerId": str(role.get("serverId") or auth.get("gameServerId") or ""),
            "areaId": str(role.get("areaId") or auth.get("areaId") or "1"),
            "roleName": str(role.get("roleName") or ""),
            "roleJob": str(role.get("roleJob") or ""),
            "serverName": str(role.get("serverName") or ""),
            "areaName": str(role.get("areaName") or ""),
        }
    )
    args.auth.write_text(json.dumps(auth, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        os.chmod(args.auth, 0o600)
    except OSError:
        pass
    print(
        "[auth] updated roleId=",
        auth["roleId"],
        "gameOpenId=",
        _mask(auth["gameOpenId"]),
        "openId=",
        _mask(auth["openId"]),
        "areaId=",
        auth["areaId"],
        "gameServerId=",
        auth["gameServerId"],
    )
    if not args.no_validate:
        validate(auth)


if __name__ == "__main__":
    main()
