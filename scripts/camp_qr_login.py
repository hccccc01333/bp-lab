"""王者营地微信扫码登录（官方 WeChat QR + 营地换票）。

This is the normal login flow used by the Camp app / H5:

1. POST https://ssl.kohsocialapp.qq.com:10001/a/getwxsdkticket -> sdkTicket
2. GET  https://open.weixin.qq.com/connect/sdk/qrconnect -> uuid + QR image
3. GET  https://long.open.weixin.qq.com/connect/l/qrconnect -> scan status
4. POST https://ssl.kohsocialapp.qq.com:10001/user/login -> userId/token/encodeRes
5. decode encodeRes with the Camp public key -> userKey

The QR is displayed locally; you scan it with WeChat and confirm.  The script
saves the login state to .secrets/camp_auth.json (gitignored), never prints the
token, and performs one low-frequency validation request.

Usage:
    python scripts/camp_qr_login.py --qr-out runs/camp_login_qr.jpg
    # open runs/camp_login_qr.* and scan with WeChat
    # after success:
    python scripts/scrape_camp_player.py --auth-file .secrets/camp_auth.json ...
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import random
import re
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path

APPID_WX = "wxf4b1e8a3e9aaf978"
CAMP_BASE = "https://ssl.kohsocialapp.qq.com:10001"
WX_QR_URL = "https://open.weixin.qq.com/connect/sdk/qrconnect"
WX_POLL_URL = "https://long.open.weixin.qq.com/connect/l/qrconnect"

PUBLIC_KEY_B64 = (
    "MIGfMA0GCSqGSIb3DQEBAQUAA4GNADCBiQKBgQC0h62mV/zjJtFsNdfFNlxksfUOpjDI2KCcBrPiA8T7"
    "szABT4InLDTrdXAW84QyGNiazB0i7pgPCNGSAYbiJrCRutZ5jQsVS0Wg/RnXfwVQDJcAHJDjP5IXyroe"
    "LX7NUxDai8nPcpfRsvq6sneobyPexZSH0TlVSnecsJZTj5wu/wIDAQAB"
)

COMMON_HEADERS = {
    "Content-Encrypt": "",
    "Accept-Encrypt": "",
    "NOENCRYPT": "1",
    "X-Client-Proto": "https",
    "User-Agent": "okhttp/4.9.1",
}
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


def _pem(public_key_b64: str) -> str:
    chunks = [public_key_b64[i : i + 64] for i in range(0, len(public_key_b64), 64)]
    return "-----BEGIN PUBLIC KEY-----\n" + "\n".join(chunks) + "\n-----END PUBLIC KEY-----"


def _public_key():
    from cryptography.hazmat.primitives.serialization import load_pem_public_key

    return load_pem_public_key(_pem(PUBLIC_KEY_B64).encode("utf-8"))


def rsa_encrypt_chunked(data: bytes) -> bytes:
    from cryptography.hazmat.primitives.asymmetric import padding

    pub = _public_key()
    max_chunk = pub.key_size // 8 - 11
    out = bytearray()
    for offset in range(0, len(data), max_chunk):
        out += pub.encrypt(data[offset : offset + max_chunk], padding.PKCS1v15())
    return bytes(out)


def decode_encode_res(encode_res_b64: str) -> tuple[str, dict | None]:
    """Recover userKey from encodeRes; returns (userKey, full payload)."""
    if not encode_res_b64:
        return "", None
    import base64 as b64

    from cryptography.hazmat.primitives.asymmetric import padding

    pub = _public_key()
    raw = b64.b64decode(encode_res_b64)
    data: bytes | None = None
    try:
        data = pub.recover_data_from_signature(raw, padding.PKCS1v15(), None)
    except Exception:
        numbers = pub.public_numbers()
        size = (numbers.n.bit_length() + 7) // 8
        if len(raw) != size:
            return "", None
        message = pow(int.from_bytes(raw, "big"), numbers.e, numbers.n)
        buf = message.to_bytes(size, "big")
        if len(buf) < 2 or buf[0] != 0x00 or buf[1] != 0x01:
            return "", None
        sep = buf.find(b"\x00", 2)
        if sep < 0:
            return "", None
        data = buf[sep + 1 :]
    try:
        payload = json.loads(data.decode("utf-8"))
    except Exception:
        return "", None
    return str((payload or {}).get("userKey") or ""), payload


def request(method: str, url: str, headers: dict | None = None, data: bytes | None = None, timeout: float = 35.0):
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", "ignore")
            status = resp.status
    except urllib.error.HTTPError as exc:
        text = exc.read().decode("utf-8", "ignore")
        status = exc.code
    except Exception as exc:
        return 0, {"error": str(exc)}, str(exc)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = {"raw": text}
    return status, payload, text


def get_sdk_ticket(x_log_uid: str) -> str:
    status, payload, text = request(
        "POST", f"{CAMP_BASE}/a/getwxsdkticket", headers={**COMMON_HEADERS, "x-log-uid": x_log_uid}
    )
    if status != 200 or str(payload.get("returnCode")) != "0":
        raise SystemExit(f"获取 sdkTicket 失败: {text[:500]}")
    ticket = str((payload.get("data") or {}).get("sdkTicket") or "")
    if not ticket:
        raise SystemExit(f"获取 sdkTicket 失败，响应缺少 ticket: {text[:500]}")
    return ticket


def get_qr(ticket: str) -> tuple[str, str]:
    nonce = "".join(str(random.randint(0, 9)) for _ in range(8))
    timestamp = str(int(time.time()))
    signature = hashlib.sha1(
        f"appid={APPID_WX}&noncestr={nonce}&sdk_ticket={ticket}&timestamp={timestamp}".encode()
    ).hexdigest()
    query = urllib.parse.urlencode(
        {
            "appid": APPID_WX,
            "noncestr": nonce,
            "timestamp": timestamp,
            "scope": "snsapi_userinfo",
            "signature": signature,
        }
    )
    status, payload, text = request("GET", f"{WX_QR_URL}?{query}", headers=COMMON_HEADERS)
    if status != 200 or payload.get("errcode") != 0:
        raise SystemExit(f"获取二维码失败: {text[:500]}")
    qr_uuid = str(payload.get("uuid") or "")
    qr = payload.get("qrcode") or {}
    qr_b64 = str(payload.get("qrcodebase64") or qr.get("qrcodebase64") or "")
    if not qr_uuid or not qr_b64:
        raise SystemExit(f"获取二维码失败，响应不完整: {text[:500]}")
    return qr_uuid, qr_b64


def save_qr(qr_b64: str, path: Path) -> Path:
    if "," in qr_b64 and qr_b64.strip().startswith("data:"):
        qr_b64 = qr_b64.split(",", 1)[1]
    raw = base64.b64decode(qr_b64)
    if raw.startswith(b"\xff\xd8"):
        ext = ".jpg"
    elif raw.startswith(b"\x89PNG"):
        ext = ".png"
    elif raw.startswith(b"GIF8"):
        ext = ".gif"
    elif raw.startswith(b"RIFF"):
        ext = ".webp"
    else:
        ext = ".jpg"
    out = path.with_suffix(ext)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(raw)
    return out


def poll_once(qr_uuid: str) -> dict:
    query = urllib.parse.urlencode({"f": "json", "uuid": qr_uuid})
    status, payload, text = request("GET", f"{WX_POLL_URL}?{query}", headers=COMMON_HEADERS, timeout=35)
    if isinstance(payload, dict) and "raw" not in payload:
        return payload
    # Fallback: JS-style response text.
    err = re.search(r"wx_errcode\s*=\s*'?(\d+)", text)
    code = re.search(r"wx_code\s*=\s*'([^']*)'", text)
    return {"wx_errcode": int(err.group(1)) if err else 0, "wx_code": code.group(1) if code else None}


def device_payload() -> dict:
    ts = int(time.time() * 1000)
    device_id = secrets.token_hex(16)
    return {
        "timestamp": ts,
        "nonce": f":{secrets.token_hex(16)}:{ts}",
        "cDeviceId": device_id,
        "deviceid": device_id,
        "cDeviceImei": device_id[:15],
        "cDeviceMac": "02:00:00:00:00:00",
        "cDevicePPI": 480,
        "cDeviceScreenWidth": 1080,
        "cDeviceScreenHeight": 2400,
        "cDeviceBrand": "OnePlus",
        "cDeviceModel": "PHK110",
        "cDeviceMem": 12 * 1024 * 1024 * 1024,
        "cDeviceCPU": "SM8650",
        "cSystemVersionCode": "34",
        "cDeviceNet": "WIFI",
        "cDeviceSP": "China Mobile",
        "cDeviceOaid": device_id,
        "deviceLevel": 3,
        "px": 0,
        "py": 0,
        "wifi_ssid": "unknown",
        "wifi_mac": "02:00:00:00:00:00",
    }


def login_with_code(code: str, x_log_uid: str) -> dict:
    special = base64.b64encode(
        rsa_encrypt_chunked(json.dumps(device_payload(), separators=(",", ":")).encode("utf-8"))
    ).decode("ascii")
    form = {
        "loginType": "wx",
        "code": code,
        "delOldUser": "0",
        "key1": secrets.token_hex(16),
        "lastLoginTime": "0",
        "lastGetRemarkTime": "0",
        "cChannelId": "10003391",
        "cClientVersionCode": "2057957801",
        "cClientVersionName": "10.111.0323",
        "cCurrentGameId": "20001",
        "cGameId": "20001",
        "cGzip": "1",
        "cIsArm64": "true",
        "cRand": str(int(time.time() * 1000)),
        "cSupportArm64": "true",
        "cSystem": "android",
        "cSystemVersionCode": "34",
        "cSystemVersionName": "14",
        "cpuHardware": "qcom",
        "gameId": "20001",
        "tinkerId": "2057957801_64_0",
        "specialEncodeParam": special,
    }
    headers = {
        **COMMON_HEADERS,
        **CLIENT_HEADERS,
        "x-log-uid": x_log_uid,
        "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
        "cRand": form["cRand"],
        "specialEncodeParam": special,
    }
    status, payload, text = request(
        "POST",
        f"{CAMP_BASE}/user/login",
        headers=headers,
        data=urllib.parse.urlencode(form).encode("utf-8"),
    )
    if status != 200 or str(payload.get("returnCode")) != "0":
        raise SystemExit(f"营地登录失败: {text[:800]}")
    data = payload.get("data") or {}
    if not data.get("userId") or not data.get("token"):
        raise SystemExit(f"营地登录失败，响应缺少 userId/token: {text[:800]}")
    return data


def _mask(value: str, keep: int = 3) -> str:
    value = str(value or "")
    if len(value) <= keep * 2:
        return "***"
    return f"{value[:keep]}***{value[-keep:]}"


def save_auth(data: dict, x_log_uid: str, auth_out: Path, qr_path: Path) -> dict:
    encode_res = str(data.get("encodeRes") or "")
    user_key, payload = decode_encode_res(encode_res)
    auth = {
        "userId": str(data.get("userId") or ""),
        "token": str(data.get("token") or ""),
        "roleId": str(data.get("gameRoleId") or ""),
        "gameOpenId": str(data.get("gameOpenId") or ""),
        "openId": str(data.get("openId") or data.get("appOpenid") or ""),
        "gameServerId": str(data.get("gameServerId") or ""),
        "areaId": str(data.get("areaId") or "1"),
        "userKey": user_key,
        "encodeRes": encode_res,
        "nickname": str(data.get("nickname") or data.get("snsnickname") or ""),
        "expires": str(data.get("expires") or ""),
        "loginPlatform": "wechat",
        "lastLoginAt": datetime.now().isoformat(timespec="seconds"),
        "xLogUid": x_log_uid,
        "cChannelId": "10003391",
        "qrPath": str(qr_path),
    }
    auth_out.parent.mkdir(parents=True, exist_ok=True)
    auth_out.write_text(json.dumps(auth, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        os.chmod(auth_out, 0o600)
    except OSError:
        pass
    print(
        "[login] saved auth ->",
        auth_out,
        "| userId=",
        _mask(auth["userId"]),
        "| nickname=",
        auth["nickname"],
        "| roleId=",
        _mask(auth["roleId"]),
        "| gameOpenId=",
        _mask(auth["gameOpenId"]),
        "| openId=",
        _mask(auth["openId"]),
        "| userKey=",
        "yes" if user_key else "NO",
    )
    if payload is not None and not user_key:
        print("[warn] encodeRes decoded but userKey missing; keys=", sorted(payload.keys()))
    return auth


def validate_auth(auth: dict) -> None:
    if not (auth.get("roleId") and auth.get("userId")):
        print("[validate] skipped: login response lacks gameRoleId/userId")
        return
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
    status, payload, text = request(
        "POST",
        "https://kohcamp.qq.com/game/morebattlelist",
        headers=headers,
        data=json.dumps(body).encode(),
    )
    code = str(payload.get("returnCode"))
    data = payload.get("data") or {}
    print(
        "[validate] morebattlelist status=",
        status,
        "returnCode=",
        code,
        "list=",
        len(data.get("list") or []),
        "invisible=",
        data.get("invisible"),
        "hasMore=",
        data.get("hasMore"),
    )
    if code == "-30314":
        print("[validate] -30314: token/headers mismatch; auth not usable")
    elif code != "0":
        print("[validate] response:", text[:500])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qr-out", type=Path, default=Path("runs/camp_login_qr.jpg"))
    parser.add_argument("--auth-out", type=Path, default=Path(".secrets/camp_auth.json"))
    parser.add_argument("--timeout", type=int, default=300, help="QR wait seconds")
    parser.add_argument("--poll-interval", type=float, default=2.0)
    parser.add_argument("--no-validate", action="store_true")
    args = parser.parse_args()

    x_log_uid = uuid.uuid4().hex.upper()
    print("[login] x-log-uid=", _mask(x_log_uid))
    ticket = get_sdk_ticket(x_log_uid)
    print("[login] sdkTicket ok")
    qr_uuid, qr_b64 = get_qr(ticket)
    qr_path = save_qr(qr_b64, args.qr_out)
    print(f"[qr] saved -> {qr_path.resolve()}")
    print("[qr] open the image and scan it with WeChat; confirm on the phone.")
    print(f"[qr] expires in about {args.timeout // 60} min")

    deadline = time.time() + args.timeout
    code = None
    last_status = None
    while time.time() < deadline:
        payload = poll_once(qr_uuid)
        raw_code = payload.get("wx_errcode", payload.get("errcode", 0))
        try:
            status = int(raw_code)
        except (TypeError, ValueError):
            status = 0
        wx_code = payload.get("wx_code") or payload.get("code")
        if status != last_status:
            print(f"[poll] wx_errcode={status} wx_code={'yes' if wx_code else 'no'}")
            last_status = status
        if status == 405 and wx_code:
            code = str(wx_code)
            break
        if status == 402:
            # Refresh the QR in place so a fresh scannable image is always on disk.
            print("[qr] expired; refreshing in place...", flush=True)
            x_log_uid = uuid.uuid4().hex.upper()
            ticket = get_sdk_ticket(x_log_uid)
            qr_uuid, qr_b64 = get_qr(ticket)
            qr_path = save_qr(qr_b64, args.qr_out)
            print(f"[qr] refreshed -> {qr_path.resolve()}", flush=True)
            last_status = None
            time.sleep(args.poll_interval)
            continue
        if status == 403:
            raise SystemExit("Login canceled on phone.")
        if status == 500:
            raise SystemExit("WeChat login service error.")
        time.sleep(args.poll_interval)

    if not code:
        raise SystemExit("Timed out waiting for scan; rerun the script.")

    print("[login] scanned/confirmed; exchanging code for Camp token...")
    data = login_with_code(code, x_log_uid)
    auth = save_auth(data, x_log_uid, args.auth_out, qr_path)
    if not args.no_validate:
        validate_auth(auth)
    print("[done] auth file:", args.auth_out.resolve())


if __name__ == "__main__":
    main()
