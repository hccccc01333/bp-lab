"""mitmproxy addon: 只落盘营地相关请求，供逆向复盘页接口用。

用法:
    mitmdump -s camp_capture.py --listen-host 0.0.0.0 --listen-port 8888
输出:
    captures/<序号>_<host><path>.json  (含 request+response)
"""
import json
import os
import re
import time
from pathlib import Path

OUT = Path(os.environ.get("CAPTURE_DIR", "captures"))
OUT.mkdir(parents=True, exist_ok=True)

HOSTS = re.compile(r".", re.I)  # 全抓，靠 SKIP_EXT 过滤静态资源
SKIP_EXT = re.compile(r"\.(png|jpg|jpeg|webp|gif|mp4|mp3|css|woff2?|ttf|svg|ico)(\?|$)", re.I)

_seq = 0


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:120]


def response(flow):
    global _seq
    host = flow.request.pretty_host
    path = flow.request.path
    if not HOSTS.search(host):
        return
    if SKIP_EXT.search(path):
        return
    _seq += 1
    ct = flow.response.headers.get("content-type", "")
    body = flow.response.get_text(strict=False) or ""
    rec = {
        "seq": _seq,
        "time": time.strftime("%H:%M:%S"),
        "method": flow.request.method,
        "url": flow.request.pretty_url,
        "host": host,
        "path": path,
        "req_body": flow.request.get_text(strict=False)[:4000],
        "status": flow.response.status_code,
        "content_type": ct,
        "resp_len": len(body),
        "resp": body[:200000],
    }
    fn = OUT / f"{_seq:04d}_{_safe(host + path)}.json"
    fn.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[cap] {_seq} {host}{path[:80]} -> {len(body)}B", flush=True)
