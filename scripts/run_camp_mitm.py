"""启动 mitmdump 抓营地复盘页接口（Windows 下用显式入口，避免 -m 兼容问题）。

用法:
    python scripts/run_camp_mitm.py
环境变量:
    CAPTURE_DIR  捕获输出目录
    MITM_PORT    监听端口（默认 8888）
"""
import os
import sys

from mitmproxy.tools.main import mitmdump

HERE = os.path.dirname(os.path.abspath(__file__))
ADDON = os.path.join(HERE, "camp_capture.py")
PORT = os.environ.get("MITM_PORT", "8888")

sys.argv = [
    "mitmdump",
    "-s", ADDON,
    "--listen-host", "0.0.0.0",
    "--listen-port", PORT,
    "--set", "confdir=" + os.path.expanduser("~/.mitmproxy"),
]
print(f"[mitm] starting on 0.0.0.0:{PORT} addon={ADDON}", flush=True)
mitmdump()
