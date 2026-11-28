"""Scrape Camp hero relation tabs through the official Android app.

The Camp H5/API path needs an App-native login state, but the official App
renders the same data in a WebView.  This script uses only UI automation:

1. open ``smobagamehelper://web?url=...hero-detail.html?heroid=<id>``;
2. ``uiautomator dump`` the current WebView;
3. parse the visible/offscreen text for the four relation tabs:
   ``克制``, ``被克制``, ``双排组合``, ``三排组合``.

It does not read tokens, intercept traffic, install certificates, or call
hidden endpoints.  It expects the user to be logged in with their own account
in the Android emulator, and it runs at a low request rate.

Example::

    python scripts/scrape_camp_hero_relations_ui.py \
      --adb os.environ.get("MUMU_ADB", "adb") \
      --serial 127.0.0.1:16384 \
      --out data/processed/camp_hero_relations_ui.jsonl
"""

from __future__ import annotations
import os

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HEROES = ROOT / "data/processed/heroes.parquet"
OUT_DEFAULT = ROOT / "data/processed/camp_hero_relations_ui.jsonl"
REPORT_DEFAULT = ROOT / "reports/camp_hero_relations_ui.json"
RAW_DEFAULT = ROOT / "data/processed/camp_hero_relations_ui/xml"

CAMP2ROLE = {
    "辅助": "游走",
    "法师": "中路",
    "射手": "发育路",
    "战士": "对抗路",
    "坦克": "对抗路",
    "刺客": "打野",
    "打野": "打野",
    "游走": "游走",
}
HEADER_TOKENS = {
    "英雄",
    "出场率",
    "增益",
    "胜率",
    "搭配",
    "指数",
    "克制指数",
    "详细数据",
    "对比",
    "\ue61d",
    "96x",
}
STOP_TOKENS = {"查看更多英雄", "英雄简介", "精选教学", "资讯"}
NUM_RE = re.compile(r"-?\d+(?:\d+)?%?")


def adb_run(adb: str, serial: str, *args: str, timeout: int = 30) -> str:
    cmd = [adb, "-s", serial, *args]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"adb failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr[-1000:]}"
        )
    return proc.stdout


def adb_dump(adb: str, serial: str) -> str:
    # On this Android 15 image ``uiautomator`` is flaky: it may exit 137/139,
    # leave a wedged process, or write a zero/partial file.  Kill the old
    # process, retry, and only accept a non-trivial XML document.
    last = ""
    for attempt in range(6):
        try:
            adb_run(adb, serial, "shell", "pkill", "-f", "uiautomator", timeout=10)
        except Exception:
            pass
        try:
            adb_run(adb, serial, "shell", "rm", "-f", "/sdcard/window.xml", timeout=10)
        except Exception:
            pass
        time.sleep(0.4)
        proc = subprocess.run(
            [adb, "-s", serial, "shell", "uiautomator", "dump", "/sdcard/window.xml"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        time.sleep(0.5)
        try:
            size_text = adb_run(
                adb, serial, "shell", "stat", "-c", "%s", "/sdcard/window.xml", timeout=15
            ).strip()
            size = int(size_text.splitlines()[-1])
        except Exception:
            size = 0
        if size < 1000:
            last = f"dump size={size}, rc={proc.returncode}"
            time.sleep(0.5)
            continue
        xml_text = adb_run(adb, serial, "shell", "cat", "/sdcard/window.xml", timeout=30)
        if len(xml_text) > 1000 and xml_text.lstrip().startswith("<?xml"):
            return xml_text
        last = f"dump size={size}, xml_len={len(xml_text)}"
        time.sleep(0.5)
    raise RuntimeError(f"uiautomator dump failed after retries: {last}")


def open_hero(adb: str, serial: str, hero_id: int) -> None:
    inner = (
        "https://camp.qq.com/h5/webdist/hero-detail.html"
        f"?heroid={int(hero_id)}&isNavigationBarHidden=1"
    )
    url = "smobagamehelper://web?url=" + urllib.parse.quote(inner, safe="")
    adb_run(
        adb,
        serial,
        "shell",
        "am",
        "start",
        "-a",
        "android.intent.action.VIEW",
        "-d",
        url,
        timeout=30,
    )


def restart_app(adb: str, serial: str) -> None:
    """Restart the App and wait until the main activity is focused."""
    try:
        adb_run(adb, serial, "shell", "am", "force-stop", "com.tencent.gamehelper.smoba", timeout=30)
    except Exception:
        pass
    time.sleep(1.0)
    try:
        adb_run(
            adb,
            serial,
            "shell",
            "am",
            "start",
            "-n",
            "com.tencent.gamehelper.smoba/com.tencent.gamehelper.smoba.Default",
            timeout=30,
        )
    except Exception:
        pass
    for _ in range(30):
        time.sleep(1.0)
        try:
            focus = adb_run(adb, serial, "shell", "dumpsys", "window", timeout=30)
        except Exception:
            continue
        if "com.tencent.gamehelper.smoba/com.tencent.gamehelper.ui.main.MainActivity" in focus:
            break
    time.sleep(1.0)


def text_tokens(xml_text: str) -> list[str]:
    root = ET.fromstring(xml_text)
    out: list[str] = []
    for elem in root.iter():
        value = (elem.get("text") or "").strip()
        if value:
            out.append(value)
    return out


def name_normalizer(hero_names: list[str], role_by_name: dict[str, str]):
    names = sorted(set(hero_names), key=len, reverse=True)

    def norm(raw: str, role: str | None = None) -> str:
        raw = (raw or "").strip()
        if not raw:
            return raw

        # Keep exact local names (including 元流之子(辅助) variants).
        if raw in names:
            return raw

        # Camp uses "·" for 元流之子 variants; local names use "(...)".
        if "·" in raw:
            candidate = raw.replace("·", "(") + ")"
            if candidate in names:
                return candidate

        base = raw[:-3] if raw.endswith("...") else raw
        if "(" in base:
            base = base.split("(")[0].strip()
        if base in names:
            return base

        candidates = [n for n in names if n.startswith(base)]
        if len(candidates) == 1:
            return candidates[0]
        if role:
            for token in re.split(r"[/／]", role):
                token = token.strip()
                by_name = [n for n in candidates if token in n]
                if len(by_name) == 1:
                    return by_name[0]
                want = CAMP2ROLE.get(token)
                if not want:
                    continue
                matched = [n for n in candidates if role_by_name.get(n) == want]
                if len(matched) == 1:
                    return matched[0]
        return base

    return norm


def _clean(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t not in HEADER_TOKENS]


def _parse_counter(tokens: list[str], norm) -> list[dict]:
    clean = _clean(tokens)
    rows: list[dict] = []
    i = 0
    while i + 2 < len(clean):
        raw_name, role, raw_index = clean[i], clean[i + 1], clean[i + 2]
        try:
            index = float(raw_index.rstrip("%"))
        except ValueError:
            i += 1
            continue
        rows.append(
            {
                "hero": norm(raw_name, role),
                "raw_name": raw_name,
                "role": role,
                "index": index,
            }
        )
        i += 3
    return rows


def _parse_duo(tokens: list[str], norm) -> list[dict]:
    clean = _clean(tokens)
    raw_names = [t for t in clean if not NUM_RE.fullmatch(t)]
    numbers = [float(t.rstrip("%")) for t in clean if NUM_RE.fullmatch(t)]
    n = min(len(raw_names) // 2, len(numbers) // 3)
    if n <= 0:
        return []
    pick = numbers[:n]
    win = numbers[n : 2 * n]
    index = numbers[2 * n : 3 * n]
    rows: list[dict] = []
    for k in range(n):
        a, b = raw_names[2 * k], raw_names[2 * k + 1]
        rows.append(
            {
                "a": norm(a),
                "b": norm(b),
                "raw_a": a,
                "raw_b": b,
                "pick_gain": pick[k],
                "win_gain": win[k],
                "index": index[k],
            }
        )
    return rows


def _parse_trio(tokens: list[str], norm) -> list[dict]:
    clean = [t for t in tokens if t not in HEADER_TOKENS]
    raw_names: list[str] = []
    numbers: list[float] = []
    for token in clean:
        if token in STOP_TOKENS:
            break
        if NUM_RE.fullmatch(token):
            numbers.append(float(token.rstrip("%")))
        elif numbers:
            # Numbers come after all three-hero rows; anything after is unrelated.
            break
        else:
            raw_names.append(token)
    n = min(len(raw_names) // 3, len(numbers))
    rows: list[dict] = []
    for k in range(n):
        trio = raw_names[3 * k : 3 * k + 3]
        rows.append(
            {
                "heroes": [norm(x) for x in trio],
                "raw": trio,
                "index": numbers[k],
            }
        )
    return rows


def parse_page(xml_text: str, norm, known: set[str]) -> dict:
    tokens = text_tokens(xml_text)
    hero = None
    # The page title is normally tokens[1], but during load / after a failed
    # navigation the first tokens can be status text such as "|已获得".
    for token in tokens[:10]:
        candidate = norm(token)
        if candidate in known:
            hero = candidate
            break

    if "TA克制的英雄" not in tokens or "克制TA的英雄" not in tokens:
        raise ValueError("relation sections not loaded")
    i_counter = tokens.index("TA克制的英雄")
    i_countered = tokens.index("克制TA的英雄", i_counter)
    i_duo = tokens.index("英雄", i_countered)
    i_trio = tokens.index("英雄", i_duo + 1)

    result = {
        "hero_name": hero,
        "counters": _parse_counter(tokens[i_counter + 1 : i_countered], norm),
        "countered_by": _parse_counter(tokens[i_countered + 1 : i_duo], norm),
        "duo": _parse_duo(tokens[i_duo + 1 : i_trio], norm),
        "trio": _parse_trio(tokens[i_trio + 1 :], norm),
    }
    if "数据统计中" in tokens and not any(
        result[key] for key in ("counters", "countered_by", "duo", "trio")
    ):
        raise ValueError("data pending")
    return result


def app_version(adb: str, serial: str) -> str | None:
    try:
        out = adb_run(
            adb,
            serial,
            "shell",
            "dumpsys",
            "package",
            "com.tencent.gamehelper.smoba",
            timeout=30,
        )
    except Exception:
        return None
    match = re.search(r"versionName=([^\s]+)", out)
    return match.group(1) if match else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adb", default=os.environ.get("MUMU_ADB", "adb"))
    parser.add_argument("--serial", default="127.0.0.1:16384")
    parser.add_argument("--heroes", type=Path, default=HEROES)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--report", type=Path, default=REPORT_DEFAULT)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DEFAULT)
    parser.add_argument("--no-raw", action="store_true")
    parser.add_argument("--hero-ids", type=int, nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sleep", type=float, default=0.3)
    parser.add_argument("--initial-wait", type=float, default=2.5)
    parser.add_argument("--load-timeout", type=float, default=10.0)
    parser.add_argument("--restart-every", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    heroes = pd.read_parquet(args.heroes)
    heroes = heroes.drop_duplicates("hero_name").sort_values("hero_id")
    hero_names = [str(x) for x in heroes["hero_name"]]
    role_by_name = dict(zip(heroes["hero_name"].astype(str), heroes["role"].astype(str)))
    norm = name_normalizer(hero_names, role_by_name)
    known = set(hero_names)

    targets = heroes[["hero_id", "hero_name"]].to_dict("records")
    if args.hero_ids:
        wanted = set(args.hero_ids)
        targets = [x for x in targets if int(x["hero_id"]) in wanted]
    if args.limit:
        targets = targets[: args.limit]

    done: set[int] = set()
    if args.resume and args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            try:
                done.add(int(json.loads(line)["hero_id"]))
            except Exception:
                pass
        targets = [x for x in targets if int(x["hero_id"]) not in done]
        print(f"[camp-ui] resume: {len(done)} already done, {len(targets)} left", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    version = app_version(args.adb, args.serial)
    captured_at = datetime.now().isoformat(timespec="seconds")
    failures: list[dict] = []
    ok = 0

    with args.out.open("a", encoding="utf-8") as out:
        for idx, target in enumerate(targets, 1):
            hero_id = int(target["hero_id"])
            expected = str(target["hero_name"])
            if args.restart_every and (idx - 1) % args.restart_every == 0:
                print(f"[camp-ui] restart app before {idx}/{len(targets)}", flush=True)
                restart_app(args.adb, args.serial)
            data = None
            xml_text = ""
            last_err = ""
            for attempt in range(4):
                try:
                    if attempt == 3:
                        restart_app(args.adb, args.serial)
                    open_hero(args.adb, args.serial, hero_id)
                    time.sleep(args.initial_wait)
                    deadline = time.time() + args.load_timeout
                    while time.time() < deadline:
                        xml_text = adb_dump(args.adb, args.serial)
                        try:
                            candidate = parse_page(xml_text, norm, known)
                        except Exception as exc:
                            last_err = str(exc)
                            time.sleep(0.8)
                            continue
                        current = candidate.get("hero_name") or ""
                        if current == expected or current.startswith(expected) or expected.startswith(current):
                            data = candidate
                            break
                        last_err = f"page hero mismatch: {current!r} != {expected!r}"
                        time.sleep(0.8)
                    if data:
                        break
                except Exception as exc:
                    last_err = str(exc)
                time.sleep(0.8)

            if not data:
                failures.append(
                    {"hero_id": hero_id, "hero_name": expected, "error": last_err}
                )
                print(f"[{idx}/{len(targets)}] FAIL {hero_id} {expected}: {last_err}", flush=True)
                continue

            record = {
                "hero_id": hero_id,
                "hero_name": expected,
                "page_hero_name": data["hero_name"],
                "captured_at": captured_at,
                "source": "camp-app-ui",
                "app_version": version,
                "device": args.serial,
                "counters": data["counters"],
                "countered_by": data["countered_by"],
                "duo": data["duo"],
                "trio": data["trio"],
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            ok += 1
            if not args.no_raw:
                (args.raw_dir / f"{hero_id}.xml").write_text(xml_text, encoding="utf-8")
            print(
                f"[{idx}/{len(targets)}] {hero_id} {expected}: "
                f"counter={len(data['counters'])} countered={len(data['countered_by'])} "
                f"duo={len(data['duo'])} trio={len(data['trio'])}",
                flush=True,
            )
            time.sleep(args.sleep)

    report = {
        "source": "王者营地 App 英雄详情（模拟器 + ADB UI dump）",
        "captured_at": captured_at,
        "app_version": version,
        "device": args.serial,
        "targets": len(targets),
        "ok": ok,
        "failed": failures,
        "out": str(args.out),
        "raw_dir": None if args.no_raw else str(args.raw_dir),
        "notes": [
            "只读取 App 页面文本，不抓包、不读取 token。",
            "每个英雄 3 条克制、3 条被克制、5 条双排、5 条三排；以页面实际为准。",
            "双排的三列按页面列序解析：出场率增益、胜率增益、搭配指数。",
        ],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
