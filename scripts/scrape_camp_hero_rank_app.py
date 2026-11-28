"""Scrape the full Camp hero heat-ranking list from the App.

The App page is Flutter (``CampFlutterActivity2``), so ``uiautomator dump`` has
no text.  This script takes screenshots, OCRs the list area, and merges rows
while scrolling.  It uses only the visible App UI; no token, proxy or hidden
API.

Prerequisite: open 王者营地 -> 游戏 -> 英雄热度榜 -> 全部 in the Android emulator.

Output: ``data/processed/camp_hero_rank_app/rank_<segment>.csv`` and a combined
parquet, plus ``reports/camp_hero_rank_app.json``.
"""

from __future__ import annotations
import os

import argparse
import io
import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data/processed/camp_hero_rank_app"
COMBINED = ROOT / "data/processed/camp_hero_rank_app.parquet"
REPORT = ROOT / "reports/camp_hero_rank_app.json"

# Segment tab centers on the 900x1600 screen.
SEGMENTS = {
    "all": (73, 296),
    "peak": (226, 296),
    "top": (380, 296),
    "match": (488, 296),
}
SEGMENT_NAMES = {
    "all": "所有段位",
    "peak": "巅峰赛1350+",
    "top": "顶端排位",
    "match": "赛事",
}
LIST_TOP = 400
LIST_BOTTOM = 1600


def adb(adb_path: str, serial: str, *args: str, timeout: int = 30) -> bytes:
    proc = subprocess.run(
        [adb_path, "-s", serial, *args],
        capture_output=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"adb failed ({proc.returncode}): {args}\n{proc.stderr[-500:]!r}")
    return proc.stdout


def screenshot(adb_path: str, serial: str) -> Image.Image:
    raw = adb(adb_path, serial, "exec-out", "screencap", "-p", timeout=30)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def swipe_up(adb_path: str, serial: str) -> None:
    # Start above the bottom navigation bar; a swipe from y=1350 is sometimes
    # swallowed by the nav bar and the list stops one screen early.
    adb(adb_path, serial, "shell", "input", "swipe", "450", "1250", "450", "700", "900")


def norm_tier(text: str) -> str | None:
    text = text.strip().upper().replace("O", "0").replace("Q", "0")
    match = re.search(r"T\s*([0-4])", text)
    return f"T{match.group(1)}" if match else None


def norm_pct(text: str) -> float | None:
    match = re.search(r"-?\d+(?:\d+)?", text.replace(" ", ""))
    if not match:
        return None
    return float(match.group(0))


def name_matcher(known: list[str]):
    import difflib

    known_set = set(known)
    aliases = {
        "杨戳": "杨戬",
        "赢政": "嬴政",
        "靠": "暃",
        "娥": "嫦娥",
    }

    def match(text: str) -> str | None:
        text = text.strip()
        if text in aliases:
            return aliases[text]
        if text in known_set:
            return text
        # The last row is often clipped by the screen edge (e.g. "娥" for 嫦娥).
        suffix = [n for n in known if len(text) == 1 and n.endswith(text)]
        if len(suffix) == 1:
            return suffix[0]
        candidates = difflib.get_close_matches(text, known, n=1, cutoff=0.72)
        return candidates[0] if candidates else None

    return match


def parse_boxes(result, match_name) -> list[dict]:
    boxes = []
    for box, text, score in result or []:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        boxes.append(
            {
                "x0": min(xs),
                "x1": max(xs),
                "y0": min(ys),
                "y1": max(ys),
                "cx": (min(xs) + max(xs)) / 2,
                "cy": (min(ys) + max(ys)) / 2,
                "text": text.strip(),
                "score": float(score),
            }
        )

    def nearest(x0: float, x1: float, cy: float, dy: float = 28) -> dict | None:
        cand = [b for b in boxes if x0 <= b["cx"] <= x1 and abs(b["cy"] - cy) <= dy]
        return min(cand, key=lambda b: abs(b["cy"] - cy)) if cand else None

    rows = []
    for b in boxes:
        if b["x1"] > 225 or b["y0"] < 20:
            continue
        name = match_name(b["text"])
        if not name:
            continue
        cy = b["cy"]
        tier_box = nearest(530, 610, cy, 26)
        win_box = nearest(600, 700, cy, 26)
        pick_box = nearest(700, 800, cy, 26)
        ban_box = nearest(800, 900, cy, 26)
        tier = norm_tier(tier_box["text"]) if tier_box else None
        win = norm_pct(win_box["text"]) if win_box else None
        pick = norm_pct(pick_box["text"]) if pick_box else None
        ban = norm_pct(ban_box["text"]) if ban_box else None
        if not all(x is not None for x in (tier, win, pick, ban)):
            continue
        rows.append(
            {
                "hero_name": name,
                "ocr_name": b["text"],
                "tier": tier,
                "win_rate": win,
                "pick_rate": pick,
                "ban_rate": ban,
                "ocr_score": b["score"],
                "y": cy,
            }
        )
    return rows


def merge_rows(rows: list[dict]) -> list[dict]:
    by_name: dict[str, list[dict]] = {}
    for row in rows:
        by_name.setdefault(row["hero_name"], []).append(row)
    out = []
    for name, group in by_name.items():
        # Prefer rows with the highest OCR confidence; take median numerics.
        group = sorted(group, key=lambda r: r["ocr_score"], reverse=True)
        tiers = [r["tier"] for r in group]
        tier = max(set(tiers), key=tiers.count)
        out.append(
            {
                "hero_name": name,
                "tier": tier,
                "win_rate": float(pd.Series([r["win_rate"] for r in group]).median()),
                "pick_rate": float(pd.Series([r["pick_rate"] for r in group]).median()),
                "ban_rate": float(pd.Series([r["ban_rate"] for r in group]).median()),
                "n_obs": len(group),
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adb", default=os.environ.get("MUMU_ADB", "adb"))
    ap.add_argument("--serial", default="127.0.0.1:16384")
    ap.add_argument("--segments", default="all,peak,top,match")
    ap.add_argument("--max-scrolls", type=int, default=25)
    ap.add_argument("--sleep", type=float, default=0.8)
    ap.add_argument("--data-date", default=None, help="page update date, e.g. 2026-11-07")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--combined", type=Path, default=COMBINED)
    ap.add_argument("--report", type=Path, default=REPORT)
    args = ap.parse_args()

    from rapidocr_onnxruntime import RapidOCR

    heroes = pd.read_parquet(ROOT / "data/processed/heroes.parquet")
    known = sorted(set(heroes["hero_name"].astype(str)))
    match_name = name_matcher(known)
    ocr = RapidOCR()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    captured_at = datetime.now().isoformat(timespec="seconds")
    all_frames = []
    report = {"captured_at": captured_at, "segments": {}, "source": "camp-app-flutter-ocr"}

    for seg_index, segment in enumerate([s.strip() for s in args.segments.split(",") if s.strip()]):
        if segment not in SEGMENTS:
            raise SystemExit(f"unknown segment: {segment}")
        if seg_index > 0:
            # Back to the game tab, then reopen the ranking page at the top.
            adb(args.adb, args.serial, "shell", "input", "keyevent", "4")
            time.sleep(1.0)
            adb(args.adb, args.serial, "shell", "input", "tap", "830", "535")
            time.sleep(3.0)
        x, y = SEGMENTS[segment]
        adb(args.adb, args.serial, "shell", "input", "tap", str(x), str(y))
        time.sleep(2.0)
        seen: dict[str, dict] = {}
        frames = 0
        stale = 0
        for scroll in range(args.max_scrolls):
            img = screenshot(args.adb, args.serial)
            crop = img.crop((0, LIST_TOP, 900, LIST_BOTTOM))
            result, _ = ocr(crop)
            rows = parse_boxes(result, match_name)
            new = 0
            for row in rows:
                if row["hero_name"] not in seen:
                    seen[row["hero_name"]] = row
                    new += 1
            frames += 1
            print(
                f"[{segment}] frame {frames}: rows={len(rows)} new={new} total={len(seen)}",
                flush=True,
            )
            if new == 0:
                stale += 1
            else:
                stale = 0
            if stale >= 2:
                break
            swipe_up(args.adb, args.serial)
            time.sleep(args.sleep)

        merged = merge_rows(list(seen.values()))
        seg_df = pd.DataFrame(merged)
        seg_df.insert(0, "segment", segment)
        seg_df.insert(1, "segment_name", SEGMENT_NAMES[segment])
        seg_df.insert(2, "data_date", args.data_date or captured_at[:10])
        seg_path = args.out_dir / f"rank_{segment}.csv"
        if seg_path.exists():
            try:
                old = pd.read_csv(seg_path)
                # OCR misses a different clipped row each run; union them.
                seg_df = pd.concat([old, seg_df], ignore_index=True)
                seg_df = seg_df.drop_duplicates("hero_name", keep="last")
            except Exception:
                pass
        seg_df.to_csv(seg_path, index=False, encoding="utf-8-sig")
        all_frames.append(seg_df)
        report["segments"][segment] = {
            "segment_name": SEGMENT_NAMES[segment],
            "heroes": int(len(seg_df)),
            "frames": frames,
            "tiers": seg_df["tier"].value_counts().to_dict() if len(seg_df) else {},
        }
        print(f"[{segment}] wrote {len(seg_df)} heroes", flush=True)

    combined = pd.concat(all_frames, ignore_index=True) if all_frames else pd.DataFrame()
    if args.combined.exists() and len(combined):
        try:
            old = pd.read_parquet(args.combined)
            old = old[~old["segment"].isin(combined["segment"].unique())]
            combined = pd.concat([old, combined], ignore_index=True)
        except Exception:
            pass
    args.combined.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(args.combined, index=False)
    if args.report.exists():
        try:
            old_report = json.loads(args.report.read_text(encoding="utf-8"))
            old_report.setdefault("segments", {}).update(report["segments"])
            report = old_report
        except Exception:
            pass
    report["rows"] = int(len(combined))
    report["heroes_by_segment"] = (
        combined.groupby("segment")["hero_name"].nunique().to_dict() if len(combined) else {}
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"[hero-rank] wrote {args.combined}")


if __name__ == "__main__":
    main()
