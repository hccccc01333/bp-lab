"""Scraper for the public JSON APIs behind https://tianyuanzhiyi.com.

The site is a Next.js front end; every section of a hero page is populated from
public ``/api/...`` endpoints.  This module downloads those endpoints for every
hero, caches the raw responses, and normalises them into flat tables.

Typical use::

    python -m kplbp.data.tianyuan_scraper --max-workers 6

Only the Python standard library is needed for the download step; pandas is
used for the optional normalisation step (``--no-normalize`` disables it).
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

BASE_URL = "https://tianyuanzhiyi.com"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

# Visible game modes plus two hidden ones the API still serves.
# 0=全部模式, 1=全分段, 3=1350+, 4=顶端排位, 5=巅峰千强, 8=巅峰百强, 9=巅峰万强
GAME_MODES = (1, 3, 4, 5, 8, 9)
MODE_NAMES = {
    0: "全部模式",
    1: "全分段",
    3: "1350+",
    4: "顶端排位",
    5: "巅峰千强",
    8: "巅峰百强",
    9: "巅峰万强",
}
AREA_IDS = (1, 2, 3, 4, 7, 8, 9)
POSITIONS = (0, 1, 2, 3, 4, 5)
POWER_MIN_TYPES = ("aq", "av", "iv")  # 安卓Q区 / 安卓V区 / 苹果V区

DEFAULT_RAW_DIR = Path("data/raw/tianyuan")
DEFAULT_PROCESSED_DIR = Path("data/processed/tianyuan")


@dataclass
class FetchTask:
    """One API call to make."""

    name: str  # short dataset name, also the raw file stem
    url: str
    rel_path: str  # path below the snapshot root, without .json
    hero_id: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    soft: bool = False  # 4xx failures are expected for some variants


@dataclass
class FetchResult:
    task: FetchTask
    ok: bool
    data: Any = None
    error: str | None = None
    cached: bool = False
    status: int | None = None


class RateLimiter:
    """Simple thread-safe token bucket."""

    def __init__(self, qps: float):
        self.interval = 1.0 / qps if qps > 0 else 0.0
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        if not self.interval:
            return
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.interval
        delay = start - now
        if delay > 0:
            time.sleep(delay)


def fetch_json(
    url: str,
    *,
    limiter: RateLimiter,
    timeout: float = 30.0,
    retries: int = 3,
    headers: dict[str, str] | None = None,
) -> tuple[int, Any]:
    """GET a JSON endpoint with retries. Returns ``(status, parsed_json)``."""
    req_headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        limiter.wait()
        try:
            req = urllib.request.Request(url, headers=req_headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8")
                return resp.status, json.loads(body)
        except urllib.error.HTTPError as exc:
            status = exc.code
            if status < 500 or attempt == retries:
                return status, None
            last_exc = exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_exc = exc
        if attempt < retries:
            time.sleep(0.6 * (2**attempt) + random.uniform(0, 0.3))
    raise RuntimeError(f"request failed after {retries + 1} attempts: {last_exc!r}")


def detect_snapshot_date(limiter: RateLimiter) -> str:
    """Use the newest trend date from the site as the snapshot identifier."""
    url = f"{BASE_URL}/api/herostats/trends?heroId=646&gameMode=5&days=1"
    try:
        _, data = fetch_json(url, limiter=limiter)
        trends = (data or {}).get("trends") or []
        if trends:
            return str(trends[-1]["date"])
    except Exception:
        pass
    return datetime.now(timezone.utc).date().isoformat()


def build_tasks(
    date: str,
    heroes: list[dict[str, Any]],
    *,
    include_deep: bool,
    position_variants: bool = False,
) -> list[FetchTask]:
    """Build the full list of API calls for one snapshot."""
    tasks: list[FetchTask] = []

    def add(name: str, path: str, hero_id: int | None = None, *, soft: bool = False, **extra: Any) -> None:
        params = [f"{k}={urllib.parse.quote(str(v), safe='')}" for k, v in extra.items()]
        url = f"{BASE_URL}{path}" + (("?" + "&".join(params)) if params else "")
        rel = "global" if hero_id is None else f"heroes/{hero_id}"
        tasks.append(FetchTask(name, url, f"{rel}/{name}", hero_id, extra, soft))

    # ---- global / supporting tables -------------------------------------------------
    add("allheroes", "/api/allheroes")
    add("hot_heroes", "/api/global/hotheroes")
    add("versions", "/api/wxq/versions")
    add("equipment_list_trends", "/api/equipment/list-trends")
    add("equipment_global", "/api/equipment/global", date=date)
    add("equipment_global_15d", "/api/equipment/global", date=date, days=15)
    add("equipment_movements", "/api/equipment/movements", date=date)
    add("skill_global", "/api/skill/global", date=date, limit=100)

    # ---- per hero: the sections visible on a hero page -------------------------------
    for hero in heroes:
        hid = int(hero["id"])
        name = str(hero["name"])
        add("combined", "/api/herostats/combined", hid, heroId=hid, date=date)
        add("bp", "/api/hero/bp", hid, heroId=hid, date=date)
        add("analysis_full", "/api/hero/analysis", hid, heroId=hid, full=1)
        add("adjustments", "/api/hero/adjustments", hid, heroId=hid)
        add("highlights", "/api/hero/highlights", hid, heroId=hid)
        add("behavior", "/api/hero/behavior", hid, heroId=hid)
        add("period", "/api/detail/specifyheroperiod", hid, heroId=hid)
        add("equip", "/api/hero/equip", hid, heroId=hid, date=date)
        add("skin", "/api/herostats/skin", hid, heroId=hid, date=date)
        add("jungle_route", "/api/jungle-route", hid, heroRoutes=1, heroId=hid)

        for mode in GAME_MODES:
            add(f"trends_m{mode}", "/api/herostats/trends", hid, heroId=hid, gameMode=mode, days=9999)
        for name_, path in (
            ("trends_skill", "/api/herostats/skill/trends"),
            ("trends_position", "/api/herostats/position/trends"),
            ("trends_skin", "/api/herostats/skin/trends"),
            ("trends_equipment", "/api/equipment/hero/trends"),
        ):
            add(name_, path, hid, heroId=hid, days=9999)

        if not (include_deep or position_variants):
            continue

        # ---- power / player-board tabs (only with --deep) ----------------------------
        if include_deep:
            for area in AREA_IDS:
                add(f"power_a{area}", "/api/hero/power", hid, heroId=hid, areaId=area)
            for area in (1, 2, 3, 4):
                add(
                    f"power_trends_a{area}",
                    "/api/hero/power/trends",
                    hid,
                    heroId=hid,
                    areaId=area,
                    days=9999,
                )
            for area in AREA_IDS:
                add(
                    f"power_ranking_trends_a{area}",
                    "/api/hero/power/ranking-trends",
                    hid,
                    heroId=hid,
                    areaId=area,
                    days=9999,
                )
            add("power_rank", "/api/hero/power/rank", hid, heroId=hid, areaId=1, date=date)
            for ptype in POWER_MIN_TYPES:
                add(f"power_min_{ptype}", "/api/hero/power/min", hid, hero=name, type=ptype)

        # ---- per-position variants (--position-variants or --deep) -------------------
        # The skill-by-position endpoint only accepts 0-4; equip/skin accept 0-5.
        for pos in POSITIONS[:-1]:
            add(
                f"skill_by_position_p{pos}",
                "/api/herostats/skill/by-position",
                hid,
                heroId=hid,
                date=date,
                position=pos,
                soft=True,
            )
        for pos in POSITIONS:
            add(f"equip_p{pos}", "/api/hero/equip", hid, heroId=hid, date=date, position=pos, soft=True)
            add(f"skin_p{pos}", "/api/herostats/skin", hid, heroId=hid, date=date, position=pos, soft=True)

    return tasks


class TianyuanScraper:
    def __init__(
        self,
        *,
        raw_dir: Path,
        processed_dir: Path,
        date: str | None = None,
        heroes: Iterable[int | str] | None = None,
        max_workers: int = 6,
        qps: float = 8.0,
        retries: int = 3,
        timeout: float = 60.0,
        refresh: bool = False,
        include_deep: bool = False,
        position_variants: bool = False,
        normalize: bool = True,
        retry_errors: bool = False,
    ):
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir
        self.date_override = date
        self.hero_filter = {str(x) for x in heroes} if heroes else None
        self.max_workers = max_workers
        self.limiter = RateLimiter(qps)
        self.retries = retries
        self.timeout = timeout
        self.refresh = refresh
        self.include_deep = include_deep
        self.position_variants = position_variants
        self.normalize = normalize
        self.retry_errors = retry_errors
        self.snapshot_dir: Path = raw_dir
        self.errors: list[dict[str, Any]] = []
        self.stats = {"downloaded": 0, "cached": 0, "failed": 0, "skipped": 0}

    def _get(self, path: str, *, hero_id: int | None = None, **params: Any) -> Any:
        query = "&".join(
            f"{k}={urllib.parse.quote(str(v), safe='')}" for k, v in params.items() if v is not None
        )
        url = f"{BASE_URL}{path}" + (f"?{query}" if query else "")
        _, data = fetch_json(url, limiter=self.limiter, retries=self.retries, timeout=self.timeout)
        return data

    def _load_json(self, rel: str) -> Any:
        path = self.snapshot_dir / f"{rel}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _load_heroes(self) -> list[dict[str, Any]]:
        heroes = self._get("/api/allheroes") or []
        # Store the hero list in the snapshot even when the caller filtered heroes.
        target = self.snapshot_dir / "heroes.json"
        target.write_text(json.dumps(heroes, ensure_ascii=False), encoding="utf-8")
        if self.hero_filter:
            heroes = [h for h in heroes if str(h["id"]) in self.hero_filter or h["name"] in self.hero_filter]
        return [h for h in heroes if h.get("id")]

    def _fetch_one(self, task: FetchTask) -> FetchResult:
        target = self.snapshot_dir / f"{task.rel_path}.json"
        if target.exists() and not self.refresh:
            try:
                data = json.loads(target.read_text(encoding="utf-8"))
                return FetchResult(task, True, data, cached=True, status=200)
            except (OSError, json.JSONDecodeError):
                pass  # re-download corrupt cache
        try:
            status, data = fetch_json(task.url, limiter=self.limiter, retries=self.retries, timeout=self.timeout)
            if status >= 400 or data is None:
                return FetchResult(task, False, error=f"HTTP {status}", status=status)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            return FetchResult(task, True, data, status=status)
        except Exception as exc:  # noqa: BLE001 - record and continue
            return FetchResult(task, False, error=repr(exc))

    def run(self) -> dict[str, Any]:
        date = self.date_override or detect_snapshot_date(self.limiter)
        self.snapshot_dir = self.raw_dir / date
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        heroes = self._load_heroes()
        tasks = build_tasks(
            date,
            heroes,
            include_deep=self.include_deep,
            position_variants=self.position_variants,
        )
        if self.retry_errors:
            manifest_path = self.snapshot_dir / "manifest.json"
            old = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
            failed = old.get("errors") or []
            tasks = [
                FetchTask(
                    err["name"],
                    err["url"],
                    ("global" if err.get("hero_id") is None else f"heroes/{err['hero_id']}") + f"/{err['name']}",
                    err.get("hero_id"),
                )
                for err in failed
            ]
            print(f"[tianyuan] retrying {len(tasks)} previously failed requests", flush=True)
        print(f"[tianyuan] snapshot={date} heroes={len(heroes)} tasks={len(tasks)}", flush=True)

        results: list[FetchResult] = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {pool.submit(self._fetch_one, t): t for t in tasks}
            for done, future in enumerate(as_completed(futures), 1):
                result = future.result()
                results.append(result)
                if result.ok:
                    self.stats["cached" if result.cached else "downloaded"] += 1
                else:
                    self.stats["failed"] += 1
                    self.errors.append(
                        {
                            "name": result.task.name,
                            "hero_id": result.task.hero_id,
                            "url": result.task.url,
                            "error": result.error,
                            "status": result.status,
                        }
                    )
                if done % 250 == 0:
                    print(f"[tianyuan] {done}/{len(tasks)} {self.stats}", flush=True)

        manifest = {
            "source": BASE_URL,
            "snapshot_date": date,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "hero_count": len(heroes),
            "include_deep": self.include_deep,
            "position_variants": self.position_variants,
            "stats": self.stats,
            "errors": self.errors,
            "game_modes": {str(k): v for k, v in MODE_NAMES.items()},
        }
        (self.snapshot_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[tianyuan] done {self.stats}; errors={len(self.errors)}", flush=True)

        # Second pass: per-item global endpoints whose IDs are only known after
        # the global equipment/skill lists have been downloaded.
        followups: list[FetchTask] = []
        skill_data = self._load_json("global/skill_global")
        for skill in (skill_data or {}).get("skillStats") or []:
            sid = skill.get("id")
            if sid is None:
                continue
            followups.append(
                FetchTask(
                    f"skill_trends_{sid}",
                    f"{BASE_URL}/api/skill/trends?id={sid}&days=9999",
                    f"global/skill_trends_{sid}",
                    extra={"skill_id": sid},
                )
            )
            followups.append(
                FetchTask(
                    f"skill_usage_{sid}",
                    f"{BASE_URL}/api/skill/usage?skillId={sid}&date={date}",
                    f"global/skill_usage_{sid}",
                    extra={"skill_id": sid},
                )
            )
        equip_data = self._load_json("global/equipment_global") or self._load_json("global/equipment_global_15d")
        equip_ids = [item.get("id") for item in (equip_data or {}).get("equipmentStats") or [] if item.get("id")]
        list_data = self._load_json("global/equipment_list_trends") or {}
        equip_ids += [
            item.get("equipmentId")
            for item in list_data.get("data") or []
            if item.get("equipmentId") and item.get("equipmentId") not in equip_ids
        ]
        for eid in equip_ids:
            followups.append(
                FetchTask(
                    f"equipment_trends_{eid}",
                    f"{BASE_URL}/api/equipment/trends?id={eid}&days=30",
                    f"global/equipment_trends_{eid}",
                    extra={"equipment_id": eid},
                )
            )
            followups.append(
                FetchTask(
                    f"equipment_usage_{eid}",
                    f"{BASE_URL}/api/equipment/usage?equipmentId={eid}&date={date}",
                    f"global/equipment_usage_{eid}",
                    extra={"equipment_id": eid},
                )
            )
        if followups:
            print(f"[tianyuan] second pass: {len(followups)} per-item tasks", flush=True)
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                futures = {pool.submit(self._fetch_one, t): t for t in followups}
                for done, future in enumerate(as_completed(futures), 1):
                    result = future.result()
                    if result.ok:
                        self.stats["cached" if result.cached else "downloaded"] += 1
                    else:
                        self.stats["failed"] += 1
                        self.errors.append(
                            {
                                "name": result.task.name,
                                "hero_id": None,
                                "url": result.task.url,
                                "error": result.error,
                                "status": result.status,
                            }
                        )
                    if done % 100 == 0:
                        print(f"[tianyuan] second pass {done}/{len(followups)} {self.stats}", flush=True)
            # refresh manifest after the second pass
            manifest["stats"] = self.stats
            manifest["errors"] = self.errors
            (self.snapshot_dir / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        if self.normalize:
            from .tianyuan_normalize import normalize_snapshot

            out = normalize_snapshot(self.snapshot_dir, self.processed_dir / date)
            print(f"[tianyuan] normalized -> {out}", flush=True)
        return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", help="Snapshot date YYYY-MM-DD (default: newest date reported by site)")
    parser.add_argument("--heroes", nargs="*", help="Only scrape these hero IDs or names")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--qps", type=float, default=4.0, help="Global request rate limit (site throttles under load)")
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=60.0, help="Per-request timeout in seconds")
    parser.add_argument("--refresh", action="store_true", help="Re-download cached files")
    parser.add_argument("--deep", action="store_true", help="Also scrape power/player-board tabs")
    parser.add_argument(
        "--position-variants",
        action="store_true",
        help="Also scrape per-position skill/equipment/skin variants",
    )
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--retry-errors", action="store_true", help="Retry only requests listed in manifest.json")
    args = parser.parse_args(argv)

    scraper = TianyuanScraper(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        date=args.date,
        heroes=args.heroes,
        max_workers=args.max_workers,
        qps=args.qps,
        retries=args.retries,
        timeout=args.timeout,
        refresh=args.refresh,
        include_deep=args.deep,
        position_variants=args.position_variants,
        normalize=not args.no_normalize,
        retry_errors=args.retry_errors,
    )
    scraper.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
