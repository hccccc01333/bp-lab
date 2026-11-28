"""Client for the Tianyuan Zhiyi (天元之弈) public-match statistics API.

The site exposes recent 巅峰赛 (high-rank solo queue) match data for 王者荣耀:

* ``GET /api/allheroes``            -- hero id/name/avatar dictionary
* ``GET /api/match/find``           -- combo win rate + match ids (5s rate limit)
* ``GET /api/match/detail``         -- one full game (0.5s rate limit)
* ``GET /api/hero/lane-matchups``   -- per-lane counter & synergy win rates
                                      (server-cached, no documented limit)

This module is deliberately dependency-free (stdlib only).  All responses are
cached on disk under ``data/raw/tyzy_cache`` so a scraper can be interrupted
and resumed without re-hitting the API.

Position codes: 0=对抗路, 1=中路, 2=发育路, 3=打野, 4=游走.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from ..paths import DATA_DIR

BASE_URL = "https://tianyuanzhiyi.com"
CACHE_DIR = DATA_DIR / "raw" / "tyzy_cache"

POSITION_NAMES = {
    0: "对抗路",
    1: "中路",
    2: "发育路",
    3: "打野",
    4: "游走",
}
NAME_TO_POSITION = {v: k for k, v in POSITION_NAMES.items()}

# Observed server-side limits (see the site's API modal).
FIND_MIN_INTERVAL = 5.2
DETAIL_MIN_INTERVAL = 0.6
LANE_MIN_INTERVAL = 0.1


class RateLimiter:
    """Simple thread-safe minimum-interval limiter keyed by name."""

    def __init__(self) -> None:
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()

    def wait(self, name: str, interval: float) -> None:
        with self._lock:
            now = time.monotonic()
            delta = now - self._last.get(name, -1e9)
            if delta < interval:
                time.sleep(interval - delta)
            self._last[name] = time.monotonic()


_LIMITER = RateLimiter()


class TyzyClient:
    """Cached, rate-limited client for the Tianyuan Zhiyi API."""

    def __init__(
        self,
        cache_dir: Path = CACHE_DIR,
        retries: int = 3,
        timeout: float = 60.0,
    ) -> None:
        self.cache_dir = cache_dir
        self.retries = retries
        self.timeout = timeout
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # low-level
    # ------------------------------------------------------------------
    def _cache_path(self, path: str, params: dict[str, Any]) -> Path:
        query = urllib.parse.urlencode(sorted(params.items()))
        key = hashlib.sha256(f"{path}?{query}".encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{path.strip('/').replace('/', '_')}_{key}.json"

    def _get(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        *,
        rate_limit: float = 0.0,
        rate_key: str = "default",
        use_cache: bool = True,
    ) -> dict[str, Any]:
        params = params or {}
        cache_path = self._cache_path(path, params)
        if use_cache and cache_path.exists():
            try:
                return json.loads(cache_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass

        url = BASE_URL + path + "?" + urllib.parse.urlencode(params)
        last_error: Exception | None = None
        for attempt in range(self.retries):
            if rate_limit:
                _LIMITER.wait(rate_key, rate_limit)
            try:
                request = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": "Mozilla/5.0 (KPLBP-RL research scraper)",
                        "Accept": "application/json",
                    },
                )
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                if use_cache:
                    cache_path.write_text(
                        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
                    )
                return payload
            except urllib.error.HTTPError as exc:
                last_error = exc
                body = ""
                try:
                    body = exc.read().decode("utf-8", errors="replace")[:200]
                except Exception:
                    pass
                if exc.code in (400, 404):
                    # Cache the negative result too, to avoid repeated bad calls.
                    payload = {"error": f"HTTP {exc.code}: {body}"}
                    if use_cache:
                        cache_path.write_text(
                            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
                        )
                    return payload
                time.sleep(1.5 * (attempt + 1))
            except Exception as exc:  # network / decode / timeout
                last_error = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"GET {url} failed after {self.retries} attempts: {last_error}")

    # ------------------------------------------------------------------
    # public endpoints
    # ------------------------------------------------------------------
    def all_heroes(self, use_cache: bool = True) -> list[dict[str, Any]]:
        data = self._get("/api/allheroes", use_cache=use_cache)
        return data if isinstance(data, list) else []

    def find(
        self,
        camp1: dict[int, int],
        camp2: dict[int, int] | None = None,
        *,
        camp1_exclude: dict[int, int] | None = None,
        camp2_exclude: dict[int, int] | None = None,
        days: int = 30,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        params = {
            "camp1Heroes": json.dumps(camp1, separators=(",", ":")),
            "camp2Heroes": json.dumps(camp2 or {}, separators=(",", ":")),
            "camp1ExcludeHeroes": json.dumps(camp1_exclude or {}, separators=(",", ":")),
            "camp2ExcludeHeroes": json.dumps(camp2_exclude or {}, separators=(",", ":")),
            "days": str(days),
        }
        return self._get(
            "/api/match/find", params, rate_limit=FIND_MIN_INTERVAL,
            rate_key="find", use_cache=use_cache,
        )

    def detail(self, game_id: str, use_cache: bool = True) -> dict[str, Any]:
        return self._get(
            "/api/match/detail", {"gameId": game_id},
            rate_limit=DETAIL_MIN_INTERVAL, rate_key="detail", use_cache=use_cache,
        )

    def lane_matchups(
        self, hero_id: int, position: int, use_cache: bool = True
    ) -> dict[str, Any]:
        return self._get(
            "/api/hero/lane-matchups",
            {"heroId": str(hero_id), "position": str(position)},
            rate_limit=LANE_MIN_INTERVAL, rate_key="lane", use_cache=use_cache,
        )


def hero_name_map(client: TyzyClient | None = None) -> dict[int, str]:
    client = client or TyzyClient()
    return {int(h["id"]): str(h["name"]) for h in client.all_heroes()}
