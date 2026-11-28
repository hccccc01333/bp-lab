"""Layer 1 — structured knowledge for KPL draft decisions.

This module is a *query facade*, not a new knowledge base.  It exposes the
assets already shipped with the project through one as-of-aware API:

* hero skills / capability bits (official hero pages + 133-hero capability table)
* synergy and counter relations (official design-intent relations + decision priors)
* version events (hero balance changes, launch dates)
* player hero pools (Camp player-history rows, hashed player id)
* team behaviour (KPL game archive: pick/ban frequency by team)

EPISTEMIC BOUNDARY
------------------
Everything here is descriptive knowledge about heroes, patches and historical
behaviour.  **No output is a win probability.**  Relation rows carry design
intent; player/team statistics are historical frequencies, not forecasts.
The value layer (:mod:`kplbp.stack.value`) combines these into a *proxy*
advantage score with an explicit caveat.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ..paths import PROJECT_ROOT

#: Capability bits used by the value layer; a subset of the 21-column table.
CORE_CAPS: tuple[str, ...] = (
    "前排", "开团", "控制", "保护", "爆发", "持续输出", "消耗", "机动",
)


@dataclass(frozen=True)
class HeroSkill:
    hero_id: int
    name: str
    title: str
    role: str
    release_date: str
    ratings: Mapping[str, int]
    skills: tuple[str, ...]
    source_url: str


@dataclass(frozen=True)
class Relation:
    a: int
    b: int
    kind: str  # counters / countered_by / partner
    note: str = ""
    rank: int = 0
    source: str = ""


@dataclass(frozen=True)
class VersionEvent:
    hero_id: int
    date: str
    version: str
    direction: str
    content: str


@dataclass
class StructuredKnowledge:
    """Lazy, dependency-injectable query facade over repository KB assets.

    All constructors accept optional explicit paths/frames so tests can run on
    tiny fixtures without touching the multi-MB game archive.  Missing assets
    degrade to empty results instead of raising.
    """

    root: Path = PROJECT_ROOT
    abilities_csv: Path | None = None
    relations_csv: Path | None = None
    capabilities_csv: Path | None = None
    version_parquet: Path | None = None
    player_parquet: Path | None = None
    games_parquet: Path | None = None
    decision_priors_jsonl: Path | None = None

    _abilities: dict[int, HeroSkill] | None = field(default=None, init=False, repr=False)
    _counters: dict[int, set[int]] | None = field(default=None, init=False, repr=False)
    _partners: dict[int, set[int]] | None = field(default=None, init=False, repr=False)
    _relations: list[Relation] | None = field(default=None, init=False, repr=False)
    _caps: dict[int, np.ndarray] | None = field(default=None, init=False, repr=False)
    _versions: pd.DataFrame | None = field(default=None, init=False, repr=False)
    _players: pd.DataFrame | None = field(default=None, init=False, repr=False)
    _games: pd.DataFrame | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        kb = self.root / "data/kb"
        proc = self.root / "data/processed"
        self.abilities_csv = Path(self.abilities_csv or kb / "hero_abilities_official.csv")
        self.relations_csv = Path(self.relations_csv or kb / "hero_relations_official.csv")
        self.capabilities_csv = Path(self.capabilities_csv or kb / "hero_capabilities_133.csv")
        self.version_parquet = Path(self.version_parquet or proc / "hero_version_changes.parquet")
        self.player_parquet = Path(self.player_parquet or proc / "camp_player_roles.parquet")
        self.games_parquet = Path(self.games_parquet or proc / "games.parquet")
        self.decision_priors_jsonl = Path(
            self.decision_priors_jsonl or kb / "hero_relation_decision_priors_v1.jsonl"
        )

    # ------------------------------------------------------------------ load
    @staticmethod
    def _text(value: object) -> str:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return ""
        try:
            if pd.isna(value):  # type: ignore[arg-type]
                return ""
        except (TypeError, ValueError):
            pass
        return str(value)

    @staticmethod
    def _read_csv(path: Path) -> pd.DataFrame:
        if not path.exists():
            return pd.DataFrame()
        try:
            return pd.read_csv(path, dtype={"hero_id": "Int64"})
        except Exception:  # pragma: no cover - corrupt optional asset
            return pd.DataFrame()

    @staticmethod
    def _read_parquet(path: Path) -> pd.DataFrame:
        if not path.exists():
            return pd.DataFrame()
        try:
            return pd.read_parquet(path)
        except Exception:  # pragma: no cover - corrupt optional asset
            return pd.DataFrame()

    def _ensure_abilities(self) -> None:
        if self._abilities is not None:
            return
        out: dict[int, HeroSkill] = {}
        for row in self._read_csv(self.abilities_csv).itertuples(index=False):
            hid = getattr(row, "hero_id", None)
            if hid is None or pd.isna(hid):
                continue
            rating_keys = ("生存能力", "攻击伤害", "技能效果", "上手难度")
            ratings = {}
            for key in rating_keys:
                value = getattr(row, key, None)
                if value is not None and not pd.isna(value):
                    ratings[key] = int(value)
            skill_names = self._text(getattr(row, "skill_names", ""))
            out[int(hid)] = HeroSkill(
                hero_id=int(hid),
                name=self._text(getattr(row, "hero_name", hid)) or str(hid),
                title=self._text(getattr(row, "title", "")),
                role=self._text(getattr(row, "official_role", "")),
                release_date=self._text(getattr(row, "release_date", ""))[:10],
                ratings=ratings,
                skills=tuple(s for s in skill_names.split("|") if s),
                source_url=self._text(getattr(row, "source_url", "")),
            )
        self._abilities = out

    def _ensure_relations(self) -> None:
        if self._relations is not None:
            return
        counters: dict[int, set[int]] = {}
        partners: dict[int, set[int]] = {}
        rows: list[Relation] = []
        frame = self._read_csv(self.relations_csv)
        for row in frame.itertuples(index=False):
            a = getattr(row, "hero_id", None)
            b = getattr(row, "other_id", None)
            kind = str(getattr(row, "relation", "") or "")
            if a is None or b is None or pd.isna(a) or pd.isna(b):
                continue
            a, b = int(a), int(b)
            rel = Relation(a, b, kind, str(getattr(row, "note", "") or ""),
                           int(getattr(row, "rank", 0) or 0),
                           str(getattr(row, "source_url", "") or ""))
            rows.append(rel)
            if kind == "counters":
                counters.setdefault(a, set()).add(b)
            elif kind == "countered_by":
                counters.setdefault(b, set()).add(a)
            elif kind == "partner":
                partners.setdefault(a, set()).add(b)
                partners.setdefault(b, set()).add(a)
        # Decision-prior cards use the same three relation words; merge them as
        # additional edges (design intent, never an effect size).
        if self.decision_priors_jsonl.exists():
            try:
                for line in self.decision_priors_jsonl.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    a, b, kind = int(r["source_hero_id"]), int(r["other_hero_id"]), str(r["relation"])
                    if kind == "counters":
                        counters.setdefault(a, set()).add(b)
                    elif kind == "countered_by":
                        counters.setdefault(b, set()).add(a)
                    elif kind == "partner":
                        partners.setdefault(a, set()).add(b)
                        partners.setdefault(b, set()).add(a)
            except Exception:  # pragma: no cover - optional asset
                pass
        self._counters, self._partners, self._relations = counters, partners, rows

    def _ensure_caps(self) -> None:
        if self._caps is not None:
            return
        out: dict[int, np.ndarray] = {}
        for row in self._read_csv(self.capabilities_csv).itertuples(index=False):
            hid = getattr(row, "hero_id", None)
            if hid is None or pd.isna(hid):
                continue
            out[int(hid)] = np.asarray(
                [float(getattr(row, cap, 0.0) or 0.0) for cap in CORE_CAPS], dtype=np.float32
            )
        self._caps = out

    # --------------------------------------------------------------- queries
    def skill(self, hero_id: int) -> HeroSkill | None:
        self._ensure_abilities()
        assert self._abilities is not None
        return self._abilities.get(int(hero_id))

    def skills(self, hero_id: int) -> tuple[str, ...]:
        card = self.skill(hero_id)
        return card.skills if card else ()

    def capabilities(self, hero_id: int) -> np.ndarray:
        self._ensure_caps()
        assert self._caps is not None
        return self._caps.get(int(hero_id), np.zeros(len(CORE_CAPS), dtype=np.float32))

    def counters(self, hero_id: int) -> tuple[int, ...]:
        self._ensure_relations()
        assert self._counters is not None
        return tuple(sorted(self._counters.get(int(hero_id), ())))

    def countered_by(self, hero_id: int) -> tuple[int, ...]:
        self._ensure_relations()
        assert self._counters is not None
        return tuple(sorted(a for a, targets in self._counters.items() if int(hero_id) in targets))

    def partners(self, hero_id: int) -> tuple[int, ...]:
        self._ensure_relations()
        assert self._partners is not None
        return tuple(sorted(self._partners.get(int(hero_id), ())))

    def relation(self, a: int, b: int) -> str | None:
        """Directed relation from ``a`` toward ``b``."""
        self._ensure_relations()
        assert self._counters is not None and self._partners is not None
        if b in self._counters.get(a, ()):
            return "counters"
        if a in self._counters.get(b, ()):
            return "countered_by"
        if b in self._partners.get(a, ()):
            return "partner"
        return None

    def synergy(self, a: int, b: int) -> float:
        """Signed pair score: +1 partner, -1 if b counters a, else 0."""
        rel = self.relation(a, b)
        if rel == "partner":
            return 1.0
        if rel == "countered_by":
            return -1.0
        return 0.0

    def find_relations(self, a: int, b: int) -> tuple[Relation, ...]:
        self._ensure_relations()
        assert self._relations is not None
        return tuple(r for r in self._relations
                     if {r.a, r.b} == {int(a), int(b)})

    # -------------------------------------------------------------- version
    def version_events(self, hero_id: int, as_of: str | None = None,
                       since: str | None = None) -> list[VersionEvent]:
        """Balance/launch events for a hero, optionally clipped to a date window."""
        if self._versions is None:
            self._versions = self._read_parquet(self.version_parquet)
        if self._versions.empty:
            return []
        sub = self._versions[self._versions["hero_id"].astype(int) == int(hero_id)]
        out = []
        for row in sub.itertuples(index=False):
            date = str(getattr(row, "date", ""))[:10]
            if as_of and date > str(as_of)[:10]:
                continue
            if since and date < str(since)[:10]:
                continue
            out.append(VersionEvent(
                hero_id=int(hero_id), date=date,
                version=str(getattr(row, "version", "") or ""),
                direction=str(getattr(row, "direction", "") or ""),
                content=str(getattr(row, "content", "") or ""),
            ))
        return sorted(out, key=lambda e: e.date)

    def recently_changed(self, hero_id: int, as_of: str, window_days: int = 180) -> bool:
        if not as_of:
            return False
        try:
            end = pd.Timestamp(str(as_of)[:10])
            start = end - pd.Timedelta(days=window_days)
        except Exception:
            return False
        return any(start <= pd.Timestamp(e.date) <= end
                   for e in self.version_events(hero_id, as_of=as_of))

    # ---------------------------------------------------------- player pool
    def player_pool(self, player_hash: str, as_of: str | None = None) -> dict[int, float]:
        """Historical hero comfort for a hashed Camp player id.

        Returns ``{hero_id: score in [0, 1]}`` where score blends career win
        rate and the platform's ``master_score``.  The source uses hashed ids
        and MM-DD timestamps; ``as_of`` filters on MM-DD only and is therefore
        a within-capture-window filter, not a full historical as-of join.
        """
        if self._players is None:
            self._players = self._read_parquet(self.player_parquet)
        if self._players.empty or "player_hash" not in self._players.columns:
            return {}
        sub = self._players[self._players["player_hash"].astype(str) == str(player_hash)]
        if as_of and "event_time" in sub.columns:
            cutoff = str(as_of)[5:10]
            sub = sub[sub["event_time"].astype(str).str[:5] <= cutoff]
        if sub.empty:
            return {}
        wr = pd.to_numeric(sub.get("career_win_rate"), errors="coerce").fillna(0.5)
        ms = pd.to_numeric(sub.get("master_score"), errors="coerce").fillna(0.0)
        score = 0.7 * wr.clip(0, 1) + 0.3 * (ms / 3000.0).clip(0, 1)
        tmp = pd.DataFrame({"hero_id": sub["hero_id"].astype(int), "score": score})
        return {int(h): float(v) for h, v in tmp.groupby("hero_id")["score"].mean().items()}

    # ------------------------------------------------------- team behaviour
    def team_behavior(self, team: str | int, as_of: str | None = None) -> dict:
        """Historical pick/ban frequency for a KPL team."""
        if self._games is None:
            self._games = self._read_parquet(self.games_parquet)
        if self._games.empty:
            return {}
        games = self._games
        mask = (games["team1"].astype(str) == str(team)) | (games["team2"].astype(str) == str(team))
        if "team1_id" in games.columns:
            mask |= (games["team1_id"].astype(str) == str(team)) | \
                    (games["team2_id"].astype(str) == str(team))
        if as_of and "date" in games.columns:
            mask &= pd.to_datetime(games["date"], errors="coerce") <= pd.Timestamp(str(as_of)[:10])
        sub = games[mask]
        if sub.empty:
            return {}
        picks: Counter[int] = Counter()
        bans: Counter[int] = Counter()
        for row in sub.itertuples(index=False):
            is_blue = str(getattr(row, "blue_team", "")) == str(team) or \
                str(getattr(row, "blue_team_id", "")) == str(team)
            pick_col = "picks_blue" if is_blue else "picks_red"
            ban_col = "bans_blue" if is_blue else "bans_red"
            pick_values = getattr(row, pick_col, None)
            ban_values = getattr(row, ban_col, None)
            for hero in np.asarray(() if pick_values is None else pick_values):
                picks[int(hero)] += 1
            for hero in np.asarray(() if ban_values is None else ban_values):
                bans[int(hero)] += 1
        return {
            "team": str(team),
            "n_games": int(len(sub)),
            "pick_freq": dict(sorted(picks.items())),
            "ban_freq": dict(sorted(bans.items())),
            "top_picks": [h for h, _ in picks.most_common(10)],
            "top_bans": [h for h, _ in bans.most_common(10)],
            "mean_ban_count": float(pd.to_numeric(
                sub.get("ban_count"), errors="coerce").fillna(0).mean()),
        }

    def as_of_profile(self, hero_id: int, date: str) -> dict:
        """Compact as-of hero card for downstream consumers."""
        card = self.skill(hero_id)
        return {
            "hero_id": int(hero_id),
            "name": card.name if card else str(hero_id),
            "role": card.role if card else "",
            "skills": list(card.skills) if card else [],
            "capabilities": [cap for cap, on in zip(CORE_CAPS, self.capabilities(hero_id)) if on],
            "counters": list(self.counters(hero_id)),
            "countered_by": list(self.countered_by(hero_id)),
            "partners": list(self.partners(hero_id)),
            "recent_changes": [e.content for e in self.version_events(hero_id, as_of=date)
                               if e.version],
            "as_of": str(date)[:10],
            "caveat": "descriptive knowledge only; no win-rate estimate",
        }
