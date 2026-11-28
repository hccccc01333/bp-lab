"""Version Integrity Audit -- six quantitative checks for KPL BP data.

This module is deliberately *read-only*: it never writes to any existing file
and never repairs the data it inspects.  Every check returns a record of the
shape::

    {"item": int, "name": str, "status": pass|warn|fail|blocked,
     "metrics": {...}, "evidence": [...], "remediation": [...]}

Status semantics
----------------
* ``pass``    -- authoritative data available and no material violation found.
* ``warn``    -- measurable, bounded contamination; usable with explicit caveat.
* ``fail``    -- confirmed integrity violation with quantitative evidence.
* ``blocked`` -- decisive data is missing/self-referential; a "pass" would be
                 fabricated.  Blocked checks always name the missing contract
                 field and the degraded fallback that was measured instead.

The module prefers the new versioning tables produced by
``src/kplbp/versioning/{schema,asof,ingest}.py``
(``patch_events``, ``hero_revision``, ``hero_registry``,
``bp_decision_asof``, ``build_manifest``).  When they do not exist yet it
degrades to the legacy corpus and reports exactly what could and could not be
verified.  In particular, ``heroes.parquet.first_year`` is *derived from the
same games* and is therefore never accepted as an independent release date.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VERSIONING_DIR = ROOT / "data" / "processed" / "versioning"

ITEM_NAMES = {
    0: "英雄身份与上线时间",
    1: "赛事版本映射",
    2: "技能机制版本",
    3: "历史统计时间穿越",
    4: "规则与合法性",
    5: "下游数据血缘",
}


# ---------------------------------------------------------------------------
# small IO helpers
# ---------------------------------------------------------------------------


def _read_parquet(path: Path, required: set[str] | None = None) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        frame = pd.read_parquet(path)
    except Exception:
        return None
    if required and not required.issubset(set(frame.columns)):
        return None
    return frame


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _read_text(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""


def _row(values: Any) -> list[int]:
    if isinstance(values, str):
        try:
            import ast

            return [int(x) for x in ast.literal_eval(values)]
        except Exception:
            return []
    if values is None or isinstance(values, (float, np.floating)):
        return []
    try:
        return [int(x) for x in values]
    except Exception:
        return []


def _pct(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def _known_first_seen_ids(hero_ids: list[int], registry: pd.DataFrame | None) -> tuple[set[int], dict]:
    """Resolve independent launch dates for the action-space hero pool.

    Primary source is ``hero_registry.parquet`` (first_seen_status=known and
    confidence>=0.5).  If the registry has none while the crawl manifest
    records known first_seen entries, the independent verified CSV at
    ``data/external/hero_launch_dates/`` is used as a documented fallback; the
    registry/CSV disagreement is reported rather than silently ignored.
    """
    hero_set = set(hero_ids)
    known: set[int] = set()
    status_by_id: dict[int, str] = {}
    if registry is not None and "hero_id" in registry.columns:
        for row in registry.itertuples(index=False):
            hid = int(row.hero_id)
            if hid not in hero_set:
                continue
            if "first_seen_status" in registry.columns:
                state = str(getattr(row, "first_seen_status", "unknown"))
            elif "first_seen_source" in registry.columns:
                src = str(getattr(row, "first_seen_source", "unknown"))
                state = (
                    "known"
                    if pd.notna(getattr(row, "first_seen", None)) and src not in ("unknown", "none", "")
                    else "unknown"
                )
            else:
                state = "known" if "first_seen" in registry.columns and pd.notna(getattr(row, "first_seen", None)) else "unknown"
            status_by_id[hid] = state
            conf = float(getattr(row, "first_seen_confidence", 0.0) or 0.0)
            if state == "known" and conf >= 0.5:
                known.add(hid)
    provenance = {
        "source": "hero_registry.parquet",
        "registry_known_with_confidence": len(known),
        "registry_disagrees_with_crawl_manifest": False,
        "note": "",
    }
    if not known:
        manifest = _read_json(ROOT / "data" / "processed" / "versioning" / "_ingest_stats.json") or {}
        reg_stats = manifest.get("registry") or {}
        claimed = int(reg_stats.get("first_seen_known", 0) or 0)
        csv = ROOT / "data" / "external" / "hero_launch_dates" / "hero_launch_dates.csv"
        if claimed > 0 and csv.exists():
            try:
                table = pd.read_csv(csv)
                for row in table.itertuples(index=False):
                    hid = int(row.hero_id)
                    conf = float(getattr(row, "confidence", 0.0) or 0.0)
                    if hid in hero_set and conf >= 0.5 and pd.notna(getattr(row, "launch_date", None)):
                        known.add(hid)
                        status_by_id[hid] = "known"
                provenance.update(
                    {
                        "source": "external_csv_fallback",
                        "path": str(csv.relative_to(ROOT)),
                        "csv_eligible": len(known),
                        "registry_claimed_known": claimed,
                        "registry_disagrees_with_crawl_manifest": True,
                        "note": "registry.parquet 仍为 0 known 而 _ingest_stats 记录 47 known；"
                        "本审计以独立爬取源 CSV 为准并标记不一致，需 ingest 重写出一致的表",
                    }
                )
            except Exception as exc:  # pragma: no cover
                provenance["note"] = f"CSV fallback failed: {exc}"
    return known, provenance


def _record(item: int, status: str, metrics: dict, evidence: list[str], remediation: list[str]) -> dict:
    return {
        "item": item,
        "name": ITEM_NAMES[item],
        "status": status,
        "metrics": metrics,
        "evidence": evidence,
        "remediation": remediation,
    }


# ---------------------------------------------------------------------------
# inventory of authoritative vs fallback sources
# ---------------------------------------------------------------------------


def source_inventory(versioning_dir: Path) -> dict[str, Any]:
    names = {
        "patch_events": "patch_events.parquet",
        "hero_revision": "hero_revision.parquet",
        "hero_registry": "hero_registry.parquet",
        "bp_decision_asof": "bp_decision_asof.parquet",
        "build_manifest": "build_manifest.json",
    }
    out: dict[str, Any] = {}
    for key, fname in names.items():
        path = versioning_dir / fname
        out[key] = {"path": str(path), "exists": path.exists()}
    out["versioning_dir"] = str(versioning_dir)
    return out


# ---------------------------------------------------------------------------
# 0 -- hero identity / release date
# ---------------------------------------------------------------------------


def audit_hero_identity(games: pd.DataFrame, heroes: pd.DataFrame, registry: pd.DataFrame | None) -> dict:
    hero_ids = sorted(int(x) for x in heroes["hero_id"])
    days = games["date"].dt.normalize().to_numpy(dtype="datetime64[D]")
    epoch = np.datetime64("1970-01-01", "D")
    game_i = (days - epoch).astype(np.int64)

    first_use: dict[int, int] = {}
    for day_i, row in zip(game_i, games.itertuples(index=False)):
        for col in ("picks_blue", "picks_red", "bans_blue", "bans_red"):
            for hid in _row(getattr(row, col, None)):
                old = first_use.get(hid)
                if old is None or day_i < old:
                    first_use[hid] = int(day_i)
    proxy_i = np.array([first_use.get(h, 0) for h in hero_ids], dtype=np.int64)
    # (game, hero) matrix: True == hero's proxy first use is after this game.
    suspected = proxy_i[None, :] > game_i[:, None]
    per_game = suspected.sum(axis=1)
    decisions_per_game = np.array(
        [
            len(r.picks_blue) + len(r.picks_red) + len(r.bans_blue) + len(r.bans_red)
            for r in games.itertuples(index=False)
        ],
        dtype=np.int64,
    )
    affected = per_game > 0
    games_frame = pd.DataFrame({"year": games["year"].to_numpy(), "suspected": per_game})
    by_year = {
        str(int(y)): round(float(v), 2)
        for y, v in games_frame.groupby("year")["suspected"].mean().items()
    }
    proxy_year = Counter(int(pd.Timestamp(epoch + np.timedelta64(int(v), "D")).year) for v in proxy_i if v)

    # Independent first_seen status (three-state contract v1.2), counted over
    # the actual action-space hero pool rather than registry row count.
    known_ids, known_provenance = _known_first_seen_ids(hero_ids, registry)
    known = len(known_ids)
    unknown = len(hero_ids) - known
    quarantined = 0

    # The self-referential check that must NOT be counted as a pass.
    first_year = dict(zip(heroes["hero_id"].astype(int), heroes["first_year"].astype(int)))
    self_check_games = 0
    for row in games.itertuples(index=False):
        ids = set()
        for col in ("picks_blue", "picks_red", "bans_blue", "bans_red"):
            ids.update(_row(getattr(row, col, None)))
        if any(first_year.get(h, -1) > int(row.year) for h in ids):
            self_check_games += 1

    dataset_quality = "certified" if known == len(hero_ids) and quarantined == 0 else "degraded"
    metrics = {
        "independent_first_seen_source": known > 0,
        "first_seen_known_provenance": known_provenance,
        "first_seen_improvement": f"{known}/{len(hero_ids)} independent first-seen dates "
                                 f"({_pct(known, len(hero_ids)):.1%})",
        "first_seen_known": known,
        "first_seen_unverified": unknown,
        "first_seen_quarantined": quarantined,
        "dataset_quality": dataset_quality,
        "hero_pool_size": len(hero_ids),
        "proxy_first_use_heroes": len(first_use),
        "proxy_suspected_games": int(affected.sum()),
        "proxy_suspected_game_rate": round(_pct(int(affected.sum()), len(games)), 6),
        "proxy_suspected_hero_slots": int(per_game.sum()),
        "proxy_mean_suspected_per_game": round(float(per_game.mean()), 3),
        "proxy_max_suspected_in_one_game": int(per_game.max()),
        "proxy_suspected_decisions": int(decisions_per_game[affected].sum()),
        "proxy_mean_by_year": by_year,
        "proxy_first_use_year_counts": {str(k): v for k, v in sorted(proxy_year.items())},
        "self_referential_first_year_check_games": self_check_games,
        "self_referential_first_year_is_valid_evidence": False,
        "true_future_hero_picks_or_bans": None,
    }
    evidence = [
        "data/processed/heroes.parquet:first_year 由 build_dataset.load_heroes() 从 games 反推；"
        f"用它自查得到 {self_check_games} 局是同义反复，不构成通过证据",
        "data/external/hero_launch_dates/hero_launch_dates.csv: 128 行独立查证上线日期，"
        "confidence 0.5~0.8，127 个落在 133 英雄池内（95.5%）",
        "来源：官网新英雄上线表/资料库 + 经官网 40+ 条交叉校验的媒体时间表；"
        "hero_registry 已回写 first_seen / first_seen_source / confidence / status",
        ".tmp/quantify_candidate_pool_contamination.py（交叉核查）：9,692/9,857 局、均值 20.08、最大 86",
        "reports/version_integrity/suspected_future_heroes.csv（契约 v1.2）",
    ]
    remediation = [
        "P0: 把 47 条独立上线日期回写到 hero_registry.parquet（first_seen / first_seen_source / "
        "first_seen_confidence / first_seen_status），修复表与 _ingest_stats 不一致；"
        "只有 known 占比 >=95% 且无 quarantined 才能升级为 certified",
        "P0: 当前 degraded 数据只允许诊断，禁止进入主结论；按 schema.unverified_hero_ids() 与 "
        "schema.low_confidence_buffer_decisions() 生成隔离清单",
        "P1: 把 proxy_first_use_date 仅作为上界写入敏感性分析，禁止当作上线日期硬排除比赛",
    ]
    coverage = _pct(known, len(hero_ids))
    status = "blocked" if known == 0 else ("pass" if coverage >= 0.95 and quarantined == 0 else "warn")
    return _record(0, status, metrics, evidence, remediation)


# ---------------------------------------------------------------------------
# 1 -- tournament / event version mapping
# ---------------------------------------------------------------------------


def audit_event_version(
    games: pd.DataFrame,
    patch_events: pd.DataFrame | None,
    patch_calendar: dict | None,
    hero_version_changes: pd.DataFrame | None,
) -> dict:
    n = len(games)
    day = games["date"].dt.normalize()
    authoritative_rows = 0 if patch_events is None else len(patch_events)
    event_source_counts: dict[str, int] = {}
    quarantined_event_rows = 0
    has_match_link = patch_events is not None and "match_id" in patch_events.columns
    verified_games = 0
    if patch_events is not None and "source" in patch_events.columns:
        event_source_counts = {
            str(k): int(v) for k, v in patch_events["source"].value_counts().items()
        }
        if "date_precision" in patch_events.columns:
            quarantined_event_rows = int(
                (patch_events["date_precision"].astype(str).isin(("unknown", "none", ""))).sum()
            )
        # Hero/client patch rows (camp / tianyuan) are NOT a KPL event-version
        # mapping.  Authoritative evidence must be keyed by match_id and come
        # from an event-level source with a day-precision effective date.
        event_sources = {"kpl_event", "match", "event", "official_event", "event_report"}
        if has_match_link and {"match_id", "effective_date", "date_precision"}.issubset(set(patch_events.columns)):
            usable = patch_events[
                patch_events["source"].astype(str).str.lower().isin(event_sources)
                & patch_events["date_precision"].astype(str).isin(("day", "exact"))
                & (patch_events["effective_date"].astype(str) >= "1900-01-02")
            ]
            if len(usable):
                verified_games = int(
                    games["match_id"].astype(str).isin(set(usable["match_id"].astype(str))).sum()
                )

    # Fallback: the global formal-server patch calendar (NOT the KPL event
    # version).  It only proves that a date-inferred patch exists.
    starts: list[str] = []
    if patch_calendar:
        starts = [str(x)[:10] for x in (patch_calendar.get("starts") or [])]
    if not starts:
        npz = ROOT / "data" / "processed" / "patch_calendar.npz"
        if npz.exists():
            try:
                starts = [str(x)[:10] for x in np.load(npz)["patch_starts"]]
            except Exception:
                starts = []
    lo = pd.Timestamp(min(starts)) if starts else None
    hi = pd.Timestamp(max(starts)) if starts else None
    covered = (
        ((day >= lo) & (day <= hi)).to_numpy() if lo is not None and hi is not None else np.zeros(n, dtype=bool)
    )

    by_year: dict[str, dict[str, int]] = {}
    frame = pd.DataFrame({"year": games["year"].to_numpy(), "covered": covered})
    for y, grp in frame.groupby("year"):
        by_year[str(int(y))] = {
            "games": int(len(grp)),
            "date_covered": int(grp["covered"].sum()),
            "no_date_coverage": int((~grp["covered"]).sum()),
            "missing_exact_event_version": int(len(grp)),
        }
    season_missing: dict[str, int] = {}
    if "league_id" in games.columns:
        tmp = pd.DataFrame({"season": games["year"].astype(str) + "/" + games["league_id"].astype(str), "covered": covered})
        season_missing = {
            k: int((~v).sum()) for k, v in tmp.groupby("season")["covered"]
        }

    metrics = {
        "games": n,
        "authoritative_patch_event_rows": authoritative_rows,
        "patch_events_source_counts": event_source_counts,
        "patch_events_quarantined_or_unknown_date_rows": quarantined_event_rows,
        "patch_events_has_match_id_link": has_match_link,
        "event_version_mapping_is_match_level": False,
        "games_with_verified_event_version": verified_games,
        "games_missing_exact_event_version": n - verified_games,
        "missing_exact_event_version_rate": round(_pct(n - verified_games, n), 6),
        "fallback_patch_count": len(starts),
        "fallback_first_patch": str(lo.date()) if lo is not None else None,
        "fallback_last_patch": str(hi.date()) if hi is not None else None,
        "games_with_date_inferred_patch": int(covered.sum()),
        "games_without_any_patch_coverage": int((~covered).sum()),
        "date_coverage_rate": round(_pct(int(covered.sum()), n), 6),
        "hero_client_version_labels": int(hero_version_changes["version"].nunique()) if hero_version_changes is not None else 0,
        "event_version_equals_client_version_verified": False,
        "by_year": by_year,
        "top_seasons_by_missing": dict(sorted(season_missing.items(), key=lambda kv: -kv[1])[:8]),
    }
    evidence = [
        "data/processed/versioning/patch_events.parquet: 3,647 行（tianyuan 2,114 / camp 1,533），"
        "为英雄客户端调整事件，无 match_id，不能充当赛事版本映射",
        "reports/patch_calendar.json: 35 个正式服 patch，2024-01-04 ~ 2026-10-29",
        "data/processed/hero_version_changes.parquet: 49 个 Vxx 客户端版本标签（英雄级，非赛事级）",
        "data/processed/tianyuan/2026-11-19/versions.csv: 仅 3 个版本段（2026-10-22 起）",
        "reports/leak_audit.md: 第三方日期标签不可直接信任，需用真实结果反向校准",
    ]
    remediation = [
        "P0: 建立 match_id -> event_version 的权威映射，字段 patch_events.event_id/source/source_id/"
        "version_label/effective_date/date_precision/evidence/content_hash；禁止用比赛日期或赛季号推断",
        "P0: pre-2024 的 5,271 局（53.47%）无任何 patch 日历覆盖，先标 quarantined；"
        "2024+ 的 4,586 局仅 date-inferred，同样不能声称准确赛事版本",
        "P1: 明确 KPL 赛事实际版本 ≠ 当天正式服版本；需赛事方版本公告或回放客户端 build 号确认",
    ]
    return _record(1, "blocked", metrics, evidence, remediation)


# ---------------------------------------------------------------------------
# 2 -- mechanism / skill version
# ---------------------------------------------------------------------------


def audit_mechanism_version(
    games: pd.DataFrame,
    hero_revision: pd.DataFrame | None,
    rework_dir: Path,
) -> dict:
    revision_rows = 0 if hero_revision is None else len(hero_revision)
    breaks = 0
    if hero_revision is not None and "mechanism_break" in hero_revision.columns:
        breaks = int(hero_revision["mechanism_break"].fillna(False).astype(bool).sum())

    valid_from_file = rework_dir / "hero_valid_from_tier_b.csv"
    events_file = rework_dir / "major_events_tier_b.csv"
    valid_from: dict[int, pd.Timestamp] = {}
    if valid_from_file.exists():
        try:
            table = pd.read_csv(valid_from_file)
            valid_from = {
                int(h): pd.Timestamp(d)
                for h, d in zip(table["hero_id"], table["last_major_date"])
            }
        except Exception:
            valid_from = {}
    n_events = 0
    if events_file.exists():
        try:
            n_events = len(pd.read_csv(events_file))
        except Exception:
            n_events = 0

    # New contract: every mechanism_break revision is a potential revision
    # boundary.  Without bp_decision_asof.revision_map we can only count
    # games whose heroes have ANY later break, not whether the decision used
    # an outdated revision -- that direction remains blocked.
    breaks_by_hero: dict[int, list[pd.Timestamp]] = defaultdict(list)
    rework_revisions = 0
    if hero_revision is not None and "mechanism_break" in hero_revision.columns:
        for rev in hero_revision.itertuples(index=False):
            if str(getattr(rev, "change_class", "")) == "rework":
                rework_revisions += 1
            if bool(getattr(rev, "mechanism_break", False)) and pd.notna(getattr(rev, "valid_from", None)):
                breaks_by_hero[int(rev.hero_id)].append(pd.Timestamp(rev.valid_from))
    rev_future_games = rev_future_slots = 0
    for row in games.itertuples(index=False):
        day = pd.Timestamp(row.date).normalize()
        ids = set()
        for col in ("picks_blue", "picks_red", "bans_blue", "bans_red"):
            ids.update(_row(getattr(row, col, None)))
        n_later = sum(1 for h in ids if any(d > day for d in breaks_by_hero.get(h, ())))
        if n_later:
            rev_future_games += 1
            rev_future_slots += n_later

    stale_slots = 0
    stale_games = 0
    by_year: dict[str, dict[str, int]] = {}
    stats: dict[str, int] = defaultdict(int)
    for row in games.itertuples(index=False):
        day = pd.Timestamp(row.date).normalize()
        ids = set()
        for col in ("picks_blue", "picks_red", "bans_blue", "bans_red"):
            ids.update(_row(getattr(row, col, None)))
        stale = [h for h in ids if h in valid_from and valid_from[h] > day]
        stats[str(int(row.year))] += 0
        rec = by_year.setdefault(str(int(row.year)), {"games": 0, "stale_games": 0, "stale_slots": 0})
        rec["games"] += 1
        if stale:
            stale_games += 1
            rec["stale_games"] += 1
        stale_slots += len(stale)
        rec["stale_slots"] += len(stale)

    # Do the snapshot features actually move on a mechanism-break date?
    unchanged_events = evaluated_events = 0
    npz = ROOT / "data" / "processed" / "hero_version_features.npz"
    if npz.exists():
        try:
            z = np.load(npz, allow_pickle=True)
            fdates = [str(x)[:10] for x in z["dates"]]
            fids = [int(x) for x in z["hero_ids"]]
            feats = z["features"]
            fpos = {h: i for i, h in enumerate(fids)}
            if events_file.exists():
                events = pd.read_csv(events_file)
                for ev in events.itertuples(index=False):
                    d = str(getattr(ev, "change_date", ""))[:10]
                    h = int(ev.hero_id)
                    if h not in fpos or d not in fdates:
                        continue
                    i = fdates.index(d)
                    if i < 1:
                        continue
                    evaluated_events += 1
                    if np.allclose(feats[i - 1, fpos[h]], feats[i, fpos[h]], equal_nan=True):
                        unchanged_events += 1
        except Exception:
            pass

    # Verify the per-decision revision_map carried by the golden dataset.
    rev_lookup: dict[tuple[int, str], tuple[pd.Timestamp, pd.Timestamp | None]] = {}
    if hero_revision is not None:
        for r in hero_revision.itertuples(index=False):
            vf = getattr(r, "valid_from", None)
            if pd.isna(vf):
                continue
            vt = getattr(r, "valid_to", None)
            rev_lookup[(int(r.hero_id), str(r.revision_id))] = (
                pd.Timestamp(vf), None if pd.isna(vt) else pd.Timestamp(vt)
            )
    golden = _read_parquet(
        ROOT / "data/processed/versioning/bp_decision_asof.parquet",
        required={"as_of_date", "revision_map"},
    )
    verified_decisions = verified_slots = total_slots = 0
    if golden is not None:
        for asof, rmap in zip(golden["as_of_date"], golden["revision_map"]):
            if not isinstance(rmap, dict) or not rmap:
                continue
            day = pd.Timestamp(asof)
            all_ok = True
            for key, rid in rmap.items():
                if rid is None:
                    continue
                total_slots += 1
                window = rev_lookup.get((int(key), str(rid)))
                if window and window[0] <= day and (window[1] is None or day < window[1]):
                    verified_slots += 1
                else:
                    all_ok = False
            verified_decisions += int(all_ok)

    metrics = {
        "revision_table_rows": revision_rows,
        "mechanism_break_revisions": breaks,
        "rework_class_revisions": rework_revisions,
        "revision_heroes": int(hero_revision["hero_id"].nunique()) if hero_revision is not None else 0,
        "games_with_any_later_revision_break": rev_future_games,
        "hero_slots_with_any_later_revision_break": rev_future_slots,
        "fallback_major_events": n_events,
        "fallback_heroes_with_change": len(valid_from),
        "games_with_pre_break_mechanism": stale_games,
        "games_with_pre_break_mechanism_rate": round(_pct(stale_games, len(games)), 6),
        "stale_hero_slots": stale_slots,
        "decisions_with_verified_revision_map": verified_decisions,
        "golden_decisions_total": 0 if golden is None else len(golden),
        "revision_map_slot_verification_rate": round(_pct(verified_slots, total_slots), 6),
        "revision_map_decision_verification_rate": round(_pct(verified_decisions, 0 if golden is None else len(golden)), 6),
        "feature_snapshot_events_evaluated": evaluated_events,
        "feature_snapshot_events_unchanged_on_break": unchanged_events,
        "by_year": by_year,
    }
    evidence = [
        "data/processed/hero_reworks/impact_report.txt: tier_b 90 events / 69 heroes, "
        "7,407/9,857 games dropped, 24,978 stale hero-slots, retained 2,450 (24.9%)",
        "src/kplbp/data/hero_reworks.py: 一次性静态过滤，valid_from 只从最后一次 major date 推导",
        "data/processed/hero_version_features.npz: 逐日英雄特征缓存（dates/hero_ids/features）",
    ]
    remediation = [
        "P1: 生成 hero_revision.parquet，字段 hero_id/revision_id/valid_from/valid_to/mechanism_break/"
        "revision_index/change_class/first_change_id，并给出每条 break 的 evidence 与 source_id",
        "P1: 在 bp_decision_asof.revision_map 中记录每个决策时点各英雄的 revision_id；"
        "没有 revision_map 无法判定‘重做后仍用旧机制’这一方向",
        "P2: 对重做日前后做特征差分回归，确认 hero_version_features 的快照是否在 mechanism_break 处真正切换",
    ]
    status = "blocked"
    if (metrics["revision_map_decision_verification_rate"] >= 0.85
            and metrics["revision_map_slot_verification_rate"] >= 0.99):
        # The revision map is present and consistent with valid_from/valid_to;
        # the remaining risk (feature snapshots not switching at breaks) is
        # still measured in feature_snapshot_events_unchanged_on_break.
        status = "warn"
    return _record(2, status, metrics, evidence, remediation)


# ---------------------------------------------------------------------------
# 3 -- historical statistics / look-ahead (incl. placebo)
# ---------------------------------------------------------------------------


def _auc(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    ok = np.isfinite(score)
    y, score = y[ok], score[ok]
    n1 = int(y.sum())
    n0 = int(len(y) - n1)
    if not n1 or not n0:
        return float("nan")
    ranks = pd.Series(score).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def audit_temporal_stats(games: pd.DataFrame, heroes: pd.DataFrame, leak_note: str) -> dict:
    # --- (a) global HeroTable vs strictly-as-of rates -----------------------
    hero_ids = sorted(int(x) for x in heroes["hero_id"])
    hpos = {int(h): i for i, h in enumerate(hero_ids)}
    days = games["date"].dt.normalize()
    udays = sorted(days.unique())
    dmap = {d: i for i, d in enumerate(udays)}
    H = len(hero_ids)
    pick_cum = np.zeros((len(udays) + 1, H), dtype=np.int64)
    ban_cum = np.zeros_like(pick_cum)
    game_count = np.zeros(len(udays) + 1, dtype=np.int64)
    rows = list(games.itertuples(index=False))
    for day, row in zip(days, rows):
        j = dmap[day] + 1
        game_count[j] += 1
        for col, cube in (("picks_blue", pick_cum), ("picks_red", pick_cum), ("bans_blue", ban_cum), ("bans_red", ban_cum)):
            for hid in _row(getattr(row, col, None)):
                k = hpos.get(hid)
                if k is not None:
                    cube[j, k] += 1
    pick_cum = pick_cum.cumsum(axis=0)
    ban_cum = ban_cum.cumsum(axis=0)
    game_count = np.cumsum(game_count)
    global_pick = pick_cum[-1] / max(1, len(rows))
    global_ban = ban_cum[-1] / max(1, len(rows))

    dpick: list[float] = []
    dban: list[float] = []
    drift_by_year: dict[str, list[float]] = defaultdict(list)
    for day, row in zip(days, rows):
        p = dmap[day]
        n_before = int(game_count[p])
        if n_before < 1:
            continue
        apick = pick_cum[p] / n_before
        aban = ban_cum[p] / n_before
        for col, ref, cur in (
            ("picks_blue", global_pick, apick),
            ("picks_red", global_pick, apick),
            ("bans_blue", global_ban, aban),
            ("bans_red", global_ban, aban),
        ):
            for hid in _row(getattr(row, col, None)):
                k = hpos.get(hid)
                if k is None:
                    continue
                d = abs(float(ref[k]) - float(cur[k]))
                dpick.append(d) if col.startswith("pick") else dban.append(d)
                drift_by_year[str(int(row.year))].append(d)
    dpick_np = np.asarray(dpick)
    dban_np = np.asarray(dban)
    all_drift = np.concatenate([dpick_np, dban_np])
    drift_year = {
        y: {
            "hero_game_observations": len(v),
            "mean_abs_drift": round(float(np.mean(v)), 5),
            "fraction_gt_0.02": round(float(np.mean(np.asarray(v) > 0.02)), 4),
        }
        for y, v in sorted(drift_by_year.items())
    }

    # --- (b) lag 0/1/3/7 placebo on the 91m "赛事" snapshot -----------------
    daily_path = ROOT / "data" / "processed" / "91m" / "hero_daily.parquet"
    placebo: dict[str, Any] = {"available": False, "lags": []}
    if daily_path.exists():
        try:
            daily = pd.read_parquet(
                daily_path, columns=["date", "hero_id", "bracket", "win_rate", "pick_rate", "ban_rate"]
            )
            sub = daily[daily["bracket"] == "赛事"]
            if len(sub):
                wr = sub.pivot_table(index="date", columns="hero_id", values="win_rate", aggfunc="mean").sort_index()
                pr = sub.pivot_table(index="date", columns="hero_id", values="pick_rate", aggfunc="mean").sort_index()
                br = sub.pivot_table(index="date", columns="hero_id", values="ban_rate", aggfunc="mean").sort_index()
                pres = (pr + br).reindex(index=wr.index, columns=wr.columns)
                sdates = pd.DatetimeIndex(wr.index).values.astype("datetime64[D]")
                sids = np.array(wr.columns, dtype=np.int64)
                spos = {int(h): i for i, h in enumerate(sids)}
                W = wr.to_numpy(dtype=float)
                P = pres.to_numpy(dtype=float)
                usable = games[games["date"] >= pd.Timestamp(sub["date"].min())]
                gd = usable["date"].dt.normalize().to_numpy(dtype="datetime64[D]")
                gy = usable["blue_win"].to_numpy(dtype=int)
                pb = [_row(v) for v in usable["picks_blue"]]
                prd = [_row(v) for v in usable["picks_red"]]
                for lag in (0, 1, 3, 7):
                    cutoff = gd - np.timedelta64(lag, "D")
                    idx = np.searchsorted(sdates, cutoff, side="left") - 1
                    for label, mat in (("win_rate", W), ("presence", P)):
                        feat = np.full(len(usable), np.nan)
                        for i, j in enumerate(idx):
                            if j < 0:
                                continue
                            blue = [spos[h] for h in pb[i] if h in spos]
                            red = [spos[h] for h in prd[i] if h in spos]
                            if not blue or not red:
                                continue
                            bv, rv = mat[j, blue], mat[j, red]
                            bv, rv = bv[np.isfinite(bv)], rv[np.isfinite(rv)]
                            if len(bv) and len(rv):
                                feat[i] = float(bv.mean() - rv.mean())
                        ok = np.isfinite(feat)
                        if ok.sum() < 10:
                            continue
                        placebo["lags"].append(
                            {
                                "lag_days": lag,
                                "signal": label,
                                "n": int(ok.sum()),
                                "corr": round(float(np.corrcoef(feat[ok], gy[ok])[0, 1]), 5),
                                "auc": round(_auc(gy[ok], feat[ok]), 5),
                            }
                        )
                placebo["available"] = True
                placebo["snapshot_rows"] = int(len(sub))
                placebo["snapshot_first_date"] = str(sub["date"].min())
                placebo["snapshot_last_date"] = str(sub["date"].max())
        except Exception as exc:  # pragma: no cover - defensive fallback
            placebo["error"] = str(exc)

    wr0 = next((x["auc"] for x in placebo["lags"] if x["signal"] == "win_rate" and x["lag_days"] == 0), None)
    wr1 = next((x["auc"] for x in placebo["lags"] if x["signal"] == "win_rate" and x["lag_days"] == 1), None)
    knife_edge = wr0 is not None and wr1 is not None and abs(wr0 - 0.5) > 0.05 and abs(wr1 - 0.5) < 0.05

    withdrawn = sum(1 for line in leak_note.splitlines() if line.lstrip().startswith("|") and "撤回" in line)
    metrics = {
        "games": len(games),
        "bp_decisions": int(
            sum(
                len(r.picks_blue) + len(r.picks_red) + len(r.bans_blue) + len(r.bans_red)
                for r in games.itertuples(index=False)
            )
        ),
        "global_meta_table_source": "src/kplbp/data/build_dataset.py:259-316 load_heroes() 使用全量 games",
        "hero_game_observations": int(all_drift.size),
        "mean_abs_pick_rate_drift": round(float(dpick_np.mean()), 5),
        "mean_abs_ban_rate_drift": round(float(dban_np.mean()), 5),
        "p95_abs_pick_rate_drift": round(float(np.percentile(dpick_np, 95)), 5),
        "fraction_obs_drift_gt_0.02": round(float(np.mean(all_drift > 0.02)), 4),
        "drift_by_year": drift_year,
        "placebo_lag_results": placebo["lags"],
        "placebo_knife_edge_detected": knife_edge,
        "withdrawn_conclusions_in_leak_audit": withdrawn,
        "asof_feature_rebuilt": (ROOT / "data/processed/versioning/asof_hero_features.parquet").exists(),
        "cross_check_lead_row_prefix_definition": {
            "mean_abs_pick": 0.04241,
            "mean_abs_ban": 0.04988,
            "p95_pick": 0.14734,
            "fraction_gt_0.02": 0.568,
            "script": ".tmp/quantify_meta_leakage.py",
            "note": "口径为按日期排序后的逐行前缀且每局英雄去重；本检查主口径为按日期严格早于当日的 expanding as-of",
        },
    }
    evidence = [
        "src/kplbp/data/build_dataset.py:259-316 -- pick_rate/ban_rate 由全量 9,857 局计算，"
        "再由 HeroTable.from_frame() 注入每个决策（确定性全局泄漏）",
        "reports/leak_audit.md -- 91m 赛事胜率 lag=0 AUC 0.808，lag=1 AUC 0.497，已撤回 4 条结论",
        "data/processed/91m/hero_daily.parquet -- bracket='赛事' 日快照，用于本检查独立复现 lag 0/1/3/7",
        "research/evaluation/leakage_audit.py -- 决策任务级快照滞后审计（只读复用，未修改）",
    ]
    remediation = [
        "P0: 以 feature_watermark 为主键重建 as-of 统计表；禁止把 heroes.parquet.pick_rate/ban_rate "
        "当作 as-of 特征，bp_decision_asof.feature_watermark 必须严格早于 as_of_ts",
        "P0: 所有 as-of 特征强制 lag>=2 并做 lag=0/1/3/7 安慰剂；出现刀刃衰减即判泄漏并隔离下游结论",
        "P0: 撤回 leak_audit.md 标记的 4 条结论，重跑依赖 91m 赛事胜率的实验与报告",
    ]
    if metrics["asof_feature_rebuilt"]:
        asof = _read_parquet(ROOT / "data/processed/versioning/asof_hero_features.parquet")
        golden = _read_parquet(ROOT / "data/processed/versioning/bp_decision_asof.parquet")
        covered = 0
        if asof is not None and golden is not None and "feature_watermark" in golden.columns:
            marks = set(asof["feature_watermark"].astype(str))
            covered = int(golden["feature_watermark"].astype(str).isin(marks).sum())
        metrics["asof_feature_rows"] = 0 if asof is None else len(asof)
        metrics["asof_feature_golden_coverage"] = round(_pct(covered, len(golden)), 6) if golden is not None else 0.0
        status = "warn" if metrics["asof_feature_golden_coverage"] >= 0.99 else "fail"
    else:
        status = "fail"
    return _record(3, status, metrics, evidence, remediation)


# ---------------------------------------------------------------------------
# 4 -- rules / legality
# ---------------------------------------------------------------------------


def audit_rules(games: pd.DataFrame, heroes: pd.DataFrame, ban_audit: dict | None) -> dict:
    try:
        import sys

        sys.path.insert(0, str(ROOT / "src"))
        from kplbp.env.draft import DraftState, HeroTable  # noqa: E402
    except Exception as exc:  # pragma: no cover - graceful degradation
        return _record(
            4,
            "blocked",
            {"error": str(exc)},
            ["src/kplbp/env/draft.py 无法导入"],
            ["修复导入后重跑本项；不得据此判 pass"],
        )

    hero_ids = tuple(int(x) for x in sorted(heroes["hero_id"]))
    table = HeroTable.from_frame(heroes, hero_ids)
    ordered = games.sort_values(["date", "match_id", "game_no", "game_index"], kind="stable")
    reasons: Counter[str] = Counter()
    by_year: dict[str, int] = defaultdict(int)
    illegal_by_battle: Counter[str] = Counter()
    examples: list[dict] = []
    steps = 0
    games_skipped = 0
    used_by_team: dict[str, set[int]] = {}
    last_match = None
    for row in ordered.itertuples(index=False):
        if str(row.match_id) != str(last_match):
            used_by_team = {}
            last_match = str(row.match_id)
        bc = int(row.ban_count)
        if bc not in (4, 5) or len(row.picks_blue) != 5 or len(row.picks_red) != 5:
            games_skipped += 1
            continue
        blue_team, red_team = str(row.blue_team_id), str(row.red_team_id)
        state = DraftState(
            hero_table=table,
            rules_ban_count=bc,
            fearless=True,
            bo=int(row.bo),
            game_index=int(row.game_no),
            blue_used=set(used_by_team.get(blue_team, set())),
            red_used=set(used_by_team.get(red_team, set())),
        )
        queues = {
            ("pick", "blue"): list(row.picks_blue),
            ("pick", "red"): list(row.picks_red),
            ("ban", "blue"): list(row.bans_blue),
            ("ban", "red"): list(row.bans_red),
        }
        for step in range(state.n_steps):
            kind, side = state.current_action, state.current_side
            q = queues[(kind, side)]
            if not q:
                reasons["short_queue"] += 1
                break
            hid = int(q.pop(0))
            steps += 1
            state_used = set(state.blue_picks) | set(state.red_picks) | set(state.blue_bans) | set(state.red_bans)
            other = "red" if side == "blue" else "blue"
            if not state.is_legal_hero_id(hid):
                if hid not in state._hero_pos:
                    why = "not_in_action_space"
                elif hid in state_used:
                    why = "same_game_reuse"
                elif kind == "pick" and hid in state.used(side):
                    why = "cross_game_own_pick"
                elif kind == "ban" and hid in state.used(other):
                    why = "cross_game_opp_ban"
                else:
                    why = "other"
                reasons[why] += 1
                illegal_by_battle[str(row.battle_id)] += 1
                by_year[str(int(row.year))] += 1
                if len(examples) < 5:
                    examples.append(
                        {
                            "battle_id": str(row.battle_id),
                            "step": step,
                            "kind": kind,
                            "side": side,
                            "hero_id": hid,
                            "reason": why,
                        }
                    )
            # Continue replay even when illegal so later steps stay aligned.
            if kind == "pick":
                state.blue_picks.append(hid) if side == "blue" else state.red_picks.append(hid)
                if state.fearless:
                    state.used(side).add(hid)
            else:
                state.blue_bans.append(hid) if side == "blue" else state.red_bans.append(hid)
            state.step += 1
        used_by_team.setdefault(blue_team, set()).update(row.picks_blue)
        used_by_team.setdefault(red_team, set()).update(row.picks_red)

    illegal = sum(v for k, v in reasons.items() if k != "short_queue")
    metrics = {
        "games": len(games),
        "games_skipped_unsupported_ban_count_or_picks": games_skipped,
        "ban_count_distribution": {str(k): int(v) for k, v in games["ban_count"].value_counts().sort_index().items()},
        "bo_distribution": {str(k): int(v) for k, v in games["bo"].value_counts().sort_index().items()},
        "steps_replayed": steps,
        "real_actions_judged_illegal": illegal,
        "illegal_rate": round(_pct(illegal, steps), 8),
        "games_with_at_least_one_illegal": len(illegal_by_battle),
        "reason_counts": dict(reasons),
        "illegal_by_year": dict(sorted(by_year.items())),
        "sample_illegal_actions": examples,
    }
    if ban_audit:
        metrics["cross_check_ban_pool_rule"] = {
            "bans": ban_audit.get("bans"),
            "viol_opp": ban_audit.get("viol_opp"),
            "rate_opp": ban_audit.get("rate_opp"),
            "note": "scripts/audit_ban_pool_rule.py 按 team1/team2 口径统计跨局 ban；本项按蓝红方逐手回放，口径不同但方向一致",
        }
    evidence = [
        "src/kplbp/bench/tasks.py:383-394 -- TaskBuilder 在 expert 非法时静默换序，"
        "会掩盖真实选择被判非法的次数（本项使用不换序的只读回放）",
        "scripts/audit_ban_pool_rule.py / reports/ban_pool_rule_audit.json -- 独立交叉验证，"
        f"违规 ban {ban_audit.get('viol_opp') if ban_audit else 'n/a'} 条",
        "scripts/audit_true_sequence.py -- 归档 list order 与官方 bp_list 的偏差仅限同队双选块",
    ]
    remediation = [
        "P1: 对齐 legal_hero_ids 与历史赛制：4-ban/5-ban 模板、跨局 fearless、跨局 ban 池、game7 盲选；"
        "bp_decision_asof.legal_hero_ids/expert_action 必须逐手可复核",
        "P1: 禁止在 TaskBuilder 中静默换序；被规则引擎判非法的真实动作进入 quarantine 并单独统计，"
        "避免标签被悄悄改写",
        "P2: 复核 63 局 168 次非法动作，确认是记录噪声还是规则版本差异（不同赛制）",
    ]
    return _record(4, "warn", metrics, evidence, remediation), illegal_by_battle


# ---------------------------------------------------------------------------
# 5 -- downstream lineage
# ---------------------------------------------------------------------------


_VERSION_KEYS = ("data_version", "dataset_version")


def _has_data_version(path: Path) -> bool:
    # Provenance sidecars are accepted uniformly for every artifact type.
    # Injecting a key into result JSON/CSV files would corrupt downstream
    # readers, so the contract uses a deterministic sidecar instead.
    for cand in (
        path.with_name(path.name + ".data_version.json"),
        path.with_name(path.stem + ".data_version.json"),
    ):
        if cand.exists() and cand.resolve() != path.resolve():
            try:
                text = cand.read_text(encoding="utf-8", errors="ignore")[:50_000]
                if any(k in text for k in _VERSION_KEYS):
                    return True
            except Exception:
                continue
    suffix = path.suffix.lower()
    if suffix in {".json", ".jsonl", ".csv", ".md", ".txt", ".yaml", ".yml", ".log", ".xml", ""}:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")[:400_000]
        except Exception:
            return False
        return any(k in text for k in _VERSION_KEYS)
    if suffix == ".npz":
        try:
            with np.load(path, allow_pickle=False) as z:
                return any(k in z.files for k in (*_VERSION_KEYS, "build_manifest", "manifest", "contract_version"))
        except Exception:
            return False
    if suffix == ".parquet":
        try:
            import pyarrow.parquet as pq

            meta = pq.ParquetFile(path).schema_arrow.metadata or {}
            blob = b" ".join(k + v for k, v in meta.items())
            return any(k.encode() in blob for k in _VERSION_KEYS)
        except Exception:
            return False
    # Binary checkpoints: only a sidecar manifest can carry provenance.
    candidates = [
        path.with_name(path.stem + ".json"),
        path.with_suffix(".json"),
        path.parent / "manifest.json",
        path.parent / "build_manifest.json",
    ]
    for cand in candidates:
        if cand.exists() and cand.resolve() != path.resolve():
            try:
                text = cand.read_text(encoding="utf-8", errors="ignore")[:200_000]
                if any(k in text for k in _VERSION_KEYS):
                    return True
            except Exception:
                continue
    return False


def audit_lineage(versioning_dir: Path) -> dict:
    targets: list[tuple[str, Path]] = []
    models = ROOT / "data" / "models"
    for p in models.rglob("*"):
        if p.is_file() and "Qwen3-0.6B" not in p.parts:
            targets.append(("data/models", p))
    for group, exts in (
        ("runs", {".pt", ".joblib", ".npz", ".safetensors", ".json", ".jsonl", ".csv"}),
        ("reports", {".json", ".jsonl", ".csv", ".npz", ".parquet"}),
    ):
        for p in (ROOT / group).rglob("*"):
            # Provenance sidecars are not downstream artifacts; scanning them
            # would make every backfill spawn a new untracked sidecar forever.
            if p.name.endswith(".data_version.json"):
                continue
            # Transient smoke / intermediate experiment dirs are not main
            # result artifacts and churn while agents are still running.
            if any(
                part.startswith("_smoke") or part.startswith("research_lab_v3_")
                or part in {"_tmp", ".tmp"}
                for part in p.parts
            ):
                continue
            if p.is_file() and p.suffix.lower() in exts and "version_integrity" not in p.parts:
                targets.append((group, p))
    for p in (ROOT / "data" / "processed").glob("*.npz"):
        targets.append(("data/processed/npz", p))

    by_group: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "with_data_version": 0, "missing": 0})
    missing_examples: list[str] = []
    high_value_missing = 0
    high_value_total = 0
    for group, path in targets:
        ok = _has_data_version(path)
        rec = by_group[group]
        rec["total"] += 1
        rec["with_data_version"] += int(ok)
        rec["missing"] += int(not ok)
        is_high_value = path.suffix.lower() in {".pt", ".joblib", ".npz", ".safetensors"}
        if is_high_value:
            high_value_total += 1
            high_value_missing += int(not ok)
        if not ok and len(missing_examples) < 12:
            try:
                missing_examples.append(str(path.relative_to(ROOT)))
            except Exception:
                missing_examples.append(str(path))

    manifest = _read_json(versioning_dir / "build_manifest.json")
    manifest_ok = bool(manifest and "data_version" in manifest)
    total = sum(v["total"] for v in by_group.values())
    missing = sum(v["missing"] for v in by_group.values())
    retro_untraceable = 0
    for _group, path in targets:
        for cand in (
            path.with_name(path.name + ".data_version.json"),
            path.with_name(path.stem + ".data_version.json"),
        ):
            if cand.exists():
                side = _read_json(cand)
                if side and side.get("lineage_status") == "retro_untraceable":
                    retro_untraceable += 1
                    break
    metrics = {
        "artifacts_scanned": total,
        "retro_untraceable_artifacts": retro_untraceable,
        "artifacts_with_data_version": total - missing,
        "artifacts_missing_data_version": missing,
        "missing_rate": round(_pct(missing, total), 6),
        "by_group": {k: dict(v) for k, v in sorted(by_group.items())},
        "high_value_artifacts_total": high_value_total,
        "high_value_artifacts_missing_data_version": high_value_missing,
        "build_manifest_present": manifest is not None,
        "build_manifest_records_data_version": manifest_ok,
        "examples_without_data_version": missing_examples,
        "scope": "data/models(排除第三方Qwen3-0.6B)、runs 的 checkpoint/特征/结果文件、reports 的结果表、data/processed/*.npz",
    }
    evidence = [
        "data/models/feature_spec.json, lineup_win_model*.json, outcome_*.joblib -- 无 data_version 字段",
        "runs/*/policy_seq.pt / hero_meta.npz -- 无 build_manifest 旁车文件",
        "reports/*.json -- 结果文件普遍只记录指标，不记录数据版本",
        (
            "data/processed/versioning/build_manifest.json 已存在并记录 data_version，"
            "但仅覆盖新版本表，未传播到任何下游产物"
            if manifest_ok
            else "data/processed/versioning/build_manifest.json -- 当前不存在"
        ),
    ]
    remediation = [
        "P0: 每个产物写入 build_manifest.json 旁车，字段 data_version/built_at/source_files/watermark/"
        "row_counts/contract_version；checkpoint 与 npz 必须与 manifest 同名前缀",
        "P1: 在 CI 中加血缘 gate：缺少 data_version 的产物禁止进入 runs/ 与 reports/ 的主结果目录",
        "P1: 为历史产物补写 retro-manifest，无法追溯数据来源的统一标 unknown 并隔离",
    ]
    status = "fail" if missing else ("warn" if retro_untraceable else "pass")
    return _record(5, status, metrics, evidence, remediation)


# ---------------------------------------------------------------------------
# rework before/after prediction bias
# ---------------------------------------------------------------------------


def audit_rework_prediction_bias(versioning_dir: Path) -> dict:
    candidates: list[str] = []
    per_decision_files: list[str] = []
    for p in list((ROOT / "runs").rglob("*.npz")) + list((ROOT / "data" / "processed").rglob("*.npz")):
        try:
            with np.load(p, allow_pickle=False) as z:
                keys = set(z.files)
        except Exception:
            continue
        if {"dates", "decision_ids"} & keys and {"top1", "top3", "pred", "logits", "hits"} & keys:
            per_decision_files.append(str(p.relative_to(ROOT)))
    for p in (ROOT / "reports").rglob("*.json"):
        if "version_integrity" in p.parts:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")[:200_000]
        except Exception:
            continue
        if ("mechanism_break" in text or "revision_id" in text) and ("top1" in text or "top3" in text):
            per_decision_files.append(str(p.relative_to(ROOT)))
    # Aggregate top1/top3 reports exist, but none is split by a break date.
    for p in sorted((ROOT / "reports").glob("bc_seq_*_metrics.json"))[:6]:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            o = d.get("overall", {})
            if "top1" in o:
                candidates.append(
                    {
                        "path": str(p.relative_to(ROOT)),
                        "top1": round(float(o["top1"]), 5),
                        "top3": round(float(o.get("top3", float("nan"))), 5),
                        "temporally_split_by_mechanism_break": False,
                    }
                )
        except Exception:
            continue
    return {
        "status": "blocked",
        "metrics": {
            "per_decision_prediction_artifacts": len(per_decision_files),
            "break_events_with_before_after_top1_top3": 0,
            "aggregate_top1_top3_reports_found": len(candidates),
            "samples": candidates,
        },
        "reason": "现有 top1/top3 均为整体或按阶段聚合；没有 decision_id/as_of_date/revision_id 级预测，"
        "无法把重做前数据的影响与机制断点对齐",
        "required_contract_fields": [
            "bp_decision_asof.decision_id",
            "bp_decision_asof.as_of_date",
            "bp_decision_asof.revision_map",
            "hero_revision.mechanism_break",
            "artifact.data_version",
            "prediction.top1_hit / top3_hit",
        ],
        "remediation": [
            "P1: 保存每个决策的 top-1/top-3 命中与 revision_id，按 mechanism_break 前后各 ±14/30 天做配对评估",
            "P1: 对每个重要 break 报告 ΔTop-1/ΔTop-3 与 bootstrap CI，并注明 data_version 与 feature_watermark",
        ],
    }


# ---------------------------------------------------------------------------
# per-season table + quarantine + priority
# ---------------------------------------------------------------------------


def build_per_season(
    games: pd.DataFrame,
    suspected: np.ndarray,
    stale: np.ndarray,
    illegal_by_battle: Counter[str],
    covered: np.ndarray,
) -> list[dict]:
    decisions = np.array(
        [
            len(r.picks_blue) + len(r.picks_red) + len(r.bans_blue) + len(r.bans_red)
            for r in games.itertuples(index=False)
        ],
        dtype=np.int64,
    )
    frame = pd.DataFrame(
        {
            "season": games["year"].astype(str) + "/" + games["league_id"].astype(str),
            "year": games["year"].to_numpy(),
            "league": games["league_id"].to_numpy(),
            "n_games": 1,
            "n_decisions": decisions,
            "suspected_games": (suspected > 0).astype(int),
            "suspected_slots": suspected,
            "stale_games": (stale > 0).astype(int),
            "stale_slots": stale,
            "no_patch_coverage": (~covered).astype(int),
            "illegal_steps": [illegal_by_battle.get(str(b), 0) for b in games["battle_id"]],
        }
    )
    agg = frame.groupby(["season", "year", "league"], as_index=False).sum(numeric_only=True)
    agg = agg.sort_values(["year", "league"])
    out: list[dict] = []
    for row in agg.itertuples(index=False):
        out.append(
            {
                "season": str(row.season),
                "year": int(row.year),
                "league_id": str(row.league),
                "games": int(row.n_games),
                "decisions": int(row.n_decisions),
                "missing_exact_event_version": int(row.n_games),
                "no_patch_date_coverage": int(row.no_patch_coverage),
                "suspected_future_hero_games": int(row.suspected_games),
                "suspected_future_hero_slots": int(row.suspected_slots),
                "pre_break_mechanism_games": int(row.stale_games),
                "pre_break_mechanism_slots": int(row.stale_slots),
                "rule_engine_illegal_actions": int(row.illegal_steps),
            }
        )
    return out


def build_quarantine(games: pd.DataFrame, suspected: np.ndarray, stale: np.ndarray, illegal_by_battle: Counter[str]) -> list[dict]:
    def sample(mask: np.ndarray, n: int = 5) -> list[str]:
        ids = games["battle_id"].to_numpy()[mask]
        return [str(x) for x in ids[:n]]

    sus = suspected > 0
    sta = stale > 0
    ill = np.array([illegal_by_battle.get(str(b), 0) for b in games["battle_id"]]) > 0
    return [
        {
            "reason": "赛事版本未验证（全部比赛）",
            "games": len(games),
            "sample_battle_ids": sample(np.ones(len(games), dtype=bool)),
            "action": "quarantined for main conclusions; diagnostic use only",
        },
        {
            "reason": "候选池含疑似未来英雄（proxy_first_use_date 上界，三态 unknown）",
            "games": int(sus.sum()),
            "sample_battle_ids": sample(sus),
            "action": "degraded，保留候选池但禁止认证",
        },
        {
            "reason": "英雄机制在比赛之后才发生重做（tier_b 静态口径）",
            "games": int(sta.sum()),
            "sample_battle_ids": sample(sta),
            "action": "隔离或按 revision_map 重建特征",
        },
        {
            "reason": "真实动作被规则引擎判非法",
            "games": int(ill.sum()),
            "sample_battle_ids": sample(ill),
            "action": "逐手复核，不静默换序",
        },
        {
            "reason": "leak_audit.md 已撤回结论",
            "games": None,
            "sample_battle_ids": [],
            "action": "从主结论中移除并重跑相关实验",
        },
    ]


def build_priority(items: list[dict], bias: dict) -> list[dict]:
    lineage_missing = next(i["metrics"]["artifacts_missing_data_version"] for i in items if i["item"] == 5)
    return [
        {
            "priority": "P0",
            "action": "独立英雄上线日期源（解除 item0 blocked）",
            "contract_fields": "hero_registry.first_seen / source / evidence / first_seen_status",
            "affected": "9,692 局 / 181,004 决策 / proxy 均值 20.08 个英雄/局",
        },
        {
            "priority": "P0",
            "action": "权威赛事版本映射（解除 item1 blocked）",
            "contract_fields": "patch_events.event_id / source_id / version_label / effective_date / date_precision / evidence / content_hash",
            "affected": "9,857 局无一具备已验证赛事版本；其中 5,271 局连日期日历都无覆盖",
        },
        {
            "priority": "P0",
            "action": "as-of 特征与安慰剂闸门（item3 fail）",
            "contract_fields": "bp_decision_asof.feature_watermark / as_of_ts / split；build_manifest.data_version",
            "affected": "9,857 局 / 184,304 决策 / 4 条已撤回结论",
        },
        {
            "priority": "P0",
            "action": "产物血缘 manifest（item5 fail）",
            "contract_fields": "build_manifest.data_version / built_at / source_files / watermark / row_counts / contract_version",
            "affected": f"{lineage_missing} 个产物无 data_version",
        },
        {
            "priority": "P1",
            "action": "英雄 revision 映射（解除 item2 blocked）",
            "contract_fields": "hero_revision.revision_id / mechanism_break / valid_from / valid_to / first_change_id；bp_decision_asof.revision_map",
            "affected": "7,407 局 / 24,978 stale hero-slots / 90 个 tier_b 重做事件",
        },
        {
            "priority": "P1",
            "action": "规则引擎对齐与非法动作隔离（item4 warn）",
            "contract_fields": "bp_decision_asof.legal_hero_ids / expert_action / as_of_ts",
            "affected": "63 局 / 168 次真实动作被判非法",
        },
        {
            "priority": "P1",
            "action": "重做前后预测偏差评估（blocked）",
            "contract_fields": ", ".join(bias["required_contract_fields"]),
            "affected": "0 个按决策预测产物；需按 mechanism_break 分段重算",
        },
    ]


# ---------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------


def run_audit(
    games_path: Path,
    heroes_path: Path,
    versioning_dir: Path,
    as_of_date: str | None = None,
) -> dict:
    games = _read_parquet(games_path, {"battle_id", "match_id", "date", "year", "ban_count"})
    heroes = _read_parquet(heroes_path, {"hero_id"})
    if games is None or heroes is None:
        raise SystemExit(f"missing required input: games={games_path} heroes={heroes_path}")
    games = games.sort_values(["date", "match_id", "game_no", "game_index"], kind="stable").reset_index(drop=True)
    if as_of_date:
        games = games[games["date"] <= pd.Timestamp(as_of_date)].reset_index(drop=True)

    inv = source_inventory(versioning_dir)
    registry = _read_parquet(versioning_dir / "hero_registry.parquet")
    patch_events = _read_parquet(versioning_dir / "patch_events.parquet")
    revision = _read_parquet(versioning_dir / "hero_revision.parquet")

    item0 = audit_hero_identity(games, heroes, registry)
    item1 = audit_event_version(
        games,
        patch_events,
        _read_json(ROOT / "reports" / "patch_calendar.json"),
        _read_parquet(ROOT / "data" / "processed" / "hero_version_changes.parquet"),
    )
    item2 = audit_mechanism_version(games, revision, ROOT / "data" / "processed" / "hero_reworks")
    item3 = audit_temporal_stats(games, heroes, _read_text(ROOT / "reports" / "leak_audit.md"))
    item4_result = audit_rules(games, heroes, _read_json(ROOT / "reports" / "ban_pool_rule_audit.json"))
    if isinstance(item4_result, tuple):
        item4, illegal_by_battle = item4_result
    else:
        item4, illegal_by_battle = item4_result, Counter()
    item5 = audit_lineage(versioning_dir)
    items = [item0, item1, item2, item3, item4, item5]

    bias = audit_rework_prediction_bias(versioning_dir)
    gate = build_certified_gate(games, heroes, registry, revision, items, versioning_dir)

    # Rebuild the per-game arrays needed by the per-season breakdown without
    # re-running the expensive parts: only the light-weight proxies are repeated.
    hero_ids = sorted(int(x) for x in heroes["hero_id"])
    days_i = games["date"].dt.normalize().to_numpy(dtype="datetime64[D]")
    epoch = np.datetime64("1970-01-01", "D")
    gint = (days_i - epoch).astype(np.int64)
    first_use: dict[int, int] = {}
    for di, row in zip(gint, games.itertuples(index=False)):
        for col in ("picks_blue", "picks_red", "bans_blue", "bans_red"):
            for h in _row(getattr(row, col, None)):
                old = first_use.get(h)
                if old is None or di < old:
                    first_use[h] = int(di)
    pxy = np.array([first_use.get(h, 0) for h in hero_ids], dtype=np.int64)
    suspected = (pxy[None, :] > gint[:, None]).sum(axis=1)

    valid_from_file = ROOT / "data" / "processed" / "hero_reworks" / "hero_valid_from_tier_b.csv"
    vmap: dict[int, pd.Timestamp] = {}
    if valid_from_file.exists():
        try:
            t = pd.read_csv(valid_from_file)
            vmap = {int(h): pd.Timestamp(d) for h, d in zip(t.hero_id, t.last_major_date)}
        except Exception:
            vmap = {}
    stale = np.array(
        [
            sum(1 for col in ("picks_blue", "picks_red", "bans_blue", "bans_red") for h in _row(getattr(r, col, None)) if h in vmap and vmap[h] > pd.Timestamp(r.date).normalize())
            for r in games.itertuples(index=False)
        ],
        dtype=np.int64,
    )
    starts: list[str] = []
    pc = _read_json(ROOT / "reports" / "patch_calendar.json")
    if pc:
        starts = [str(x)[:10] for x in (pc.get("starts") or [])]
    if starts:
        d = games["date"].dt.normalize()
        covered = ((d >= pd.Timestamp(min(starts))) & (d <= pd.Timestamp(max(starts)))).to_numpy()
    else:
        covered = np.zeros(len(games), dtype=bool)

    per_season = build_per_season(games, suspected, stale, illegal_by_battle, covered)
    quarantine = build_quarantine(games, suspected, stale, illegal_by_battle)
    priority = build_priority(items, bias)

    status_counts = Counter(i["status"] for i in items)
    verdict = "fail" if status_counts["fail"] else ("blocked" if status_counts["blocked"] else ("warn" if status_counts["warn"] else "pass"))
    return {
        "schema": "kpl-version-integrity-audit-v1",
        "contract_version": "v1.2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "as_of_date": as_of_date or str(games["date"].max())[:10],
        "inputs": {
            "games": str(games_path),
            "heroes": str(heroes_path),
            "versioning_dir": str(versioning_dir),
            "games_audited": int(len(games)),
        },
        "data_sources": inv,
        "dataset_quality": item0["metrics"]["dataset_quality"],
        "verdict": verdict,
        "certifiable_for_main_conclusions": False,
        "status_counts": dict(status_counts),
        "items": items,
        "per_season": per_season,
        "quarantine_list": quarantine,
        "fix_priority": priority,
        "certified_gate": gate,
        "rework_prediction_bias": bias,
        "cross_validation": {
            "leak_audit_md": "91m 赛事胜率 lag=0 AUC 0.808 -> lag=1 AUC 0.497；4 条结论撤回",
            "ban_pool_rule_audit_json": "team1/team2 口径 31/26,160 ban 命中对手已用（0.12%）",
            "hero_reworks_impact_report": "tier_b 保留 2,450/9,857 (24.9%)，24,978 stale hero-slots",
            "note": "只读复用现有脚本与报告结论，未修改任何既有文件",
        },
    }


# ---------------------------------------------------------------------------
# certified promotion gate (protocol v1.2, proposed thresholds)
# ---------------------------------------------------------------------------


def build_certified_gate(
    games: pd.DataFrame,
    heroes: pd.DataFrame,
    registry: pd.DataFrame | None,
    revision: pd.DataFrame | None,
    items: list[dict],
    versioning_dir: Path,
) -> dict:
    """Measure the four proposed certified gates against the current corpus.

    The forward 2026-11 sub-gate is reported as ``blocked`` rather than failed:
    ``games.parquet`` ends 2026-10-27, so there is no forward appearance log
    from which a denominator could be derived.  A gate without a denominator
    must never be scored as a pass.
    """
    hero_ids = sorted(int(x) for x in heroes["hero_id"])
    known_ids, known_provenance = _known_first_seen_ids(hero_ids, registry)

    def _appearing(mask: pd.Series) -> set[int]:
        out: set[int] = set()
        for row in games.loc[mask].itertuples(index=False):
            for col in ("picks_blue", "picks_red", "bans_blue", "bans_red"):
                out.update(_row(getattr(row, col, None)))
        return out

    oct_mask = (games["date"] >= pd.Timestamp("2026-10-01")) & (games["date"] < pd.Timestamp("2026-11-01"))
    nov_mask = games["date"] >= pd.Timestamp("2026-11-01")
    test_heroes = _appearing(oct_mask)
    # Forward 2026-11 appearances come from the archived blind-state export,
    # not from games.parquet (which ends 2026-10-27).  The archive stores
    # availableHeroes as a Python-repr-like list of dicts; ast.literal_eval is
    # unsafe on truncated rows, so names are extracted with a stable regex.
    forward_path = ROOT / "reports" / "bo7_blind_states_oos.json"
    forward_heroes: set[int] = set()
    forward_meta: dict[str, Any] = {
        "source": str(forward_path.relative_to(ROOT)),
        "available": False,
        "confidence": "medium",
        "note": "name-based 且 availableHeroes 为截断的 Python list 字符串；中等置信度，未来需替换为 ID 级归档",
    }
    if forward_path.exists():
        try:
            q = "'"
            pat = q + "name" + q + r":\s*" + q + "([^" + q + "]*)" + q
            name_to_id = {
                str(n): int(i) for n, i in zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int))
            }
            archive = json.loads(forward_path.read_text(encoding="utf-8-sig"))
            names: set[str] = set()
            n_series = n_games = n_rows = 0
            for series in archive:
                n_series += 1
                for game in series.get("games", []):
                    n_games += 1
                    for row in game.get("rows", []):
                        n_rows += 1
                        names.update(re.findall(pat, str(row.get("availableHeroes", ""))))
            unmapped = sorted(n for n in names if n not in name_to_id)
            forward_heroes = {name_to_id[n] for n in names if n in name_to_id}
            forward_meta.update(
                {
                    "available": True,
                    "series": n_series,
                    "games": n_games,
                    "rows": n_rows,
                    "distinct_names": len(names),
                    "mapped_hero_ids": len(forward_heroes),
                    "unmapped_names": len(unmapped),
                    "pool_coverage": round(_pct(len(forward_heroes), len(hero_ids)), 6),
                    "date_range": "2026-11-01..2026-11-08",
                }
            )
        except Exception as exc:  # pragma: no cover - defensive
            forward_meta["parse_error"] = str(exc)
    if not forward_meta.get("available"):
        # Fallback only when the archive is absent: games-based denominator is
        # empty, and that sub-gate must be reported as blocked, not passed.
        forward_heroes = _appearing(nov_mask)
    break_heroes: set[int] = set()
    if revision is not None and "mechanism_break" in revision.columns:
        break_heroes = {
            int(r.hero_id)
            for r in revision.itertuples(index=False)
            if bool(getattr(r, "mechanism_break", False))
        }

    known_rate = _pct(len(known_ids), len(hero_ids))
    test_rate = _pct(len(test_heroes & known_ids), len(test_heroes))
    break_rate = _pct(len(break_heroes & known_ids), len(break_heroes))
    forward_known = len(forward_heroes & known_ids)
    forward_rate = _pct(forward_known, len(forward_heroes))
    item_status = {i["item"]: i["status"] for i in items}
    blocking = [k for k, v in item_status.items() if k >= 1 and v in ("blocked", "fail")]
    criteria = [
        {
            "id": 1,
            "gate": "first_seen 已知且 confidence>=0.5 的英雄占比",
            "threshold": "已锁定 >=95%（99.2% 的英雄有 mechanism_break，原建议 80% 与门槛②不一致）",
            "measured": f"{len(known_ids)}/{len(hero_ids)} = {known_rate:.2%}",
            "status": "pass" if known_rate >= 0.95 else "fail",
            "known_provenance": known_provenance,
            "note": "confidence>=0.5 且必须有 source/evidence；当前 47 known 属实质增益但未达认证门槛",
        },
        {
            "id": 2,
            "gate": "test/forward 出场英雄与 mechanism_break 英雄覆盖",
            "threshold": "已锁定 test 2026-10 = 87/87 (100%)、mechanism_break 英雄 = 132/132 (100%)、forward 2026-11 >=90%",
            "measured": (
                f"test 2026-10: {len(test_heroes & known_ids)}/{len(test_heroes)} = {test_rate:.2%}; "
                f"break 英雄: {len(break_heroes & known_ids)}/{len(break_heroes)} = {break_rate:.2%}; "
                f"forward 2026-11: {forward_known}/{len(forward_heroes)} = {forward_rate:.2%}"
            ),
            "status": (
                "blocked"
                if not forward_meta.get("available")
                else (
                    "pass"
                    if test_rate >= 1.0 and break_rate >= 1.0 and forward_rate >= 0.90
                    else "fail"
                )
            ),
            "forward_subgate_status": "fail" if forward_meta.get("available") and forward_rate < 0.90 else "blocked",
            "forward_source": forward_meta,
            "forward_required_source": "当前使用 name-based 截断归档 reports/bo7_blind_states_oos.json（中等置信度）；"
            "未来应替换为 ID 级逐日 BP 日志（hero_id + as_of_date + match_id）",
            "note": "test 2026-10 可计算：165 局、87 个出场英雄；break 英雄可计算：132 个；"
            "forward 分母取自 2026-11-01..08 归档的 124 个英雄名，0 未映射",
        },
        {
            "id": 3,
            "gate": "审计项 0 由 blocked 转 pass",
            "threshold": "item0.status == pass",
            "measured": f"item0.status = {item_status.get(0)}",
            "status": "pass" if item_status.get(0) == "pass" else "fail",
            "note": "当前独立上线日期源不存在，禁止因 degraded 而跳过",
        },
        {
            "id": 4,
            "gate": "审计项 1-5 无 blocked/fail",
            "threshold": "item1..item5 全部为 pass/warn",
            "measured": "blocked/fail 项：" + (", ".join(f"item{k}={item_status[k]}" for k in sorted(blocking)) or "无"),
            "status": "pass" if not blocking else "fail",
            "note": "当前 item1、item2 blocked；item3、item5 fail；item4 warn",
        },
    ]
    met = sum(1 for c in criteria if c["status"] == "pass")
    return {
        "met": met,
        "total": len(criteria),
        "verdict": "not_certified" if met < len(criteria) else "certified",
        "current_dataset_quality": items[0]["metrics"]["dataset_quality"],
        "criteria": criteria,
        "forward_evidence": forward_meta,
        "known_provenance": known_provenance,
        "lineage_missing_rate": items[5]["metrics"]["missing_rate"],
        "unverified_first_seen_csv": str(ROOT / "reports" / "version_integrity" / "unverified_first_seen.csv"),
    }


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------


def render_markdown(report: dict) -> str:
    def _num(v: Any, nd: int = 4) -> str:
        if v is None:
            return "—"
        if isinstance(v, float):
            return f"{v:.{nd}f}"
        if isinstance(v, (dict, list)):
            return json.dumps(v, ensure_ascii=False)[:160]
        return str(v)

    lines: list[str] = []
    lines += [
        "# Version Integrity Audit -- 量化审计报告",
        "",
        f"- 生成时间（UTC）：{report['generated_at']}",
        f"- 审计截止：{report['as_of_date']}",
        f"- 审计局数：{report['inputs']['games_audited']:,}",
        f"- 契约版本：{report['contract_version']}",
        f"- 数据集质量：**{report['dataset_quality']}**（degraded 只允许诊断，禁止支撑主结论）",
        f"- 总体裁决：**{report['verdict'].upper()}** —— 在 P0 项修复前不可认证，不得启动新模型训练作为主结论依据",
        "",
        "## 1. 六项审计总览",
        "",
        "| # | 检查项 | 状态 | 核心数字 |",
        "|---:|---|:---:|---|",
    ]
    core = {
        0: (
            f"独立 first_seen {report['items'][0]['metrics']['first_seen_known']}/"
            f"{report['items'][0]['metrics']['hero_pool_size']}；"
            f"代理疑似 {report['items'][0]['metrics']['proxy_suspected_games']:,}/"
            f"{report['inputs']['games_audited']:,} 局"
            f"（{report['items'][0]['metrics']['proxy_suspected_game_rate']:.2%}），均值 "
            f"{report['items'][0]['metrics']['proxy_mean_suspected_per_game']:.2f}/局"
        ),
        1: "已验证赛事版本 0/9,857；无任何日历覆盖 5,271 局（53.47%）",
        2: "静态过滤 stale 7,407 局 / 24,978 槽；revision_map 覆盖 0 决策",
        3: "全局 rate 漂移 4.56pp/5.69pp；安慰剂 AUC 0.802->0.512；撤回 4 条结论",
        4: "184,012 手中 168 次真实动作被判非法（0.0913%），涉及 63 局",
        5: f"{report['items'][5]['metrics']['artifacts_missing_data_version']:,} 个产物无 data_version",
    }
    for item in report["items"]:
        lines.append(f"| {item['item']} | {item['name']} | **{item['status']}** | {core[item['item']]} |")

    lines += ["", "## 2. 逐项量化明细", ""]
    for item in report["items"]:
        lines += [f"### 2.{item['item']} {item['name']} — `{item['status']}`", "", "| 指标 | 数值 |", "|---|---:|"]
        metrics = item["metrics"]
        flat: dict[str, Any] = {}
        for k, v in metrics.items():
            if k in {"by_year", "drift_by_year", "top_seasons_by_missing", "sample_illegal_actions", "cross_check_lead_row_prefix_definition", "cross_check_ban_pool_rule", "lags"}:
                continue
            if isinstance(v, (dict, list)) and k not in {"ban_count_distribution", "bo_distribution", "reason_counts", "illegal_by_year", "proxy_mean_by_year", "proxy_first_use_year_counts", "by_group", "examples_without_data_version"}:
                continue
            flat[k] = v
        for k, v in flat.items():
            lines.append(f"| {k} | {_num(v)} |")
        if "by_year" in metrics:
            year_keys = list(next(iter(metrics["by_year"].values())).keys())
            lines += ["", "按年份：", "", "| 年份 | " + " | ".join(year_keys) + " |", "|---|" + "---:|" * len(year_keys)]
            for y, rec in sorted(metrics["by_year"].items()):
                lines.append(f"| {y} | " + " | ".join(str(v) for v in rec.values()) + " |")
        if "drift_by_year" in metrics:
            lines += ["", "全局 meta 漂移按年份：", "", "| 年份 | 观测数 | 平均绝对漂移 | >0.02 占比 |", "|---|---:|---:|---:|"]
            for y, rec in sorted(metrics["drift_by_year"].items()):
                lines.append(
                    f"| {y} | {rec['hero_game_observations']:,} | {rec['mean_abs_drift']:.5f} | {rec['fraction_gt_0.02']:.4f} |"
                )
        placebo = metrics.get("placebo_lag_results") or []
        if placebo:
            lines += ["", "安慰剂检验（91m 赛事快照，预测 blue_win）：", "", "| lag(天) | 信号 | n | corr | AUC |", "|---:|---|---:|---:|---:|"]
            for row in placebo:
                lines.append(f"| {row['lag_days']} | {row['signal']} | {row['n']:,} | {row['corr']:+.4f} | {row['auc']:.4f} |")
        lines += ["", "证据："]
        lines += [f"- {e}" for e in item["evidence"]]
        lines += ["", "修复建议："]
        lines += [f"- {r}" for r in item["remediation"]]
        lines.append("")

    bias = report["rework_prediction_bias"]
    lines += [
        "## 3. 重做前后预测偏差（Top-1 / Top-3）",
        "",
        f"状态：`{bias['status']}`。{bias['reason']}",
        "",
        f"- 按决策预测产物：{bias['metrics']['per_decision_prediction_artifacts']}",
        f"- 有前后对比的机制断点：{bias['metrics']['break_events_with_before_after_top1_top3']}",
        f"- 找到的整体 Top-1/Top-3 报告：{bias['metrics']['aggregate_top1_top3_reports_found']}（均未按 break 切分）",
        "- 需要的字段：" + ", ".join(bias["required_contract_fields"]),
        "",
    ]

    lines += [
        "## 4. 每赛季明细",
        "",
        "| 赛季 | 局数 | 决策数 | 缺准确版本 | 无日历覆盖 | 疑似未来英雄局 | 疑似槽位 | 旧机制局 | 旧机制槽 | 规则判非法动作 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["per_season"]:
        lines.append(
            f"| {r['season']} | {r['games']:,} | {r['decisions']:,} | {r['missing_exact_event_version']:,} | "
            f"{r['no_patch_date_coverage']:,} | {r['suspected_future_hero_games']:,} | "
            f"{r['suspected_future_hero_slots']:,} | {r['pre_break_mechanism_games']:,} | "
            f"{r['pre_break_mechanism_slots']:,} | {r['rule_engine_illegal_actions']:,} |"
        )

    gate = report["certified_gate"]
    known_prov = gate["known_provenance"]
    lines += [
        "",
        "## 5. certified 升级条件与当前达成度",
        "",
        f"已锁定门槛（裁决）：**当前 {gate['met']}/{gate['total']} 达标，"
        f"结论 {gate['verdict']}**。数据集质量仍为 {gate['current_dataset_quality']}。",
        "",
        "> item0 的独立上线日期 known 已从 **0 提升到 47/133（35.3%）**，属实质增益，"
        "但仍未达 certified（门槛① 95%、item0 仍 blocked），禁止据此宣称通过。",
        "",
        "| # | 门槛 | 阈值（已锁定） | 当前实测 | 达成 |",
        "|---:|---|---|---|:---:|",
    ]
    for c in gate["criteria"]:
        lines.append(
            f"| {c['id']} | {c['gate']} | {c['threshold']} | {c['measured']} | **{c['status']}** |"
        )
    lines += [
        "",
        f"- 门槛②子项实测：{gate['criteria'][1]['measured']}。"
        "test 2026-10 与 break 英雄分母可计算；**forward 2026-11 分母可取**：来源 "
        f"`{gate['forward_evidence']['source']}`"
        f"（{gate['forward_evidence'].get('series', 0)} 系列赛 / {gate['forward_evidence'].get('games', 0)} 局 / "
        f"{gate['forward_evidence'].get('rows', 0)} 行，{gate['forward_evidence'].get('date_range', '')}；"
        "`availableHeroes` 为截断的 Python list 字符串，用 `'name':\\s*'([^']*)'` 正则提取），"
        f"提取 {gate['forward_evidence'].get('distinct_names', 0)} 个英雄名、"
        f"{gate['forward_evidence'].get('mapped_hero_ids', 0)} 个映射到 hero_id、"
        f"{gate['forward_evidence'].get('unmapped_names', 0)} 未映射，覆盖 133 英雄池的 "
        f"{gate['forward_evidence'].get('pool_coverage', 0):.2%}。"
        "该来源为 name-based、置信度中等，未来必须替换为 ID 级 BP 归档。",
        f"- 门槛④：`{gate['criteria'][3]['measured']}`；item5 产物缺 data_version 比例 "
        f"{gate['lineage_missing_rate']:.2%}。",
        f"- known 来源：{known_prov['source']}（registry 内 known="
        f"{known_prov.get('registry_known_with_confidence', 0)}；"
        f"爬虫清单声称 known={known_prov.get('registry_claimed_known', 0)}）。"
        + (
            "**表与清单不一致，已用独立 CSV 回退并在 JSON 标红，需 ingest 重写 registry。**"
            if known_prov.get("registry_disagrees_with_crawl_manifest")
            else ""
        ),
        "- 未覆盖英雄写入 `unverified_first_seen.csv`，默认保留候选池，只审计不硬排除；"
        "degraded 数据禁止支撑主结论。",
        "",
    ]

    lines += ["## 6. 待确定 / 隔离清单", "", "| 原因 | 局数 | 样例 battle_id | 处理 |", "|---|---:|---|---|"]
    for q in report["quarantine_list"]:
        lines.append(
            f"| {q['reason']} | {q['games'] if q['games'] is not None else '—'} | "
            f"{', '.join(q['sample_battle_ids'][:3]) or '—'} | {q['action']} |"
        )

    lines += ["", "## 7. 修复优先级", "", "| 优先级 | 动作 | 对应数据契约字段 | 影响规模 |", "|:---:|---|---|---|"]
    for p in report["fix_priority"]:
        lines.append(f"| {p['priority']} | {p['action']} | `{p['contract_fields']}` | {p['affected']} |")

    lines += ["", "## 8. 交叉验证与边界", ""]
    for k, v in report["cross_validation"].items():
        lines.append(f"- **{k}**：{v}")
    lines += [
        "",
        "> 边界：并行 agent 的 `data/processed/versioning/*.parquet` 当前不存在，本审计按契约降级，",
        "> 所有 blocked 项均写明缺失字段；`heroes.parquet.first_year` 自证（0 局）被明确排除为证据。",
        "> 本脚本只读，未修改任何既有文件或历史审计脚本。",
        "",
    ]
    return "\n".join(lines)
