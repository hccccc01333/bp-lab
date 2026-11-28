"""Flatten scraped Tianyuan JSON snapshots into analysis-ready CSV tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .tianyuan_scraper import AREA_IDS, GAME_MODES, MODE_NAMES, POSITIONS

ENGINE = {"index": False, "encoding": "utf-8-sig"}


def _load(root: Path, rel: str) -> Any:
    path = root / f"{rel}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _rows_of(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        return [data]
    return []


def _json(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False)


def _save(df: pd.DataFrame, out: Path, name: str, columns: list[str] | None = None) -> None:
    if df.empty:
        return
    if columns:
        for col in columns:
            if col not in df.columns:
                df[col] = None
        df = df[columns]
    df.to_csv(out / f"{name}.csv", **ENGINE)


def normalize_snapshot(snapshot_dir: Path, out_dir: Path) -> Path:
    """Convert one raw snapshot into CSV tables. Returns the output directory."""
    out_dir.mkdir(parents=True, exist_ok=True)
    heroes = _load(snapshot_dir, "heroes") or []
    name_to_id = {str(h["name"]): int(h["id"]) for h in heroes}
    hero_meta = [
        {
            "hero_id": int(h["id"]),
            "hero_name": h["name"],
            "roles": h.get("roles"),
            "avatar_url": h.get("avatarUrl"),
        }
        for h in heroes
    ]
    _save(pd.DataFrame(hero_meta), out_dir, "heroes", ["hero_id", "hero_name", "roles", "avatar_url"])

    frame: dict[str, list[dict[str, Any]]] = {
        name: []
        for name in (
            "summary",
            "position_stats",
            "summoner_skills",
            "bp_overall",
            "bp_slots",
            "relations",
            "adjustments",
            "adjustment_details",
            "trends",
            "item_trends",
            "power",
            "power_history",
            "equipment",
            "behavior",
            "periods",
            "highlights",
            "skins",
            "jungle_routes",
            "skill_by_position",
            "position_equipment",
            "position_skins",
            "global_equipment",
            "global_skills",
            "global_equipment_trends",
            "global_skill_trends",
            "global_equipment_usage",
            "global_skill_usage",
            "global_equipment_movements",
            "versions",
        )
    }

    def hero_load(hid: int, name: str) -> Any:
        return _load(snapshot_dir, f"heroes/{hid}/{name}")

    for hero in heroes:
        hid = int(hero["id"])
        base = {"snapshot": snapshot_dir.name, "hero_id": hid, "hero_name": hero["name"]}

        # ---------- 综合表现 ----------
        combined = hero_load(hid, "combined") or {}
        summary: dict[str, Any] = dict(base)
        summary["hero_title"] = combined.get("heroTitle")
        summary["hero_long_pic"] = combined.get("heroLongPic")
        for pos, stats in (combined.get("positions") or {}).items():
            if isinstance(stats, dict):
                frame["position_stats"].append(
                    dict(base, position=pos, pick_rate=stats.get("pickRate"), win_rate=stats.get("winRate"))
                )
                if str(pos) == "3":
                    summary["main_position_pick_rate"] = stats.get("pickRate")
                    summary["main_position_win_rate"] = stats.get("winRate")
        for skill in combined.get("summonerSkills") or []:
            frame["summoner_skills"].append(
                dict(
                    base,
                    skill_name=skill.get("skillName"),
                    skill_icon=skill.get("skillIcon"),
                    pick_rate=skill.get("pickRate"),
                    win_rate=skill.get("winRate"),
                )
            )

        # ---------- BP / 阵营 / 选禁顺序 ----------
        bp = hero_load(hid, "bp") or {}
        overall = bp.get("overallStats") or {}
        bans = bp.get("banStats") or {}
        bp_row = dict(base, bp_mode=bp.get("bpMode"), query_end_date=bp.get("queryEndDate"))
        for key, value in {**overall, **{f"ban_{k}": v for k, v in bans.items()}}.items():
            bp_row[key] = value
        frame["bp_overall"].append(bp_row)
        summary.update(
            {
                "total_win_rate": overall.get("totalWinRate"),
                "blue_side_win_rate": overall.get("blueSideWinRate"),
                "red_side_win_rate": overall.get("redSideWinRate"),
                "early_pick_win_rate": overall.get("earlyPickWinRate"),
                "late_pick_win_rate": overall.get("latePickWinRate"),
                "total_ban_rate": bans.get("totalBanRate"),
            }
        )
        summary["total_pick_rate"] = round(
            (overall.get("blueSidePickRate") or 0) + (overall.get("redSidePickRate") or 0), 2
        )
        for kind, key, rate_key in (
            ("pick", "pickOrderStats", "pickRate"),
            ("ban", "banOrderStats", "banRate"),
        ):
            for slot in bp.get(key) or []:
                frame["bp_slots"].append(
                    dict(
                        base,
                        slot_type=kind,
                        slot_label=slot.get("slotLabel"),
                        win_rate=slot.get("winRate"),
                        pick_rate=slot.get("pickRate"),
                        ban_rate=slot.get("banRate"),
                        rate=slot.get(rate_key),
                    )
                )

        # ---------- 克制 / 被克制 / 搭档 / 对位 ----------
        analysis = hero_load(hid, "analysis_full") or {}
        for relation, key in (
            ("counters", "counters"),
            ("countered_by", "counteredBy"),
            ("good_synergies", "goodSynergies"),
            ("bad_synergies", "badSynergies"),
            ("lane_matchups", "laneMatchups"),
        ):
            rows = analysis.get(key) or []
            summary[f"n_{relation}"] = len(rows)
            for row in rows:
                other = str(row.get("heroName") or "")
                frame["relations"].append(
                    dict(
                        base,
                        relation=relation,
                        other_hero_name=other,
                        other_hero_id=name_to_id.get(other),
                        win_rate=row.get("winRate"),
                        win_rate_with=row.get("winRateWith"),
                        pick_rate=row.get("pickRate"),
                        total_matches=row.get("totalMatches"),
                        advantage_index=row.get("advantageIndex"),
                        synergy_index=row.get("synergyIndex"),
                        threshold_source=row.get("thresholdSource"),
                    )
                )

        # ---------- 英雄调整 ----------
        adjustments = (hero_load(hid, "adjustments") or {}).get("adjustments") or []
        summary["n_adjustments"] = len(adjustments)
        for adj in adjustments:
            frame["adjustments"].append(
                dict(
                    base,
                    adjustment_id=adj.get("id"),
                    source_id=adj.get("sourceId"),
                    adj_type=adj.get("type"),
                    version=adj.get("version"),
                    content=adj.get("content"),
                    modify_label=adj.get("modifyLabel"),
                    modify_time=adj.get("modifyTime"),
                    skill_list_json=_json(adj.get("skillList")),
                    other_json=_json(adj.get("other")),
                )
            )
            for skill in adj.get("skillList") or []:
                for change in skill.get("modifyList") or []:
                    frame["adjustment_details"].append(
                        dict(
                            base,
                            adjustment_id=adj.get("id"),
                            version=adj.get("version"),
                            modify_time=adj.get("modifyTime"),
                            skill_id=skill.get("skillId"),
                            skill_name=skill.get("skillName"),
                            skill_position=skill.get("skillPosition"),
                            title=change.get("title"),
                            desc_type=change.get("descType"),
                            old_content=change.get("oldContent"),
                            new_content=change.get("newContent"),
                        )
                    )

        # ---------- 数据趋势（出场率/胜率/BP率） ----------
        for mode in GAME_MODES:
            data = hero_load(hid, f"trends_m{mode}") or {}
            trends = data.get("trends") or []
            if trends:
                latest = trends[-1]
                summary[f"mode{mode}_win_rate"] = latest.get("winRate")
                summary[f"mode{mode}_pick_rate"] = latest.get("pickRate")
                summary[f"mode{mode}_ban_rate"] = latest.get("banRate")
            for point in trends:
                frame["trends"].append(
                    dict(
                        base,
                        game_mode=mode,
                        mode_name=MODE_NAMES.get(mode),
                        date=point.get("date"),
                        win_rate=point.get("winRate"),
                        pick_rate=point.get("pickRate"),
                        ban_rate=point.get("banRate"),
                        first_round_ban_rate=point.get("firstRoundBanRate"),
                        second_round_ban_rate=point.get("secondRoundBanRate"),
                        weighted_ban_rate=point.get("weightedBanRate"),
                        single_day_win_rate=point.get("singleDayWinRate"),
                        update=point.get("update"),
                    )
                )
        for trend_type, dataset, outer_key, inner_key, id_key, name_key in (
            ("skill", "trends_skill", "skillTrends", "skills", "id", "name"),
            ("position", "trends_position", "positionTrends", "skills", "id", "name"),
            ("skin", "trends_skin", "skinTrends", "skins", "id", "name"),
            ("equipment", "trends_equipment", "equipmentTrends", "equipments", "id", "name"),
        ):
            for point in (hero_load(hid, dataset) or {}).get(outer_key) or []:
                for item in point.get(inner_key) or []:
                    frame["item_trends"].append(
                        dict(
                            base,
                            trend_type=trend_type,
                            date=point.get("date"),
                            item_id=item.get(id_key),
                            item_name=item.get(name_key),
                            pick_rate=item.get("pickRate"),
                            extra_json=_json({k: v for k, v in item.items() if k not in (id_key, name_key, "pickRate")}),
                        )
                    )

        # ---------- 战力 ----------
        for area in AREA_IDS:
            for detail in (hero_load(hid, f"power_a{area}") or {}).get("rankDetails") or []:
                frame["power"].append(
                    dict(
                        base,
                        area_id=area,
                        target_rank_no=detail.get("targetRankNo"),
                        power_value=detail.get("powerValue"),
                        overall_rank=detail.get("overallRank"),
                    )
                )
        for area in (*range(1, 5), *AREA_IDS):
            if area in range(1, 5):
                points = (hero_load(hid, f"power_trends_a{area}") or {}).get("history") or []
                kind = "power"
            else:
                continue
            for point in points:
                for detail in point.get("rankDetails") or []:
                    frame["power_history"].append(
                        dict(
                            base,
                            history_kind=kind,
                            area_id=area,
                            date=point.get("date"),
                            target_rank_no=detail.get("targetRankNo"),
                            power_value=detail.get("powerValue"),
                            overall_rank=detail.get("overallRank"),
                        )
                    )
        for area in AREA_IDS:
            for point in (hero_load(hid, f"power_ranking_trends_a{area}") or {}).get("trends") or []:
                for detail in point.get("rankDetails") or []:
                    frame["power_history"].append(
                        dict(
                            base,
                            history_kind="ranking",
                            area_id=area,
                            date=point.get("date"),
                            target_rank_no=detail.get("targetRankNo"),
                            power_value=detail.get("powerValue"),
                            overall_rank=detail.get("overallRank"),
                        )
                    )

        # ---------- 出装 ----------
        equip = hero_load(hid, "equip") or {}
        summary["equip_query_end_date"] = equip.get("queryEndDate")
        for slot in equip.get("topItemsBySlot") or []:
            for item in slot.get("topItems") or []:
                frame["equipment"].append(
                    dict(
                        base,
                        section="top_items_by_slot",
                        slot=slot.get("slot"),
                        base_win_rate=slot.get("baseWinRate"),
                        equip_id=item.get("equipId"),
                        equip_name=item.get("equipName"),
                        pick_rate=item.get("pickRate"),
                        win_rate=item.get("winRate"),
                        delta_win_rate=item.get("deltaWinRate"),
                        frequency=None,
                        extra_json=_json(item),
                    )
                )
        for build in equip.get("topFullBuilds") or []:
            summoner = build.get("summonerSkill") or {}
            for i, item in enumerate(build.get("build") or []):
                frame["equipment"].append(
                    dict(
                        base,
                        section="full_build",
                        slot=i + 1,
                        base_win_rate=None,
                        equip_id=item.get("equipId"),
                        equip_name=item.get("equipName"),
                        pick_rate=item.get("pickRate"),
                        win_rate=item.get("winRate"),
                        delta_win_rate=None,
                        frequency=build.get("frequency"),
                        extra_json=_json(
                            {"summoner_skill": summoner.get("skillName"), "build_json": _json(build.get("build"))}
                        ),
                    )
                )
        for item in equip.get("topOverallItems") or []:
            frame["equipment"].append(dict(base, section="top_overall", **item, extra_json=_json(item)))
        for item in equip.get("equipmentWinRates") or []:
            frame["equipment"].append(
                dict(
                    base,
                    section="equipment_win_rates",
                    equip_id=item.get("equipmentId"),
                    equip_name=item.get("equipmentName"),
                    pick_rate=item.get("pickRate"),
                    win_rate=item.get("winRate"),
                    rank=item.get("rank"),
                    extra_json=_json(item),
                )
            )

        # ---------- 局内行为 / 其它页签 ----------
        for category in (hero_load(hid, "behavior") or {}).get("categories") or []:
            for item in category.get("dataCounts") or []:
                frame["behavior"].append(
                    dict(
                        base,
                        category=category.get("title"),
                        item_name=item.get("name"),
                        value=item.get("data"),
                        note=item.get("dataNote"),
                        highlight=item.get("dataHighlight"),
                        note_highlight=item.get("dataNoteHighlight"),
                        highlight_rate=item.get("highlightRate"),
                        note_highlight_rate=item.get("noteHighlightRate"),
                    )
                )
        period = hero_load(hid, "period") or {}
        summary["avg_win_duration_seconds"] = period.get("avgWinDurationSeconds")
        summary["avg_loss_duration_seconds"] = period.get("avgLossDurationSeconds")
        for row in period.get("winRateByDuration") or []:
            frame["periods"].append(dict(base, **row))
        for highlight in (hero_load(hid, "highlights") or {}).get("highlights") or []:
            frame["highlights"].append(dict(base, highlight=highlight))
        for skin in (hero_load(hid, "skin") or {}).get("skinDistribution") or []:
            frame["skins"].append(dict(base, **skin))
        jungle = hero_load(hid, "jungle_route") or {}
        for camp, data in jungle.items():
            if not isinstance(data, dict):
                continue
            for pattern in data.get("patterns") or []:
                frame["jungle_routes"].append(dict(base, camp=camp, total=data.get("total"), **pattern))
        for pos in POSITIONS:
            skills = (hero_load(hid, f"skill_by_position_p{pos}") or {}).get("summonerSkills") or []
            for skill in skills:
                frame["skill_by_position"].append(dict(base, position=pos, **skill))
            pos_equip = hero_load(hid, f"equip_p{pos}") or {}
            for slot in pos_equip.get("topItemsBySlot") or []:
                for item in slot.get("topItems") or []:
                    frame["position_equipment"].append(
                        dict(
                            base,
                            position=pos,
                            section="top_items_by_slot",
                            slot=slot.get("slot"),
                            equip_id=item.get("equipId"),
                            equip_name=item.get("equipName"),
                            pick_rate=item.get("pickRate"),
                            win_rate=item.get("winRate"),
                            delta_win_rate=item.get("deltaWinRate"),
                        )
                    )
            for build in pos_equip.get("topFullBuilds") or []:
                for i, item in enumerate(build.get("build") or []):
                    frame["position_equipment"].append(
                        dict(
                            base,
                            position=pos,
                            section="full_build",
                            slot=i + 1,
                            equip_id=item.get("equipId"),
                            equip_name=item.get("equipName"),
                            pick_rate=item.get("pickRate"),
                            win_rate=item.get("winRate"),
                            frequency=build.get("frequency"),
                        )
                    )
            for skin in (hero_load(hid, f"skin_p{pos}") or {}).get("skinDistribution") or []:
                frame["position_skins"].append(dict(base, position=pos, **skin))
        frame["summary"].append(summary)

    # ---------- global tables ----------
    for stat in (_load(snapshot_dir, "global/equipment_global") or {}).get("equipmentStats") or []:
        row = {k: v for k, v in stat.items() if isinstance(v, (str, int, float, bool, type(None)))}
        row["nested_json"] = _json({k: v for k, v in stat.items() if k not in row})
        frame["global_equipment"].append(row)
    for stat in (_load(snapshot_dir, "global/skill_global") or {}).get("skillStats") or []:
        frame["global_skills"].append(
            {
                "skill_id": stat.get("id"),
                "skill_name": stat.get("name"),
                "skill_icon": stat.get("icon"),
                "pick_rate": stat.get("pickRate"),
                "win_rate": stat.get("winRate"),
                "rank": stat.get("rank"),
                "hero_distribution_json": _json(stat.get("heroDistribution")),
            }
        )
    for item in (_load(snapshot_dir, "global/equipment_list_trends") or {}).get("data") or []:
        frame["global_equipment_trends"].append(
            {
                "equipment_id": item.get("equipmentId"),
                "equipment_name": item.get("equipmentName"),
                "trend_direction": item.get("trendDirection"),
                "trend_json": _json(item.get("trend")),
            }
        )
    for prefix, target in (
        ("skill_trends_", "global_skill_trends"),
        ("skill_usage_", "global_skill_usage"),
        ("equipment_trends_", "global_equipment_trends"),
        ("equipment_usage_", "global_equipment_usage"),
    ):
        for path in sorted((snapshot_dir / "global").glob(f"{prefix}*.json")):
            data = _load(snapshot_dir, f"global/{path.stem}") or {}
            item_id = path.stem[len(prefix) :]
            id_key = "skill_id" if prefix.startswith("skill") else "equipment_id"
            if isinstance(data, list):
                rows = [r for r in data if isinstance(r, dict)]
            elif isinstance(data, dict):
                rows = [
                    {k: v for k, v in data.items() if isinstance(v, (str, int, float, bool, type(None)))}
                ]
                for key, value in data.items():
                    if isinstance(value, list) and value and isinstance(value[0], dict):
                        rows = [{k: v for k, v in r.items() if not isinstance(v, (list, dict))} for r in value]
                        break
            else:
                rows = []
            for row in rows:
                row[id_key] = row.get(id_key, item_id)
                row["nested_json"] = _json(
                    {k: v for k, v in row.items() if isinstance(v, (list, dict))}
                )
                frame[target].append(row)
    movements = (_load(snapshot_dir, "global/equipment_movements") or {}).get("movements") or {}
    for equip_id, rows in movements.items():
        for row in rows:
            frame["global_equipment_movements"].append({"equipment_id": equip_id, **row})
    for version in (_load(snapshot_dir, "global/versions") or {}).get("versions") or []:
        frame["versions"].append(version)

    for name, rows in frame.items():
        df = pd.DataFrame(rows)
        if name not in ("global_equipment", "global_equipment_trends", "versions") and "snapshot" not in df.columns:
            df.insert(0, "snapshot", snapshot_dir.name)
        _save(df, out_dir, name)

    # Guarantee completeness: a catalog of every raw response, even ones without
    # an explicit table handler.
    catalog = []
    for path in sorted(snapshot_dir.rglob("*.json")):
        if path.name == "manifest.json":
            continue
        catalog.append(
            {
                "snapshot": snapshot_dir.name,
                "path": str(path.relative_to(snapshot_dir)).replace("\\", "/"),
                "json": path.read_text(encoding="utf-8"),
            }
        )
    with (out_dir / "raw_catalog.jsonl").open("w", encoding="utf-8") as fh:
        for row in catalog:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    return out_dir
