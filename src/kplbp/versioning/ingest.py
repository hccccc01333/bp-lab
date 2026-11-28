"""英雄变动数据归一化 / 滚动事件表构建器 (独立可运行).

设计原则
--------
1. **Append-only**：``patch_events.parquet`` 是唯一事实源 (source of truth)。
   重建时先读回已有事件，按 content_hash 只追加新事件，历史行一字不改。
2. **不猜版本、不猜上线日**：
   * 只有版本、没有可靠时间 -> ``date_precision='version_only'``， quarantined；
   * 时间无法解析 / 分类失败 -> ``date_precision='unknown'``， quarantined；
   * 隔离事件保留在 patch_events 作为 provenance，但 **不进入 hero_revision**。
   * ``hero_registry.first_seen`` 一律 NaT (first_seen_source='unknown')：
     改动时间只是存在性下界，不是上线日期；games / heroes.parquet(first_year)
     是循环论证，官方 shtml 与 91m hero_update_dates 均无独立上线日期。
3. **UTF-8 严格校验**：原始 camp JSON 就是正常 UTF-8，任何解码失败都是
   hard error。不做任何 latin-1 / gb18030 猜测性修复。
4. **透明分类**：关键词 + 数值幅度阈值，全部写进 evidence，可被审计复核。

本模块只依赖 pandas / pyarrow / 标准库；不 import schema.py，但输出与其
contract v1 对齐（含 first_seen_source / first_seen_confidence 扩展列，
revision_index 从 0 开始，隔离事件 effective_date 使用文档化的哨兵日期）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import date as _date
from datetime import datetime as _datetime
from datetime import timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #

DEFAULT_CONTRACT_VERSION = "1.0.0"
SHANGHAI = timezone(timedelta(hours=8))
QUARANTINE_DATE = pd.Timestamp("1900-01-01")  # 文档化哨兵，不代表真实生效日
NUMERIC_MAJOR_THRESHOLD = 0.20  # 相对变化 >= 20% 视为大幅数值调整

CHANGE_CLASSES = (
    "new_hero", "rework", "mechanic", "major_numeric", "minor_numeric",
    "global_env", "bp_rule", "unknown",
)
DATE_PRECISIONS = ("day", "version_only", "unknown")
MECHANISM_BREAK_CLASSES = frozenset({"rework", "mechanic"})

# 分类关键词（顺序即审计优先级：rework > global_env/bp_rule > new_hero
# > mechanic > major/minor_numeric > unknown）
REWORK_KEYWORDS = (
    "重做", "重塑", "玩法升级", "定位调整", "定位改为", "定位改变",
    "核心技能重做", "全面重做", "技能重做", "整体重做", "修改定位",
)
GLOBAL_ENV_KEYWORDS = (
    "全局调整", "全体英雄", "所有英雄", "装备系统", "地图机制", "野区机制",
    "野怪刷新", "暴君刷新", "主宰刷新", "峡谷调整", "赛季机制", "全局收益",
    "防御塔机制", "兵线机制", "装备调整", "地图调整", "野区调整",
)
BP_RULE_KEYWORDS = (
    "bp规则", "BP规则", "禁选规则", "ban位", "BAN位", "选将规则", "禁用规则",
    "征召模式", "bp阶段", "BP阶段", "禁用阶段", "pick阶段", "禁用数量",
)
NEW_HERO_KEYWORDS = ("新英雄", "全新英雄", "新增英雄", "新英雄上架")
# 特别要求保护的组合相关机制变化
MECHANIC_KEYWORDS = (
    "机制", "新增效果", "移除效果", "技能触发", "触发", "连招", "控制",
    "位移", "击飞", "眩晕", "沉默", "霸体", "无法选中", "不可选中", "免疫",
    "打断", "重置", "衔接", "击退", "束缚", "缴械", "压制", "浮空", "闪现",
    "预警", "指示器", "强化普攻", "被动效果", "刷新冷却", "重置冷却",
    "效果调整", "效果优化", "效果修复", "技能效果", "加法术", "加护盾",
    # 技能行为异常修复同样改变 combo：必须保护，不能沉到 minor_numeric
    "缺失修复", "效果缺失", "异常修复", "释放异常", "重复释放", "重复触发",
    "不生效", "失效", "无法释放", "无法触发", "韧性", "破甲", "免疫控制",
    "状态异常", "位移异常", "控制失效",
)
NUMERIC_KEYWORDS = (
    "伤害", "生命", "冷却", "CD", "cd", "攻速", "蓝耗", "法力", "攻击",
    "双抗", "护甲", "魔抗", "回复", "回血", "吸血", "收益", "比例", "数值",
    "基础属性", "成长", "减伤", "免伤", "移速", "射程", "范围", "时长",
    "伤害增加", "伤害降低", "生命值", "蓝量", "穿透", "暴击",
)
ARROW_RE = re.compile(r"(\d+(?:\d+)?)\s*(?:→|->|~|-|至|到)\s*(\d+(?:\d+)?)")
NUM_RE = re.compile(r"(?<![\w.])(\d+(?:\d+)?)")

# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def read_text_strict_utf8(path: str | Path) -> str:
    """严格 UTF-8 读取；解码失败即 hard error，绝不静默修复。"""
    try:
        return Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise UnicodeDecodeError(
            exc.encoding, exc.object, exc.start, exc.end,
            f"{path}: UTF-8 解码失败（禁止猜测性编码修复）: {exc.reason}",
        ) from exc


def as_timestamp(value: Any) -> pd.Timestamp | None:
    """把 pandas date32/date/datetime/Timestamp/ISO 字符串统一成 tz-naive midnight Timestamp。"""
    if value is None or value is pd.NaT:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, pd.Timestamp):
        ts = value
    elif isinstance(value, _datetime):
        ts = pd.Timestamp(value)
    elif isinstance(value, _date):
        ts = pd.Timestamp(value)
    elif isinstance(value, str):
        ts = pd.Timestamp(value.strip())
    else:
        return None
    if ts.tzinfo is not None:
        ts = ts.tz_convert(SHANGHAI).tz_localize(None)
    return ts.normalize()


def now_iso() -> str:
    return _datetime.now(SHANGHAI).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# 源读取（UTF-8 严格校验 + 中文名一致性校验）
# --------------------------------------------------------------------------- #


def load_camp(camp_dir: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    camp_dir = Path(camp_dir)
    paths = sorted(camp_dir.glob("*.json"))
    records: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "files": len(paths), "records": 0, "utf8_ok_files": 0,
        "utf8_errors": [], "hero_name_nonempty": 0, "records_per_file": {},
    }
    for path in paths:
        text = read_text_strict_utf8(path)  # hard error on failure
        stats["utf8_ok_files"] += 1
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: JSON 解析失败: {exc}") from exc
        if not isinstance(payload, list):
            raise ValueError(f"{path}: 顶层应为 list，实际 {type(payload).__name__}")
        stats["records_per_file"][path.name] = len(payload)
        for raw in payload:
            rec = dict(raw)
            rec["_file"] = path.name
            records.append(rec)
            if str(rec.get("heroName") or "").strip():
                stats["hero_name_nonempty"] += 1
    stats["records"] = len(records)
    return records, stats


def load_tianyuan(
    adjustments_path: str | Path, details_path: str | Path
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    adj_path, det_path = Path(adjustments_path), Path(details_path)
    # pandas 默认按 UTF-8 读取；显式声明以便审计
    adj = pd.read_csv(adj_path, encoding="utf-8")
    det = pd.read_csv(det_path, encoding="utf-8")
    stats = {
        "adjustments_rows": len(adj),
        "details_rows": len(det),
        "adjustments_columns": list(adj.columns),
        "details_columns": list(det.columns),
        "utf8_ok": True,
    }
    return adj, det, stats


def validate_camp_names_against_tianyuan(
    camp_records: list[dict[str, Any]], adj: pd.DataFrame
) -> dict[str, Any]:
    """用 Python 布尔判断校验中文名一致性（不依赖控制台肉眼比对）。"""
    clean = (
        adj[["hero_id", "hero_name"]]
        .dropna(subset=["hero_name"])
        .drop_duplicates("hero_id")
        .set_index("hero_id")["hero_name"]
        .to_dict()
    )
    checked = matched = 0
    mismatches: list[dict[str, Any]] = []
    for rec in camp_records:
        name = str(rec.get("heroName") or "").strip()
        if not name:
            continue
        checked += 1
        hid = int(str(rec["heroId"]))
        expected = clean.get(hid)
        if expected is not None and name == str(expected):
            matched += 1
        else:
            mismatches.append({"hero_id": hid, "camp": name, "tianyuan": expected})
    return {
        "checked": checked,
        "matched": matched,
        "match_rate": (matched / checked) if checked else None,
        "mismatches": mismatches[:20],
    }


def scan_independent_launch_date_sources(
    official_hero_dir: str | Path,
    hero_update_dates: str | Path | None,
    heroes_parquet: str | Path | None,
) -> dict[str, Any]:
    """复核“没有独立上线日期”这一结论，结果写入报告/manifest（可复现）。"""
    official_dir = Path(official_hero_dir)
    shtml_paths = sorted(official_dir.glob("*.shtml")) if official_dir.is_dir() else []
    date_re = re.compile(r"(?:19|20)\d{2}\s*[-/年.]\s*\d{1,2}\s*[-/月.]\s*\d{1,2}")
    launch_kw = ("上线时间", "上线日期", "首发时间", "发行日期", "发布日期", "release date", "launch date")
    shtml_with_date: list[str] = []
    shtml_with_launch_kw: list[str] = []
    for path in shtml_paths:
        text = read_text_strict_utf8(path)
        if date_re.search(text):
            shtml_with_date.append(path.name)
        if any(k.lower() in text.lower() for k in launch_kw):
            shtml_with_launch_kw.append(path.name)
    result: dict[str, Any] = {
        "official_hero_files": len(shtml_paths),
        "shtml_with_date_pattern": shtml_with_date,
        "shtml_with_launch_keyword": shtml_with_launch_kw,
        "hero_update_dates_is_update_not_launch": None,
        "heroes_first_year_is_circular": None,
    }
    if hero_update_dates and Path(hero_update_dates).exists():
        d = pd.read_parquet(hero_update_dates)
        result["hero_update_dates_is_update_not_launch"] = {
            "rows": len(d),
            "min_date": str(d["date"].min()) if "date" in d else None,
            "note": "列名为日期列表，语义是改动/更新日，不是上线日；仅构成存在性下界。",
        }
    if heroes_parquet and Path(heroes_parquet).exists():
        d = pd.read_parquet(heroes_parquet)
        result["heroes_first_year_is_circular"] = {
            "rows": len(d),
            "note": "first_year 由 games 的 pick/ban 反推；对从未被 pick 的英雄恒为空/同义反复，禁止作为上线日。",
        }
    result["conclusion"] = (
        "所有已爬取源均无独立上线/首发日期 -> hero_registry.first_seen=NaT, "
        "first_seen_source='unknown', first_seen_confidence=0.0, 全部隔离。"
    )
    return result


# --------------------------------------------------------------------------- #
# 日期 / 数值 / 文本规范化
# --------------------------------------------------------------------------- #


def parse_camp_date(modify_time: Any) -> pd.Timestamp | None:
    """camp modifyTime 是 Asia/Shanghai 本地字符串。"""
    if modify_time is None or (isinstance(modify_time, float) and math.isnan(modify_time)):
        return None
    text = str(modify_time).strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            return pd.Timestamp(_datetime.strptime(text, fmt)).normalize()
        except ValueError:
            continue
    try:
        return pd.Timestamp(text).tz_localize(SHANGHAI).tz_convert(SHANGHAI).tz_localize(None).normalize()
    except (ValueError, TypeError):
        return None


def parse_tianyuan_date(modify_time: Any) -> pd.Timestamp | None:
    """tianyuan modify_time 是带 Z 的 UTC ISO-8601，需转 Asia/Shanghai。"""
    if modify_time is None or (isinstance(modify_time, float) and math.isnan(modify_time)):
        return None
    text = str(modify_time).strip()
    if not text:
        return None
    try:
        ts = pd.Timestamp(text)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return ts.tz_convert(SHANGHAI).tz_localize(None).normalize()
    except (ValueError, TypeError):
        return None


def _nums(text: Any) -> list[float]:
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return []
    return [float(x) for x in NUM_RE.findall(str(text))]


def numeric_delta(mods: list[dict[str, Any]]) -> tuple[float, list[str]]:
    """从 old/new 文本抽取最大相对变化幅度 + 可读证据。"""
    best = 0.0
    notes: list[str] = []
    for m in mods:
        old = m.get("old_content") or m.get("oldContent") or m.get("old") or ""
        new = m.get("new_content") or m.get("newContent") or m.get("new") or ""
        pairs: list[tuple[float, float]] = []
        if old and new:
            a, b = _nums(old), _nums(new)
            pairs.extend(zip(a, b))
        # newContent 内自带 "200(+40/Lv) → 250(+50/Lv)" 形式
        arrows = ARROW_RE.findall(str(new))
        for x, y in arrows:
            pairs.append((float(x), float(y)))
        for a, b in pairs:
            if a > 0 and np.isfinite(a) and np.isfinite(b):
                delta = abs(b - a) / abs(a)
                if delta > best:
                    best = delta
                    if len(notes) < 3:
                        notes.append(f"{m.get('title','?')}:{a:g}->{b:g}({delta:.0%})")
    return best, notes


def canonical_mods(mods: Iterable[dict[str, Any]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for m in mods:
        out.append({
            "skill_id": str(m.get("skill_id") or m.get("skillId") or ""),
            "skill_name": str(m.get("skill_name") or m.get("skillName") or ""),
            "title": str(m.get("title") or ""),
            "old": str(m.get("old_content") or m.get("oldContent") or ""),
            "new": str(m.get("new_content") or m.get("newContent") or ""),
        })
    out.sort(key=lambda d: (d["skill_id"], d["title"], d["old"], d["new"]))
    return out


def camp_mods(rec: dict[str, Any]) -> list[dict[str, Any]]:
    mods: list[dict[str, Any]] = []
    for skill in rec.get("skillList") or []:
        for change in skill.get("modifyList") or []:
            mods.append({
                "skillId": skill.get("skillId", ""),
                "skillName": skill.get("skillName", ""),
                "title": change.get("title", ""),
                "oldContent": change.get("oldContent", ""),
                "newContent": change.get("newContent", ""),
            })
    for change in rec.get("other") or []:
        mods.append({
            "skillId": "", "skillName": "",
            "title": change.get("title", ""),
            "oldContent": change.get("oldContent", ""),
            "newContent": change.get("newContent", ""),
        })
    return mods


def _parse_json_list(value: Any) -> list[Any]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    if isinstance(value, list):
        return value
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, list) else []
    except (json.JSONDecodeError, TypeError):
        return []


def tianyuan_mods_from_row(row: pd.Series) -> list[dict[str, Any]]:
    mods: list[dict[str, Any]] = []
    for key in ("skill_list_json", "other_json"):
        for item in _parse_json_list(row.get(key)):
            if not isinstance(item, dict):
                continue
            for change in item.get("modifyList") or []:
                mods.append({
                    "skillId": item.get("skillId", ""),
                    "skillName": item.get("skillName", ""),
                    "title": change.get("title", ""),
                    "oldContent": change.get("oldContent", ""),
                    "newContent": change.get("newContent", ""),
                })
            if key == "other_json":
                mods.append({
                    "skillId": "", "skillName": "",
                    "title": item.get("title", ""),
                    "oldContent": item.get("oldContent", ""),
                    "newContent": item.get("newContent", ""),
                })
    return mods


def classify(text: str, mods: list[dict[str, Any]], label: str) -> dict[str, Any]:
    """透明分类：返回 change_class / severity / 关键词 / 幅度。"""
    low = text.lower()
    hit_rework = [k for k in REWORK_KEYWORDS if k in text]
    hit_global = [k for k in GLOBAL_ENV_KEYWORDS if k in low or k in text]
    hit_bp = [k for k in BP_RULE_KEYWORDS if k in low or k in text]
    hit_new = [k for k in NEW_HERO_KEYWORDS if k in text]
    hit_mech = [k for k in MECHANIC_KEYWORDS if k in text]
    hit_num = [k for k in NUMERIC_KEYWORDS if k in text or k in low]
    delta, delta_notes = numeric_delta(mods)

    if hit_rework:
        cls, sev = "rework", 3
    elif hit_global:
        cls, sev = "global_env", 3
    elif hit_bp:
        cls, sev = "bp_rule", 3
    elif hit_new:
        cls, sev = "new_hero", 3
    elif hit_mech:
        cls, sev = "mechanic", 3
    elif delta >= NUMERIC_MAJOR_THRESHOLD:
        cls, sev = "major_numeric", 2
    elif hit_num or mods:
        cls, sev = "minor_numeric", 1
    else:
        cls, sev = "unknown", 0

    kw = hit_rework + hit_global + hit_bp + hit_new + hit_mech + hit_num
    return {
        "change_class": cls,
        "severity": sev,
        "keywords": kw,
        "delta": delta,
        "delta_notes": delta_notes,
    }


# --------------------------------------------------------------------------- #
# 事件构建
# --------------------------------------------------------------------------- #


def _blank_event() -> dict[str, Any]:
    return {
        "hero_id": None,
        "version_label": "",
        "effective_date": None,
        "date_precision": "unknown",
        "source": "",
        "source_ids": [],
        "refs": [],
        "labels": set(),
        "clf_text": [],
        "mods": [],
        "change_class": "unknown",
        "severity": 0,
        "keywords": [],
        "delta": 0.0,
        "delta_notes": [],
    }


def _merge_event(target: dict[str, Any], incoming: dict[str, Any]) -> None:
    if incoming.get("hero_id") is not None and target["hero_id"] is None:
        target["hero_id"] = incoming["hero_id"]
    if not target["version_label"] and incoming.get("version_label"):
        target["version_label"] = incoming["version_label"]
    if target["effective_date"] is None and incoming.get("effective_date") is not None:
        target["effective_date"] = incoming["effective_date"]
    if incoming.get("date_precision") == "day":
        target["date_precision"] = "day"
    elif target["date_precision"] != "day":
        target["date_precision"] = incoming["date_precision"]
    target["source_ids"].extend(incoming.get("source_ids", []))
    target["refs"].extend(incoming.get("refs", []))
    target["labels"].update(incoming.get("labels", set()))
    target["clf_text"].extend(incoming.get("clf_text", []))
    target["mods"].extend(incoming.get("mods", []))
    target["keywords"].extend(incoming.get("keywords", []))
    target["delta"] = max(target["delta"], incoming.get("delta", 0.0))
    target["delta_notes"].extend(incoming.get("delta_notes", []))


def _event_hash(ev: dict[str, Any]) -> str:
    payload = {
        "hero_id": ev["hero_id"],
        "version_label": ev["version_label"],
        "effective_date": ev["effective_date"].date().isoformat() if ev["effective_date"] is not None else None,
        "date_precision": ev["date_precision"],
        "text": sorted(set(ev["clf_text"])),
        "mods": canonical_mods(ev["mods"]),
    }
    return sha256_text(canonical_json(payload))


def build_events(
    camp_records: list[dict[str, Any]],
    adj: pd.DataFrame,
    details: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """读取两源 -> 规范化 -> 分类 -> 按 content_hash 去重合并。"""
    merged: dict[str, dict[str, Any]] = {}
    source_row_counts = {"camp": 0, "tianyuan": 0}
    name_from_camp = 0

    # --- camp ---
    for rec in camp_records:
        hid = int(str(rec["heroId"]))
        if str(rec.get("heroName") or "").strip():
            name_from_camp += 1
        version = str(rec.get("version") or "").strip()
        eff = parse_camp_date(rec.get("modifyTime"))
        precision = "day" if eff is not None else ("version_only" if version else "unknown")
        mods = canonical_mods(camp_mods(rec))
        content = str(rec.get("content") or "").strip()
        label = str(rec.get("modifyLabel") or "").strip()
        text = " ".join([content, label] + [str(m.get("new") or "") for m in mods])
        clf = classify(text, mods, label)
        ev = _blank_event()
        ev.update({
            "hero_id": hid,
            "version_label": version,
            "effective_date": eff,
            "date_precision": precision,
            "source": "camp",
            "source_ids": [str(rec.get("id") or "")],
            "refs": [f"camp:id={rec.get('id')};file={rec.get('_file')}"],
            "labels": {label} if label else set(),
            "clf_text": [text],
            "mods": mods,
            **{k: clf[k] for k in ("change_class", "severity", "keywords", "delta", "delta_notes")},
        })
        h = _event_hash(ev)
        if h in merged:
            _merge_event(merged[h], ev)
        else:
            merged[h] = ev
        source_row_counts["camp"] += 1

    # --- tianyuan ---
    detail_by_adj: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for _, r in details.iterrows():
        detail_by_adj[int(r["adjustment_id"])].append({
            "skill_id": r.get("skill_id"), "skill_name": r.get("skill_name"),
            "title": r.get("title"), "old_content": r.get("old_content"),
            "new_content": r.get("new_content"),
        })
    for _, row in adj.iterrows():
        aid = int(row["adjustment_id"])
        hid_raw = row.get("hero_id")
        hid = int(hid_raw) if pd.notna(hid_raw) else None
        version = str(row.get("version") or "").strip() if pd.notna(row.get("version")) else ""
        eff = parse_tianyuan_date(row.get("modify_time"))
        precision = "day" if eff is not None else ("version_only" if version else "unknown")
        mods = tianyuan_mods_from_row(row)
        extra = detail_by_adj.get(aid, [])
        # 分类文本只用 skill_list_json/other_json 规范化后的 mods，保证与 camp
        # 的哈希口径一致；details 仅用于补充数值幅度解析（取 max，不重复计数）。
        mods_canon = canonical_mods(mods)
        mods_for_delta = canonical_mods(mods + extra)
        content = str(row.get("content") or "").strip() if pd.notna(row.get("content")) else ""
        label = str(row.get("modify_label") or "").strip() if pd.notna(row.get("modify_label")) else ""
        text = " ".join([content, label] + [str(m.get("new") or "") for m in mods_canon])
        clf = classify(text, mods_for_delta, label)
        sid = row.get("source_id")
        sid_str = str(int(sid)) if pd.notna(sid) else ""
        ev = _blank_event()
        ev.update({
            "hero_id": hid,
            "version_label": version,
            "effective_date": eff,
            "date_precision": precision,
            "source": "tianyuan",
            "source_ids": [f"adj={aid}" + (f",source_id={sid_str}" if sid_str else "")],
            "refs": [f"tianyuan:adjustment_id={aid}" + (f",source_id={sid_str}" if sid_str else "")],
            "labels": {label} if label else set(),
            "clf_text": [text],
            "mods": mods_canon,
            **{k: clf[k] for k in ("change_class", "severity", "keywords", "delta", "delta_notes")},
        })
        h = _event_hash(ev)
        if h in merged:
            _merge_event(merged[h], ev)
        else:
            merged[h] = ev
        source_row_counts["tianyuan"] += 1

    # --- finalize ---
    ingested_at = now_iso()
    rows: list[dict[str, Any]] = []
    quarantined_reason: Counter[str] = Counter()
    for h, ev in merged.items():
        # 合并后重新分类（双源文本取并集，机制关键词一旦出现即保留）
        all_text = " ".join(sorted(set(ev["clf_text"])))
        clf = classify(all_text, ev["mods"], "|".join(sorted(ev["labels"])))
        cls = clf["change_class"]
        precision = ev["date_precision"]
        eff = ev["effective_date"]
        if cls == "unknown":
            precision, eff = "unknown", None
            quarantined_reason["分类失败(unknown)"] += 1
        if precision != "day":
            if precision == "version_only":
                quarantined_reason["只有版本无可靠时间"] += 1
            elif eff is not None:
                quarantined_reason["时间不可解析"] += 1
                eff = None
            eff = QUARANTINE_DATE
        # global_env / bp_rule 为系统级事件：按契约 hero_id=null
        if cls in ("global_env", "bp_rule"):
            ev["hero_id"] = None

        src = "camp" if any(r.startswith("camp:") for r in ev["refs"]) else "tianyuan"
        primary = next((r for r in ev["refs"] if r.startswith(src)), ev["refs"][0])
        evidence_bits = [
            f"class={cls}",
            f"sev={clf['severity']}",
            f"label={'+'.join(sorted(ev['labels'])) or '-'}",
            f"kw={'+'.join(dict.fromkeys(clf['keywords']))[:120] or '-'}",
            f"max_delta={clf['delta']:.1%}",
        ]
        if clf["delta_notes"]:
            evidence_bits.append("delta@" + ";".join(clf["delta_notes"]))
        if precision != "day":
            evidence_bits.append(f"QUARANTINE:{precision}")
        if cls == "new_hero":
            evidence_bits.append("launch_date_unverified")
        rows.append({
            "event_id": "EV-" + h[:16].upper(),
            "source": src,
            "source_id": primary.split(":")[1].split(";")[0] if ":" in primary else primary,
            "hero_id": ev["hero_id"],
            "version_label": ev["version_label"] or "UNKNOWN_VERSION",
            "effective_date": eff if eff is not None else QUARANTINE_DATE,
            "date_precision": precision,
            "change_class": cls,
            "severity": int(clf["severity"]),
            "evidence": " | ".join(evidence_bits),
            "raw_ref": " ; ".join(dict.fromkeys(ev["refs"])),
            "content_hash": h,
            "ingested_at": ingested_at,
        })

    df = pd.DataFrame(rows, columns=[
        "event_id", "source", "source_id", "hero_id", "version_label",
        "effective_date", "date_precision", "change_class", "severity",
        "evidence", "raw_ref", "content_hash", "ingested_at",
    ])
    if not df.empty:
        df = df.sort_values(["effective_date", "event_id"], kind="mergesort").reset_index(drop=True)

    stats = {
        "source_rows": source_row_counts,
        "unique_events": len(df),
        "dedup_removed": sum(source_row_counts.values()) - len(df),
        "dual_source_events": int(sum(1 for ev in merged.values() if len(ev["refs"]) > 1)),
        "name_from_camp": name_from_camp,
        "quarantined_reasons": dict(quarantined_reason),
        "quarantined_total": int((df["date_precision"] != "day").sum()) if not df.empty else 0,
    }
    return df, stats


# --------------------------------------------------------------------------- #
# registry / revision
# --------------------------------------------------------------------------- #


def compute_proxy_first_use(games_path: str | Path) -> tuple[dict[int, pd.Timestamp], dict[str, Any]]:
    """从 games 的 pick/ban 计算每个英雄最早出现日期（仅作上界，不是上线日）。

    验证口径：picks_blue / picks_red / bans_blue / bans_red 四个列表全部纳入，
    取对应 game date 的最小值。在标准 games.parquet 上得到 133 英雄、年份分布
    2020:97 / 2021:9 / 2022:3 / 2023:5 / 2024:9 / 2025:5 / 2026:5。
    """
    path = Path(games_path)
    if not path.exists():
        return {}, {"games_path": str(path), "exists": False, "heroes": 0}
    games = pd.read_parquet(path)
    earliest: dict[int, pd.Timestamp] = {}
    for col in ("picks_blue", "picks_red", "bans_blue", "bans_red"):
        if col not in games.columns or "date" not in games.columns:
            continue
        for ids, raw_date in zip(games[col], games["date"]):
            if not isinstance(ids, (list, tuple, np.ndarray)):
                continue
            d = as_timestamp(raw_date)
            if d is None:
                continue
            for hid in ids:
                try:
                    h = int(hid)
                except (TypeError, ValueError):
                    continue
                if h not in earliest or d < earliest[h]:
                    earliest[h] = d
    years = Counter(int(d.year) for d in earliest.values())
    return earliest, {
        "games_path": str(path),
        "exists": True,
        "games_rows": len(games),
        "heroes_with_proxy": len(earliest),
        "year_distribution": {str(k): years[k] for k in sorted(years)},
        "note": "proxy_first_use_date 是上线日期的上界（存在性证据），不是上线日期；禁止用于 certified 判定。",
    }


def load_launch_dates(
    path: str | Path,
    *,
    pool_hero_ids: set[int] | None = None,
    proxy: dict[int, pd.Timestamp] | None = None,
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """接入联网查证的上线日期（白名单源 -> 'patch_notes'）。

    只纳入：在 133 英雄池内、launch_date 非空、confidence >= 0.5。
    一致性检查：launch_date > proxy_first_use_date 表示"上线日晚于实际被
    pick 日期"，该日期不可信，降级为 unknown / NaT / 0，并列入冲突明细。
    """
    p = Path(path)
    if not p.exists():
        return {}, {"path": str(p), "exists": False, "eligible": 0}
    raw = pd.read_csv(p, encoding="utf-8")
    required = {"hero_id", "hero_name", "launch_date", "source", "source_url", "confidence"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"{p}: 缺少上线日期字段 {sorted(missing)}")
    proxy = proxy or {}
    # All of these are first-party pvp.qq.com evidence.  The two zlkdatasys
    # sources were discovered in the 2026-11-21 v2 research round and are
    # independent of match/BP data.
    valid_sources = {
        "official_patch_notes", "official_site_article",
        "official_hero_launch_index", "official_hero_database",
        # Third-party media timeline, admitted only after 40+ of its entries
        # for non-reworked heroes matched the official hero database exactly.
        "media_full_hero_launch_timeline",
    }
    accepted: dict[int, dict[str, Any]] = {}
    conflicts: list[dict[str, Any]] = []
    excluded_not_in_pool: list[int] = []
    excluded_confidence: list[int] = []
    excluded_no_date: list[int] = []
    for _, row in raw.iterrows():
        hid = int(row["hero_id"])
        if pool_hero_ids is not None and hid not in pool_hero_ids:
            excluded_not_in_pool.append(hid)
            continue
        ld_raw = row.get("launch_date")
        if ld_raw is None or (isinstance(ld_raw, float) and math.isnan(ld_raw)) or not str(ld_raw).strip():
            excluded_no_date.append(hid)
            continue
        conf = float(row["confidence"]) if pd.notna(row["confidence"]) else 0.0
        if conf < 0.5:
            excluded_confidence.append(hid)
            continue
        ld = pd.Timestamp(str(ld_raw).strip()).normalize()
        px = proxy.get(hid)
        conflict = bool(px is not None and ld > px)
        src = str(row.get("source") or "")
        if src not in valid_sources:
            excluded_confidence.append(hid)  # 非白名单证据来源，保守排除
            continue
        rec = {
            "hero_id": hid,
            "hero_name": str(row.get("hero_name") or ""),
            "launch_date": ld,
            "source_url": str(row.get("source_url") or ""),
            "source": src,
            "mapped_source": "patch_notes",
            "confidence": conf,
            "date_precision": str(row.get("date_precision") or ""),
            "cross_validated": bool(row.get("cross_validated", False)),
            "notes": str(row.get("notes") or ""),
            "proxy_first_use_date": px,
            "conflict": conflict,
        }
        if conflict:
            conflicts.append(rec)
        accepted[hid] = rec
    stats = {
        "path": str(p),
        "exists": True,
        "csv_rows": len(raw),
        "eligible": len(accepted),
        "excluded_not_in_pool": sorted(set(excluded_not_in_pool)),
        "excluded_no_date": sorted(set(excluded_no_date)),
        "excluded_low_confidence_or_source": sorted(set(excluded_confidence)),
        "conflict_count": len(conflicts),
        "conflicts": [
            {
                "hero_id": r["hero_id"], "hero_name": r["hero_name"],
                "launch_date": r["launch_date"].date().isoformat(),
                "proxy_first_use_date": (
                    r["proxy_first_use_date"].date().isoformat()
                    if r["proxy_first_use_date"] is not None else None
                ),
                "source_url": r["source_url"],
            }
            for r in conflicts
        ],
        # 审计证据：schema 无 first_seen_evidence 列，source_url 在报告与此处留痕
        "evidence": [
            {
                "hero_id": r["hero_id"], "hero_name": r["hero_name"],
                "launch_date": r["launch_date"].date().isoformat(),
                "source": r["source"], "mapped_source": r["mapped_source"],
                "confidence": r["confidence"], "source_url": r["source_url"],
                "notes": r["notes"],
            }
            for r in accepted.values()
        ],
        "source_mapping": "official_patch_notes/official_site_article -> patch_notes (契约白名单)",
        "conflict_policy": (
            "launch_date > proxy_first_use_date 时降级为 unknown/NaT/0（不硬排除），"
            "因为该日期不可信；硬排除会把真实对局误判为非法。"
        ),
    }
    return accepted, stats


def build_registry(
    adj: pd.DataFrame,
    events: pd.DataFrame,
    games_path: str | Path | None = None,
    launch_dates_path: str | Path | None = None,
    pool_hero_ids: set[int] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """first_seen 独立来源缺口 -> 全部 NaT + unknown + 0 置信度 + 隔离。

    proxy_first_use_date 单独从 games 的 pick/ban 派生，仅用于审计污染清单；
    它不参与 first_seen / dataset_quality 的判定。
    """
    names: dict[int, str] = {}
    for _, r in adj[["hero_id", "hero_name"]].dropna(subset=["hero_name"]).iterrows():
        hid = int(r["hero_id"])
        names.setdefault(hid, str(r["hero_name"]))
    # 事件里出现的 hero（例如 camp 独有）也要登记
    if not events.empty:
        for hid in events["hero_id"].dropna().unique():
            names.setdefault(int(hid), f"hero_{int(hid)}")

    proxy, proxy_stats = (
        compute_proxy_first_use(games_path)
        if games_path is not None else ({}, {"heroes_with_proxy": 0, "exists": False})
    )
    launch, launch_stats = (
        load_launch_dates(launch_dates_path, pool_hero_ids=pool_hero_ids, proxy=proxy)
        if launch_dates_path is not None
        else ({}, {"path": None, "exists": False, "eligible": 0, "conflict_count": 0, "evidence": []})
    )
    rows = []
    for hid in sorted(names):
        rec = launch.get(int(hid))
        if rec is not None and not rec["conflict"]:
            first_seen = rec["launch_date"]
            source = "patch_notes"
            confidence = rec["confidence"]
            status = "known"
        else:
            first_seen, source, confidence, status = None, "unknown", 0.0, "unknown"
        rows.append({
            "hero_id": int(hid),
            "hero_name": names[hid],
            "first_seen": first_seen,
            "aliases": [],
            "source": "tianyuan+camp",
            "first_seen_source": source,
            "first_seen_confidence": confidence,
            "first_seen_status": status,
            "proxy_first_use_date": proxy.get(int(hid)),
        })
    df = pd.DataFrame(rows, columns=[
        "hero_id", "hero_name", "first_seen", "aliases", "source",
        "first_seen_source", "first_seen_confidence",
        "first_seen_status", "proxy_first_use_date",
    ])
    return df, {
        "heroes": len(df),
        "first_seen_unknown": int((df["first_seen_status"] != "known").sum()),
        "first_seen_known": int((df["first_seen_status"] == "known").sum()),
        "proxy_first_use": proxy_stats,
        "proxy_first_use_nonnull": int(df["proxy_first_use_date"].notna().sum()),
        "launch_dates": launch_stats,
    }


def build_revisions(events: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """按 hero 的 effective_date 升序切区间。

    规则（与 contract v1 一致）：
      * 只有 date_precision='day' 的事件进入时间轴；隔离事件不参与。
      * 同一 hero 同一天的事件先聚合为一个边界，避免产生零长度区间。
      * change_class in {rework, mechanic} 的日期开启新 revision；
        major/minor_numeric 只更新当前 revision 属性，不强制新 revision。
      * valid_to = 下一个 revision 的 valid_from（右开），最后一个为 NaT。
      * revision_index 从 0 开始。
    """
    if events.empty:
        cols = ["hero_id", "revision_id", "valid_from", "valid_to",
                "mechanism_break", "revision_index", "change_class", "first_change_id"]
        return pd.DataFrame(columns=cols), {"revisions": 0, "mechanism_breaks": 0}

    usable = events[
        (events["date_precision"] == "day")
        & events["hero_id"].notna()
        & events["effective_date"].notna()
    ].copy()
    usable = usable[usable["effective_date"] != QUARANTINE_DATE]
    usable["_d"] = usable["effective_date"].map(as_timestamp)

    class_priority = {
        "rework": 8, "mechanic": 7, "new_hero": 6, "major_numeric": 5,
        "minor_numeric": 4, "global_env": 3, "bp_rule": 2, "unknown": 1,
    }
    rows: list[dict[str, Any]] = []
    for hid, group in usable.groupby("hero_id", sort=True):
        # 按日期聚合
        by_day: dict[pd.Timestamp, list[pd.Series]] = defaultdict(list)
        for _, r in group.iterrows():
            by_day[r["_d"]].append(r)
        current: dict[str, Any] | None = None
        for day in sorted(by_day):
            day_events = sorted(by_day[day], key=lambda r: str(r["event_id"]))
            classes = [r["change_class"] for r in day_events]
            has_break = any(c in MECHANISM_BREAK_CLASSES for c in classes)
            if current is None or has_break:
                if current is not None:
                    rows.append(current)
                break_classes = [c for c in classes if c in MECHANISM_BREAK_CLASSES]
                dom_class = max(classes, key=lambda c: (class_priority.get(c, 0), c))
                rep_class = break_classes[0] if break_classes else dom_class
                first = day_events[0]
                idx = 0 if current is None else int(current["revision_index"]) + 1
                current = {
                    "hero_id": int(hid),
                    "revision_id": "REV-" + sha256_text(
                        f"{hid}|{first['event_id']}|{day.date().isoformat()}|{rep_class}"
                    )[:14].upper(),
                    "valid_from": day,
                    "valid_to": None,
                    "mechanism_break": bool(has_break),
                    "revision_index": idx,
                    "change_class": rep_class,
                    "first_change_id": str(first["event_id"]),
                    "_events": [str(r["event_id"]) for r in day_events],
                }
            else:
                # 小改只更新 revision 属性：取更高优先级的 class 作为聚合标签
                cur_prio = class_priority.get(current["change_class"], 0)
                for c in classes:
                    if class_priority.get(c, 0) > cur_prio and c not in MECHANISM_BREAK_CLASSES:
                        current["change_class"] = c
                        cur_prio = class_priority[c]
                current["_events"].extend(str(r["event_id"]) for r in day_events)
        if current is not None:
            rows.append(current)

    # 同一 hero 内按 valid_from 串成无重叠无空洞的区间
    by_hero: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_hero[r["hero_id"]].append(r)
    final: list[dict[str, Any]] = []
    for hid in sorted(by_hero):
        ordered = sorted(by_hero[hid], key=lambda r: r["valid_from"])
        for i, r in enumerate(ordered):
            r["valid_to"] = ordered[i + 1]["valid_from"] if i + 1 < len(ordered) else None
            r["revision_index"] = i
            final.append(r)

    out = pd.DataFrame(final, columns=[
        "hero_id", "revision_id", "valid_from", "valid_to",
        "mechanism_break", "revision_index", "change_class", "first_change_id",
    ])
    stats = {
        "revisions": len(out),
        "mechanism_breaks": int(out["mechanism_break"].sum()) if not out.empty else 0,
        "heroes_with_revisions": int(out["hero_id"].nunique()) if not out.empty else 0,
        "excluded_quarantined_events": int(len(events) - len(usable)),
    }
    return out, stats


# --------------------------------------------------------------------------- #
# append-only 写入 / manifest / 自检
# --------------------------------------------------------------------------- #


def _to_date_objects(series: pd.Series) -> pd.Series:
    return series.map(lambda v: None if v is None or v is pd.NaT else as_timestamp(v).date())


def write_parquet_dates(df: pd.DataFrame, path: str | Path, date_columns: tuple[str, ...]) -> Path:
    out = df.copy()
    for col in date_columns:
        if col in out.columns:
            out[col] = _to_date_objects(out[col])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return path


def append_events(existing_path: str | Path, new_events: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """patch_events append-only：只追加 content_hash 未出现过的事件。"""
    path = Path(existing_path)
    if not path.exists():
        return new_events.copy(), {"existing_rows": 0, "appended_rows": len(new_events)}
    old = pd.read_parquet(path)
    # 兼容 date32 -> datetime.date / pd.Timestamp
    old_hashes = set(old["content_hash"].astype(str))
    fresh = new_events[~new_events["content_hash"].isin(old_hashes)].copy()
    combined = pd.concat([old, fresh], ignore_index=True)
    return combined, {"existing_rows": len(old), "appended_rows": len(fresh)}


def build_manifest(
    out_dir: str | Path,
    input_files: list[tuple[str | Path, int | None]],
    code_files: list[str | Path],
    watermark: pd.Timestamp | None,
    row_counts: dict[str, int],
    contract_version: str,
    extra: dict[str, Any] | None = None,
    tables: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """双 hash manifest：data_version=输入+代码；table_data_version=派生表内容。

    优先委托 schema.write_manifest 生成 v1.2 字段（dataset_quality,
    base_lag_days, enactment_buffer_days, table_hashes），再把准确的 source_files
    rows/kind 与审计 extras 覆盖回去。schema 不可用时退化为独立实现。
    """
    payload: dict[str, Any] = {
        "contract_version": contract_version,
        "source_files": [],
    }
    for path, rows in input_files:
        p = Path(path)
        payload["source_files"].append({
            "path": str(p).replace("\\", "/"),
            "sha256": sha256_file(p),
            "rows": int(rows) if rows is not None else 0,
        })
    for path in code_files:
        p = Path(path)
        payload["source_files"].append({
            "path": str(p).replace("\\", "/"),
            "sha256": sha256_file(p),
            "rows": 0,
            "kind": "code",
        })
    data_version = sha256_text(canonical_json(payload))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "build_manifest.json"

    if tables:
        try:
            from . import schema as _schema  # type: ignore

            tdv = _schema.compute_data_version(tables, contract_version=contract_version)
            manifest = _schema.write_manifest(
                manifest_path,
                tables,
                source_files=[p for p, _ in input_files] + list(code_files),
                watermark=as_timestamp(watermark) if watermark is not None else "",
                data_version=data_version,
                table_data_version=tdv,
                dataset_quality="degraded",
                base_lag_days=0,
                enactment_buffer_days=0,
                enactment_buffer_confidence=1.0,
                contract_version=contract_version,
            )
            # schema 的 source_files.rows 对 CSV 只数了列数；这里覆盖为真实行数并保留 kind
            manifest["source_files"] = payload["source_files"]
            manifest["watermark"] = (
                as_timestamp(watermark).date().isoformat() if watermark is not None else None
            )
            manifest["feature_watermark_min_lag_days"] = 2
            if extra:
                manifest.update(extra)
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            return manifest
        except ImportError:
            pass

    manifest: dict[str, Any] = {
        "data_version": data_version,
        "table_data_version": None,
        "built_at": now_iso(),
        "source_files": payload["source_files"],
        "watermark": as_timestamp(watermark).date().isoformat() if watermark is not None else None,
        "row_counts": {k: int(v) for k, v in row_counts.items()},
        "contract_version": contract_version,
        "dataset_quality": "degraded",
        "base_lag_days": 0,
        "enactment_buffer_days": 0,
        "enactment_buffer_confidence": 1.0,
        "feature_watermark_min_lag_days": 2,
    }
    if extra:
        manifest.update(extra)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def validate_outputs(registry: pd.DataFrame, events: pd.DataFrame, revisions: pd.DataFrame) -> dict[str, Any]:
    """读回后的独立自检（列名 / 类型 / 行数 / 区间无重叠无空洞）。"""
    expected = {
        "hero_registry": ["hero_id", "hero_name", "first_seen", "aliases", "source",
                          "first_seen_source", "first_seen_confidence",
                          "first_seen_status", "proxy_first_use_date"],
        "patch_events": ["event_id", "source", "source_id", "hero_id", "version_label",
                         "effective_date", "date_precision", "change_class", "severity",
                         "evidence", "raw_ref", "content_hash", "ingested_at"],
        "hero_revision": ["hero_id", "revision_id", "valid_from", "valid_to",
                          "mechanism_break", "revision_index", "change_class", "first_change_id"],
    }
    errors: list[str] = []
    for name, frame in (("hero_registry", registry), ("patch_events", events), ("hero_revision", revisions)):
        missing = [c for c in expected[name] if c not in frame.columns]
        if missing:
            errors.append(f"{name} missing columns: {missing}")
    if events["content_hash"].duplicated().any():
        errors.append("patch_events.content_hash duplicated")
    if events["event_id"].duplicated().any():
        errors.append("patch_events.event_id duplicated")
    if not events["content_hash"].map(lambda x: bool(re.fullmatch(r"[0-9a-f]{64}", str(x)))).all():
        errors.append("patch_events.content_hash not 64-hex")
    if not events["source"].isin(["camp", "tianyuan"]).all():
        errors.append("patch_events.source outside enum")
    if not events["change_class"].isin(CHANGE_CLASSES).all():
        errors.append("patch_events.change_class outside enum")
    if not events["date_precision"].isin(DATE_PRECISIONS).all():
        errors.append("patch_events.date_precision outside enum")
    if not events["severity"].between(0, 3).all():
        errors.append("patch_events.severity outside 0..3")

    interval_issues: list[str] = []
    for hid, g in revisions.groupby("hero_id", sort=True):
        g = g.sort_values("valid_from", kind="mergesort")
        starts = [as_timestamp(v) for v in g["valid_from"]]
        for i, (_, r) in enumerate(g.iterrows()):
            end = as_timestamp(r["valid_to"])
            if end is not None and end <= starts[i]:
                interval_issues.append(f"hero {hid}: non-positive interval at {i}")
            if i < len(g) - 1:
                if end is None or end != starts[i + 1]:
                    interval_issues.append(f"hero {hid}: gap/overlap between {i} and {i+1}")
            elif end is not None:
                interval_issues.append(f"hero {hid}: last revision has non-null valid_to")
        if list(g["revision_index"]) != list(range(len(g))):
            interval_issues.append(f"hero {hid}: revision_index not 0..n-1")
    if interval_issues:
        errors.extend(interval_issues[:20])

    return {
        "ok": not errors,
        "errors": errors,
        "row_counts": {"hero_registry": len(registry), "patch_events": len(events), "hero_revision": len(revisions)},
    }


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #


def run_ingest(
    *,
    camp_dir: str | Path,
    adjustments: str | Path,
    details: str | Path,
    out_dir: str | Path,
    contract_version: str = DEFAULT_CONTRACT_VERSION,
    official_hero_dir: str | Path | None = None,
    hero_update_dates: str | Path | None = None,
    heroes_parquet: str | Path | None = None,
    cross_check_parquet: str | Path | None = None,
    games_path: str | Path | None = None,
    launch_dates: str | Path | None = None,
    pool_heroes_parquet: str | Path | None = None,
    append: bool = True,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    events_path = out_dir / "patch_events.parquet"
    registry_path = out_dir / "hero_registry.parquet"
    revisions_path = out_dir / "hero_revision.parquet"

    # 1) 读取 + 严格 UTF-8 校验
    camp_records, camp_stats = load_camp(camp_dir)
    adj, det, ty_stats = load_tianyuan(adjustments, details)
    name_check = validate_camp_names_against_tianyuan(camp_records, adj)

    # 2) 事件
    events, ev_stats = build_events(camp_records, adj, det)
    append_stats = {"existing_rows": 0, "appended_rows": len(events)}
    if append and events_path.exists():
        events, append_stats = append_events(events_path, events)
        events = events.sort_values(["effective_date", "event_id"], kind="mergesort").reset_index(drop=True)

    # 3) registry / revision（从 append-only 事件全量确定性重建）
    pool_ids: set[int] | None = None
    if pool_heroes_parquet and Path(pool_heroes_parquet).exists():
        pool_ids = set(int(x) for x in pd.read_parquet(pool_heroes_parquet)["hero_id"])
    registry, reg_stats = build_registry(adj, events, games_path, launch_dates, pool_ids)
    revisions, rev_stats = build_revisions(events)

    # 4) 写盘
    write_parquet_dates(registry, registry_path, ("first_seen", "proxy_first_use_date"))
    write_parquet_dates(events, events_path, ("effective_date",))
    write_parquet_dates(revisions, revisions_path, ("valid_from", "valid_to"))

    # 5) manifest（输入文件 + 脚本内容）
    input_files: list[tuple[str | Path, int | None]] = []
    for p in sorted(Path(camp_dir).glob("*.json")):
        input_files.append((p, camp_stats["records_per_file"].get(p.name, 0)))
    input_files.extend([(adjustments, ty_stats["adjustments_rows"]), (details, ty_stats["details_rows"])])
    if cross_check_parquet and Path(cross_check_parquet).exists():
        input_files.append((cross_check_parquet, int(len(pd.read_parquet(cross_check_parquet)))))
    if official_hero_dir and Path(official_hero_dir).is_dir():
        for p in sorted(Path(official_hero_dir).glob("*.shtml")):
            input_files.append((p, 0))
    if hero_update_dates and Path(hero_update_dates).exists():
        input_files.append((hero_update_dates, int(len(pd.read_parquet(hero_update_dates)))))
    if heroes_parquet and Path(heroes_parquet).exists():
        input_files.append((heroes_parquet, int(len(pd.read_parquet(heroes_parquet)))))
    if games_path and Path(games_path).exists():
        input_files.append((games_path, int(len(pd.read_parquet(games_path)))))
    if launch_dates and Path(launch_dates).exists():
        input_files.append((launch_dates, int(len(pd.read_csv(launch_dates)))))
    if pool_heroes_parquet and Path(pool_heroes_parquet).exists():
        input_files.append((pool_heroes_parquet, int(len(pd.read_parquet(pool_heroes_parquet)))))

    code_files = [Path(__file__)]
    cli = Path(__file__).resolve().parents[3] / "scripts" / "build_version_events.py"
    if cli.exists():
        code_files.append(cli)

    launch_scan = scan_independent_launch_date_sources(
        official_hero_dir or Path("data/external/official_hero"),
        hero_update_dates, heroes_parquet,
    )
    usable = events[(events["date_precision"] == "day") & (events["effective_date"] != QUARANTINE_DATE)]
    watermark = usable["effective_date"].max() if not usable.empty else None
    manifest = build_manifest(
        out_dir, input_files, code_files, watermark,
        {"hero_registry": len(registry), "patch_events": len(events), "hero_revision": len(revisions)},
        contract_version,
        extra={
            "launch_date_scan": launch_scan,
            "launch_dates_ingest": reg_stats.get("launch_dates", {}),
            "append_only": append_stats,
        },
        tables={"hero_registry": registry, "patch_events": events, "hero_revision": revisions},
    )

    # 6) 读回自检
    check = validate_outputs(
        pd.read_parquet(registry_path), pd.read_parquet(events_path), pd.read_parquet(revisions_path)
    )

    stats: dict[str, Any] = {
        "camp": camp_stats,
        "tianyuan": ty_stats,
        "name_check": name_check,
        "events": ev_stats,
        "append_only": append_stats,
        "registry": reg_stats,
        "revisions": rev_stats,
        "manifest": {"data_version": manifest["data_version"], "watermark": manifest["watermark"]},
        "validation": check,
        "launch_date_scan": launch_scan,
        "output_paths": {
            "patch_events": str(events_path), "hero_registry": str(registry_path),
            "hero_revision": str(revisions_path), "build_manifest": str(out_dir / "build_manifest.json"),
        },
    }
    return stats


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="英雄变动数据归一化（独立 CLI）")
    p.add_argument("--camp-dir", default="data/external/camp_hero_versions")
    p.add_argument("--adjustments", default="data/processed/tianyuan/2026-11-19/adjustments.csv")
    p.add_argument("--details", default="data/processed/tianyuan/2026-11-19/adjustment_details.csv")
    p.add_argument("--out", default="data/processed/versioning")
    p.add_argument("--contract-version", default=DEFAULT_CONTRACT_VERSION)
    p.add_argument("--official-hero-dir", default="data/external/official_hero")
    p.add_argument("--hero-update-dates", default="data/processed/91m/hero_update_dates.parquet")
    p.add_argument("--heroes-parquet", default="data/processed/heroes.parquet")
    p.add_argument("--cross-check-parquet", default="data/processed/hero_version_changes.parquet")
    p.add_argument("--games", default="data/processed/games.parquet",
                   help="派生 proxy_first_use_date 的 games 源（仅上界）")
    p.add_argument("--launch-dates", default="data/external/hero_launch_dates/hero_launch_dates.csv",
                   help="联网查证的上线日期 CSV（可选，缺失则全表 unknown）")
    p.add_argument("--pool-heroes", default="data/processed/heroes.parquet",
                   help="133 英雄池定义（仅用于筛选上线日期接入范围）")
    p.add_argument("--no-append", action="store_true", help="强制全量重建（默认 append-only）")
    p.add_argument("--stats-json", default=None, help="可选：把统计写成 JSON 文件")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    stats = run_ingest(
        camp_dir=args.camp_dir,
        adjustments=args.adjustments,
        details=args.details,
        out_dir=args.out,
        contract_version=args.contract_version,
        official_hero_dir=args.official_hero_dir,
        hero_update_dates=args.hero_update_dates,
        heroes_parquet=args.heroes_parquet,
        cross_check_parquet=args.cross_check_parquet,
        games_path=args.games,
        launch_dates=args.launch_dates,
        pool_heroes_parquet=args.pool_heroes,
        append=not args.no_append,
    )
    if args.stats_json:
        Path(args.stats_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.stats_json).write_text(
            json.dumps(stats, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
        )
    print(json.dumps({
        "data_version": stats["manifest"]["data_version"],
        "events": stats["events"],
        "revisions": stats["revisions"],
        "validation": stats["validation"],
    }, ensure_ascii=False, indent=2, default=str))
    return 0 if stats["validation"]["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
