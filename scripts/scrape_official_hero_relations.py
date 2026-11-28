"""Collect official hero relations and ability bars from pvp.qq.com.

The 官网 hero page (``https://pvp.qq.com/web201605/herodetail/<ename>.shtml``)
is a static GBK HTML page and is the only public source for three things the
Camp app does not expose:

* ``英雄关系``: 最佳搭档 / 压制英雄 / 被压制英雄, 2-3 heroes each, with the
  official one-line rationale for every edge;
* ``能力条``: 生存能力 / 攻击伤害 / 技能效果 / 上手难度 as bar widths (%);
* 称号 + 定位 + 技能 (name / cooldown / cost / description).

The page is keyed by numeric hero id, so no name->slug table is needed;
``js/herolist.json`` supplies ``id_name``, ``title``, ``hero_type`` and the
official lane slots.

Outputs (one line per hero, resume-friendly):

* ``data/external/official_hero/<id>.shtml``  raw page dump
* ``data/processed/official_hero_relations.jsonl`` parsed records
* ``data/kb/hero_relations_official.csv`` one row per relation edge
* ``data/kb/hero_abilities_official.csv`` one row per hero (ability bars)
* ``reports/official_hero_relations.json`` run report

Example::

    python scripts/scrape_official_hero_relations.py --hero-ids 138
    python scripts/scrape_official_hero_relations.py --sleep 0.4
"""

from __future__ import annotations

import argparse
import html as html_lib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HEROES = ROOT / "data/processed/heroes.parquet"
ROLES_KB = ROOT / "data/kb/hero_roles_133.csv"
OUT_DEFAULT = ROOT / "data/processed/official_hero_relations.jsonl"
REL_CSV_DEFAULT = ROOT / "data/kb/hero_relations_official.csv"
ABILITY_CSV_DEFAULT = ROOT / "data/kb/hero_abilities_official.csv"
REPORT_DEFAULT = ROOT / "reports/official_hero_relations.json"
RAW_DEFAULT = ROOT / "data/external/official_hero"
HEROLIST_URL = "https://pvp.qq.com/web201605/js/herolist.json"
DETAIL_URL = "https://pvp.qq.com/web201605/herodetail/{slug}.shtml"

# herolist.json ``hero_type`` -> 官方定位
HERO_TYPE = {1: "战士", 2: "法师", 3: "坦克", 4: "刺客", 5: "射手", 6: "辅助"}
# herolist.json ``roles`` slot id -> 分路
ROLE_SLOT = {1: "对抗路", 2: "中路", 3: "发育路", 4: "打野", 5: "游走"}
RELATION_LABELS = {
    "最佳搭档": "partner",
    "压制英雄": "counters",
    "被压制英雄": "countered_by",
}
BAR_LABELS = ("生存能力", "攻击伤害", "技能效果", "上手难度")
REL_ID_RE = re.compile(r'data-src="(\d+)"|href="(\d+)\.shtml"|heroimg/(\d+)/')
TAG_RE = re.compile(r"<[^>]+>")


def _clean(text: str) -> str:
    text = re.sub(r"<br\s*/?>", " ", text or "", flags=re.IGNORECASE)
    text = TAG_RE.sub("", text)
    return re.sub(r"\s+", " ", html_lib.unescape(text)).strip()


def fetch(url: str, attempts: int = 3, timeout: int = 30) -> bytes:
    """Return raw bytes; decoding is per-endpoint (pages are GBK, JSON is UTF-8)."""
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
                    ),
                    "Referer": "https://pvp.qq.com/web201605/herolist.shtml",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise
            last = exc
            time.sleep(1.0 * (attempt + 1))
        except Exception as exc:  # noqa: BLE001 - network flakes are expected
            last = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"fetch failed: {url}: {last}")


def detail_urls(hero_id: int, meta: dict | None) -> list[str]:
    """New heroes resolve only through their pinyin slug; old ones also by id."""
    urls: list[str] = []
    slug = (meta or {}).get("id_name")
    if slug:
        urls.append(DETAIL_URL.format(slug=slug))
    urls.append(DETAIL_URL.format(slug=hero_id))
    return urls


def fetch_page(hero_id: int, meta: dict | None) -> tuple[str, str]:
    """Fetch the detail page, trying the slug URL before the numeric one."""
    last: Exception | None = None
    for url in detail_urls(hero_id, meta):
        try:
            return fetch(url).decode("gbk", "replace"), url
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
            last = exc
        except Exception as exc:  # noqa: BLE001
            last = exc
    raise RuntimeError(f"detail page unavailable for {hero_id}: {last}")


def load_herolist(path: Path) -> dict[int, dict]:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = json.loads(fetch(HEROLIST_URL).decode("utf-8", "replace"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return {int(h["ename"]): h for h in data}


def parse_relations(html: str) -> dict[str, list[dict]]:
    """Split the 英雄关系 box into its three labelled sections."""
    marker = "英雄关系</h3>"
    if marker not in html:
        return {v: [] for v in RELATION_LABELS.values()}
    block = html[html.index(marker) :]
    for end in ('class="equip rs fl"', "英雄关系 E"):
        if end in block:
            block = block[: block.index(end)]
            break

    # Tabs give the section order; the older layout repeats the label in each
    # section header, the newer one only renders it in the tab strip.
    tabs: list[str] = []
    tab_match = re.search(r'class="hero-hd">(.*?)</ul>', block, re.DOTALL)
    if tab_match:
        tabs = [_clean(x) for x in re.findall(r"<li[^>]*>(.*?)</li>", tab_match.group(1), re.DOTALL)]
        tabs = [t for t in tabs if t]

    section_re = re.compile(r'<div class="hero-info(?: l info)?"')
    starts = [m.start() for m in section_re.finditer(block)]
    out: dict[str, list[dict]] = {v: [] for v in RELATION_LABELS.values()}
    for pos, start in enumerate(starts):
        chunk = block[start : starts[pos + 1] if pos + 1 < len(starts) else len(block)]
        label_match = re.search(r'class="hero-f1 fl"><i class="[^"]*"></i>(.*?)</div>', chunk)
        label = _clean(label_match.group(1)) if label_match else (tabs[pos] if pos < len(tabs) else "")
        key = RELATION_LABELS.get(label)
        if not key:
            continue
        # Older pages lazy-load the avatar (data-src), some eagerly render
        # ``heroimg/<id>/`` and skip data-src entirely, so accept all three.
        ids: list[int] = []
        for match in REL_ID_RE.finditer(chunk):
            other_id = int(next(g for g in match.groups() if g))
            if other_id not in ids:
                ids.append(other_id)
        notes = [_clean(p) for p in re.findall(r"<p[^>]*>(.*?)</p>", chunk, re.DOTALL)]
        notes = [n for n in notes if n]
        for rank, other_id in enumerate(ids, 1):
            note = notes[rank - 1] if rank - 1 < len(notes) else ""
            out[key].append({"rank": rank, "hero_id": other_id, "note": note})
    return out


def parse_skills(html: str) -> list[dict]:
    names = [_clean(x) for x in re.findall(r'<p class="skill-name">\s*<b>(.*?)</b>', html, re.DOTALL)]
    meta = re.findall(
        r'<p class="skill-name">\s*<b>.*?</b><span>(.*?)</span><span>(.*?)</span>', html, re.DOTALL
    )
    descs = [_clean(x) for x in re.findall(r'<p class="skill-desc">(.*?)</p>', html, re.DOTALL)]
    skills: list[dict] = []
    for idx, name in enumerate(names):
        if not name:
            continue
        cooldown, cost = ("", "")
        if idx < len(meta):
            cooldown = _clean(meta[idx][0]).replace("冷却值：", "")
            cost = _clean(meta[idx][1]).replace("消耗：", "")
        skills.append(
            {
                "slot": idx,
                "name": name,
                "cooldown": cooldown,
                "cost": cost,
                "desc": descs[idx] if idx < len(descs) else "",
            }
        )
    return skills


def parse_page(html: str, hero_id: int, meta: dict | None, source_url: str = "") -> dict:
    name_match = re.search(r'<h2 class="cover-name">(.*?)</h2>', html, re.DOTALL)
    title_match = re.search(r'<h3 class="cover-title">(.*?)</h3>', html, re.DOTALL)

    bars: dict[str, int] = {}
    for label, width in re.findall(
        r'<em class="cover-list-text fl">(.*?)</em>\s*'
        r'<span class="cover-list-bar[^"]*"><b class="icon"></b>'
        r'<i class="ibar" style="width:(\d+)%"',
        html,
        re.DOTALL,
    ):
        label = _clean(label)
        if label in BAR_LABELS:
            bars[label] = int(width)

    hero_type = int(meta.get("hero_type") or 0) if meta else 0

    return {
        "hero_id": hero_id,
        "hero_name": _clean(name_match.group(1)) if name_match else None,
        "title": _clean(title_match.group(1)) if title_match else None,
        "official_role": HERO_TYPE.get(hero_type),
        "id_name": (meta or {}).get("id_name"),
        "release_date": (meta or {}).get("time"),
        "abilities": {label: {"percent": bars.get(label), "score_10": round(bars[label] / 10, 1)} for label in BAR_LABELS},
        "skills": parse_skills(html),
        "relations": parse_relations(html),
        "source_url": source_url or DETAIL_URL.format(slug=hero_id),
    }


def strip_name_prefix(note: str, name: str) -> str:
    """The newer layout prefixes each note with ``名字：`` instead of a card title."""
    if not name:
        return note
    for sep in ("：", ":"):
        prefix = f"{name}{sep}"
        if note.startswith(prefix):
            return note[len(prefix) :].strip()
    return note


def build_tables(records: list[dict], name_by_id: dict[int, str], role_by_id: dict[int, str]):
    rel_rows: list[dict] = []
    ability_rows: list[dict] = []
    for rec in records:
        hero_id = int(rec["hero_id"])
        bars = rec.get("abilities") or {}
        ability_rows.append(
            {
                "hero_id": hero_id,
                "hero_name": rec.get("hero_name") or name_by_id.get(hero_id, ""),
                "title": rec.get("title", ""),
                "official_role": rec.get("official_role") or "",
                "release_date": rec.get("release_date") or "",
                **{label: (bars.get(label) or {}).get("percent") for label in BAR_LABELS},
                "skill_names": "|".join(s["name"] for s in rec.get("skills") or []),
                "source_url": rec.get("source_url", ""),
                "captured_at": rec.get("captured_at", ""),
            }
        )
        for relation, rows in (rec.get("relations") or {}).items():
            for row in rows:
                other_id = int(row["hero_id"])
                other_name = name_by_id.get(other_id, "")
                rel_rows.append(
                    {
                        "hero_id": hero_id,
                        "hero_name": rec.get("hero_name") or name_by_id.get(hero_id, ""),
                        "relation": relation,
                        "rank": row["rank"],
                        "other_id": other_id,
                        "other_name": other_name,
                        "other_role": role_by_id.get(other_id, ""),
                        "note": strip_name_prefix(row.get("note", ""), other_name),
                        "source_url": rec.get("source_url", ""),
                        "captured_at": rec.get("captured_at", ""),
                    }
                )
    rel_df = pd.DataFrame(rel_rows)
    ability_df = pd.DataFrame(ability_rows)
    if not rel_df.empty:
        rel_df = rel_df.sort_values(["hero_id", "relation", "rank"]).reset_index(drop=True)
    if not ability_df.empty:
        ability_df = ability_df.sort_values("hero_id").reset_index(drop=True)
    return rel_df, ability_df


def load_existing(path: Path) -> dict[int, dict]:
    done: dict[int, dict] = {}
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except Exception:  # noqa: BLE001, S112 - tolerate a truncated last line
            continue
        if rec.get("hero_id") is not None:
            done[int(rec["hero_id"])] = rec
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hero-ids", type=int, nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sleep", type=float, default=0.4)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--relations-csv", type=Path, default=REL_CSV_DEFAULT)
    parser.add_argument("--abilities-csv", type=Path, default=ABILITY_CSV_DEFAULT)
    parser.add_argument("--report", type=Path, default=REPORT_DEFAULT)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DEFAULT)
    parser.add_argument("--no-raw", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--rebuild-only", action="store_true")
    parser.add_argument(
        "--reparse",
        action="store_true",
        help="re-parse the saved raw pages instead of fetching (after parser fixes)",
    )
    args = parser.parse_args()

    name_by_id: dict[int, str] = {}
    role_by_id: dict[int, str] = {}
    if ROLES_KB.exists():
        kb = pd.read_csv(ROLES_KB, encoding="utf-8-sig")
        name_by_id = dict(zip(kb["hero_id"].astype(int), kb["hero_name"].astype(str)))
        role_by_id = dict(zip(kb["hero_id"].astype(int), kb["default_role"].astype(str)))
    elif HEROES.exists():
        heroes = pd.read_parquet(HEROES).drop_duplicates("hero_id")
        name_by_id = dict(zip(heroes["hero_id"].astype(int), heroes["hero_name"].astype(str)))
        role_by_id = dict(zip(heroes["hero_id"].astype(int), heroes["role"].astype(str)))

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    herolist_path = args.raw_dir / "herolist.json"
    herolist = load_herolist(herolist_path)

    existing = load_existing(args.out)
    targets = sorted(herolist)
    if args.hero_ids:
        targets = [h for h in targets if h in set(args.hero_ids)]
    if args.limit:
        targets = targets[: args.limit]

    failures: list[dict] = []
    captured_at = datetime.now().isoformat(timespec="seconds")
    fetched = 0

    if args.reparse:
        raw_pages = sorted(
            (p for p in args.raw_dir.glob("*.shtml") if p.stem.isdigit()),
            key=lambda p: int(p.stem),
        )
        reparsed: dict[int, dict] = {}
        for path in raw_pages:
            hero_id = int(path.stem)
            meta = herolist.get(hero_id, {})
            rec = parse_page(path.read_text(encoding="utf-8"), hero_id, meta, detail_urls(hero_id, meta)[0])
            rec["captured_at"] = captured_at
            if not all(rec["relations"].values()):
                failures.append(
                    {
                        "hero_id": hero_id,
                        "hero_name": rec.get("hero_name"),
                        "error": f"empty_relations={[k for k, v in rec['relations'].items() if not v]}",
                    }
                )
            reparsed[hero_id] = rec
        with args.out.open("w", encoding="utf-8") as out:
            for hero_id in sorted(reparsed):
                out.write(json.dumps(reparsed[hero_id], ensure_ascii=False) + "\n")
        existing = reparsed
        fetched = len(reparsed)
        print(f"[reparse] {len(reparsed)} raw pages, {len(failures)} without relations", flush=True)

    if not args.rebuild_only and not args.reparse:
        with args.out.open("a", encoding="utf-8") as out:
            for idx, hero_id in enumerate(targets, 1):
                if args.resume and hero_id in existing:
                    continue
                meta = herolist.get(hero_id, {})
                expected = meta.get("cname") or name_by_id.get(hero_id, "")
                try:
                    page, source_url = fetch_page(hero_id, meta)
                except Exception as exc:  # noqa: BLE001
                    failures.append({"hero_id": hero_id, "hero_name": expected, "error": str(exc)})
                    print(f"[{idx}/{len(targets)}] FAIL {hero_id} {expected}: {exc}", flush=True)
                    continue

                if not args.no_raw:
                    (args.raw_dir / f"{hero_id}.shtml").write_text(page, encoding="utf-8")

                rec = parse_page(page, hero_id, meta, source_url)
                rec["captured_at"] = captured_at
                rec["hero_name"] = rec["hero_name"] or expected
                if expected and rec["hero_name"] != expected:
                    rec["page_hero_name_mismatch"] = expected

                missing = [label for label in BAR_LABELS if rec["abilities"][label]["percent"] is None]
                empty_rel = [k for k, v in rec["relations"].items() if not v]
                if missing or len(empty_rel) == 3:
                    failures.append(
                        {
                            "hero_id": hero_id,
                            "hero_name": expected,
                            "error": f"missing_bars={missing} empty_relations={empty_rel}",
                        }
                    )
                    print(
                        f"[{idx}/{len(targets)}] PARTIAL {hero_id} {expected}: "
                        f"bars_missing={missing} rel_empty={empty_rel}",
                        flush=True,
                    )
                    continue

                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                existing[hero_id] = rec
                fetched += 1
                print(
                    f"[{idx}/{len(targets)}] {hero_id} {expected}: "
                    f"bars={[rec['abilities'][b]['percent'] for b in BAR_LABELS]} "
                    f"rel={ {k: len(v) for k, v in rec['relations'].items()} }",
                    flush=True,
                )
                time.sleep(args.sleep)

    records = [existing[k] for k in sorted(existing)]
    rel_df, ability_df = build_tables(records, name_by_id, role_by_id)
    args.relations_csv.parent.mkdir(parents=True, exist_ok=True)
    rel_df.to_csv(args.relations_csv, index=False, encoding="utf-8-sig")
    ability_df.to_csv(args.abilities_csv, index=False, encoding="utf-8-sig")

    report = {
        "source": "王者荣耀官网英雄详情 pvp.qq.com/web201605/herodetail/<id>.shtml",
        "captured_at": captured_at,
        "targets": len(targets),
        "fetched_this_run": fetched,
        "records_total": len(records),
        "relation_rows": len(rel_df),
        "heroes_without_local_role": sorted(
            {int(i) for i in rel_df["other_id"] if int(i) not in name_by_id}
        )
        if not rel_df.empty
        else [],
        "failed": failures,
        "out": str(args.out),
        "relations_csv": str(args.relations_csv),
        "abilities_csv": str(args.abilities_csv),
        "raw_dir": None if args.no_raw else str(args.raw_dir),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("targets", "fetched_this_run", "records_total", "relation_rows", "failed")}, ensure_ascii=False, indent=2), flush=True)
    if failures:
        sys.exit(0)


if __name__ == "__main__":
    main()
