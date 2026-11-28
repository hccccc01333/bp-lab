"""Crawl 王者营地 巅峰赛 2100-2500 match BP data and publish to a private repo.

Target repo is private; its address is supplied via --repo / $PEAK_DATA_REPO
and is not hard-coded here.

ONLY match data is uploaded:
    players/<roleId>/bp.csv   normalized per-game BP records
    raw/<roleId>.zip          raw battle_*.json archives (--include-raw)

Leaderboards, hero-version files and other auxiliary data are NOT uploaded.

Flow
----
1. (unless --skip-crawl) run scrape_camp_peak.py (needed as batch input) and
   scrape_camp_batch.py; the leaderboard itself is never committed.
2. copy bp.csv (and optionally zipped raw battle JSON) into the local clone.
3. write a deterministic MANIFEST.json.
4. git add / commit / push (idempotent: no changes -> no commit).

SECURITY: credentials (.secrets/, any path containing auth/token/secret) are
never copied or committed; two guards abort if such a path appears.

Usage
-----
    python scripts/crawl_and_upload_peak_bp.py --max-players 30 --sleep 3
    python scripts/crawl_and_upload_peak_bp.py --skip-crawl --include-raw
    python scripts/crawl_and_upload_peak_bp.py --dry-run --skip-crawl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PEAK_SCRAPER = ROOT / "scripts" / "scrape_camp_peak.py"
BATCH_SCRAPER = ROOT / "scripts" / "scrape_camp_batch.py"

DEFAULT_REPO = os.environ.get("PEAK_DATA_REPO")  # private repo address, never hard-coded
DEFAULT_CLONE = ROOT.parent / os.environ.get("PEAK_DATA_DIR", "peak_bp_data_local")
PEAK_DIR = ROOT / "data" / "external" / "camp_peak"
PLAYER_DIR = ROOT / "data" / "external" / "camp_player"

SECRET_RE = re.compile(r"(^|[\\/])(\.secrets|.*auth.*|.*token.*|.*secret.*)([\\/]|$)", re.I)


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", default=DEFAULT_REPO)
    p.add_argument("--clone-dir", type=Path, default=DEFAULT_CLONE)
    p.add_argument("--peak-dir", type=Path, default=PEAK_DIR,
                   help="local leaderboard dir (crawler input only, not uploaded)")
    p.add_argument("--player-dir", type=Path, default=PLAYER_DIR)
    p.add_argument("--min-score", type=float, default=2100)
    p.add_argument("--max-score", type=float, default=2500)
    p.add_argument("--skip-crawl", action="store_true")
    p.add_argument("--include-raw", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-push", action="store_true")
    p.add_argument("--message", default=None)
    argv = sys.argv[1:]
    if "--" in argv:
        i = argv.index("--")
        own, extra = argv[:i], argv[i + 1:]
    else:
        own, extra = argv, []
    return p.parse_args(own), extra


def run(cmd: list[str], *, cwd: Path, capture: bool = False) -> subprocess.CompletedProcess:
    print(f"[run] {' '.join(str(c) for c in cmd)}", flush=True)
    cp = subprocess.run(cmd, cwd=cwd, text=True, capture_output=capture, check=False)
    if cp.returncode != 0:
        raise SystemExit(f"[error] failed ({cp.returncode}):\n{cp.stdout or ''}{cp.stderr or ''}")
    return cp


def git(args: list[str], *, cwd: Path, capture: bool = True) -> subprocess.CompletedProcess:
    return run(["git", *args], cwd=cwd, capture=capture)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_rel(path: Path) -> str:
    rel = path.as_posix()
    if SECRET_RE.search(rel):
        raise SystemExit(f"[security] refusing credential-like path: {rel}")
    return rel


def discover(args: argparse.Namespace) -> tuple[list[Path], dict[str, list[Path]]]:
    bp = sorted(p for p in args.player_dir.glob("*/bp.csv") if p.is_file())
    raw: dict[str, list[Path]] = {}
    if args.include_raw:
        for role in sorted(p for p in args.player_dir.iterdir() if p.is_dir()):
            js = sorted(role.glob("battle_*.json"))
            if js:
                raw[role.name] = js
    if not bp:
        raise SystemExit(f"[error] no bp.csv found under {args.player_dir}")
    return bp, raw


def ensure_clone(args: argparse.Namespace) -> Path:
    clone = args.clone_dir.resolve()
    if not clone.exists():
        if args.dry_run:
            print(f"[plan] would clone {args.repo} -> {clone}")
            return clone
        clone.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", args.repo, str(clone)], cwd=clone.parent)
    if not (clone / ".git").exists():
        raise SystemExit(f"[error] {clone} exists but is not a git repo")
    return clone


def make_manifest(bp: list[Path], raw: dict[str, list[Path]]) -> dict:
    def entry(p: Path) -> dict:
        return {"path": safe_rel(p), "bytes": p.stat().st_size, "sha256": sha256(p)}
    return {
        "title": "巅峰千强BP数据",
        "description": "王者营地巅峰赛 2100-2500 分对局 BP 记录",
        "source": "kohcamp.qq.com (Camp H5, authorized login)",
        "score_window": [2100, 2500],
        "content": "match data only",
        "counts": {"bp_csv": len(bp), "players_with_raw": len(raw)},
        "bp_csv": [entry(p) for p in bp],
        "raw_zip": sorted(raw),
        "note": "Contains personal battle records; keep this repository private. "
                "No Camp credentials are stored.",
    }


def default_message(bp: list[Path]) -> str:
    return f"data: 巅峰千强BP match data ({len(bp)} bp.csv)"


def main() -> None:
    args, extra = parse_args()

    if not args.repo:
        raise SystemExit("[config] private target repo not set: pass --repo <URL> "
                         "or set PEAK_DATA_REPO (address is intentionally not hard-coded)")

    if args.skip_crawl:
        print("[info] --skip-crawl: using existing data")
    else:
        if args.dry_run:
            print(f"[plan] peak leaderboard (not uploaded): {PEAK_SCRAPER} "
                  f"--min-score {args.min_score} --max-score {args.max_score}")
            print(f"[plan] {BATCH_SCRAPER} --min-master-score {args.min_score} "
                  f"--max-master-score {args.max_score} {extra}")
        else:
            run([sys.executable, str(PEAK_SCRAPER), "--min-score", str(args.min_score),
                 "--max-score", str(args.max_score), "--out", str(args.peak_dir)], cwd=ROOT)
            run([sys.executable, str(BATCH_SCRAPER),
                 "--min-master-score", str(args.min_score),
                 "--max-master-score", str(args.max_score), *extra], cwd=ROOT)

    bp, raw = discover(args)
    print(f"[info] bp.csv: {len(bp)}, raw players: {len(raw)}")

    clone = ensure_clone(args)
    if args.dry_run:
        print(f"[plan] copy bp.csv -> {clone / 'players'}")
        if args.include_raw:
            print(f"[plan] zip raw -> {clone / 'raw'}")
        print(f"[plan] commit: {args.message or default_message(bp)}")
        if not args.no_push:
            print("[plan] git push")
        print("[dry-run] no changes made.")
        return

    for f in bp:
        rel = Path("players") / f.parent.name / f.name
        safe_rel(rel)
        dst = clone / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and sha256(dst) == sha256(f):
            continue
        dst.write_bytes(f.read_bytes())

    if args.include_raw:
        for role, files in raw.items():
            dst = clone / "raw" / f"{role}.zip"
            dst.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                for f in files:
                    zf.write(f, f.name)

    (clone / "MANIFEST.json").write_text(
        json.dumps(make_manifest(bp, raw), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    leaks = [p for p in clone.rglob("*") if p.is_file() and ".git" not in p.parts
             and SECRET_RE.search(p.as_posix())]
    if leaks:
        raise SystemExit("[security] credential-like files in repo:\n"
                         + "\n".join(str(p) for p in leaks[:20]))

    status = git(["status", "--porcelain"], cwd=clone).stdout.strip()
    if not status:
        print("[info] nothing changed; no commit created.")
        return
    print("[info] pending changes:\n" + status[:4000], flush=True)

    git(["add", "-A"], cwd=clone)
    staged = git(["diff", "--cached", "--name-only"], cwd=clone).stdout.splitlines()
    bad = [n for n in staged if SECRET_RE.search(n)]
    if bad:
        git(["reset"], cwd=clone)
        raise SystemExit(f"[security] aborting; staged credential-like paths: {bad[:10]}")

    msg = args.message or default_message(bp)
    git(["commit", "-m", msg], cwd=clone)
    if not args.no_push:
        git(["push"], cwd=clone)
    head = git(["rev-parse", "--short", "HEAD"], cwd=clone).stdout.strip()
    print(f"[done] {head}  {msg}")
    print(f"[done] repo: {args.repo}")


if __name__ == "__main__":
    main()
