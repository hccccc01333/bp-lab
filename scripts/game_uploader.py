"""Streaming uploader: publish one BP game at a time to the private dataset repo.

Target repo is private; supply it via constructor arg / $PEAK_DATA_REPO (not hard-coded).

The canonical dataset is ``games/<user_id>.jsonl`` — one JSON object per game:

    {"game_key": "...", "source_user_id": "...", "master_score": 2258,
     "battle_time": "...", "target_won": 1,
     "bp": [{"phase", "team", "kind", "order", "hero_id"}, ...]}

Each game is committed individually. Pushes are batched via ``push_every``
(default 1 = push after every game, as requested; raise it to speed up crawling).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

DEFAULT_REPO = os.environ.get("PEAK_DATA_REPO")  # private repo address, never hard-coded
DEFAULT_CLONE = Path(__file__).resolve().parents[1].parent / os.environ.get("PEAK_DATA_DIR", "peak_bp_data_local")
UID_RE = re.compile(r"^\d{5,20}$")
SECRET_RE = re.compile(r"(auth|token|secret|\.secrets)", re.I)


def _run(cmd: list[str], cwd: Path, capture: bool = True) -> subprocess.CompletedProcess:
    cp = subprocess.run(cmd, cwd=cwd, text=True, capture_output=capture, check=False)
    if cp.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed: {cp.stdout or ''}{cp.stderr or ''}")
    return cp


class GameUploader:
    def __init__(self, repo: str = DEFAULT_REPO, clone_dir: Path = DEFAULT_CLONE,
                 push_every: int = 1, no_push: bool = False) -> None:
        self.clone = Path(clone_dir).resolve()
        self.push_every = max(1, int(push_every))
        self.no_push = no_push
        self.count = 0
        if not self.clone.exists():
            self.clone.parent.mkdir(parents=True, exist_ok=True)
            _run(["git", "clone", repo, str(self.clone)], cwd=self.clone.parent)
        if not (self.clone / ".git").exists():
            raise SystemExit(f"[uploader] not a git repo: {self.clone}")
        (self.clone / "games").mkdir(exist_ok=True)
        print(f"[uploader] ready: {self.clone} (push_every={self.push_every})", flush=True)

    def append_game(self, uid: str, game: dict) -> None:
        uid = str(uid)
        if not UID_RE.match(uid):
            raise SystemExit(f"[uploader] invalid user id: {uid!r}")
        if SECRET_RE.search(str(game)):
            raise SystemExit("[uploader] game record contains credential-like text")
        target = self.clone / "games" / f"{uid}.jsonl"
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(game, ensure_ascii=False, separators=(",", ":")) + "\n")

        rel = target.relative_to(self.clone).as_posix()
        _run(["git", "add", "--", rel], cwd=self.clone)
        staged = _run(["git", "diff", "--cached", "--name-only"], cwd=self.clone).stdout.splitlines()
        if any(SECRET_RE.search(p) for p in staged):
            _run(["git", "reset"], cwd=self.clone)
            raise SystemExit(f"[uploader] credential-like staged path: {staged}")
        key = str(game.get("game_key", "game"))[:40]
        _run(["git", "commit", "-m", f"data: +1 game {key} ({uid})"], cwd=self.clone)

        self.count += 1
        if self.count % self.push_every == 0 and not self.no_push:
            _run(["git", "push"], cwd=self.clone)
            print(f"[uploader] pushed after {self.count} game(s)", flush=True)

    def flush(self) -> None:
        if not self.no_push:
            _run(["git", "push"], cwd=self.clone)
            print(f"[uploader] final push ({self.count} game(s) total)", flush=True)


def game_from_rows(rows: list[dict], uid: str) -> dict:
    """Build one compact game record from the 20 BP rows produced by parse_bp()."""
    first = rows[0]
    bp = [
        {
            "phase": r.get("phase"), "team": r.get("team"), "kind": r.get("kind"),
            "order": r.get("order"), "hero_id": r.get("hero_id"),
        }
        for r in rows
    ]
    return {
        "game_key": "-".join(str(first.get(k, "")) for k in ("gameSeq", "gameSvr", "relaySvr")),
        "source_user_id": str(uid),
        "source_role_id": str(first.get("source_role_id", "")),
        "master_score": first.get("masterScore"),
        "battle_time": first.get("battle_time") or first.get("battle_time_text"),
        "target_won": first.get("target_won"),
        "bp_complete": bool(first.get("bp_complete")),
        "bp": bp,
    }
