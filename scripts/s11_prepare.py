"""S11 preparation: audit real vs template/sorted labels and build a twin corpus.

Two outputs:
1. reports/bench_label_audit/audit.json -- structural audit of 44 real games:
   - does (phase, side) follow build_sequence(5) with camp1=blue?
   - does the real within-key hero order equal sorted-by-id (the set-only proxy)?
2. data/processed/games_with_nov_reconstructed.parquet -- same 44 games with every
   per-(phase,side) hero list sorted by id, so TaskBuilder's queue-front pop
   reproduces the template reconstruction from final sets.

Historical rows are copied unchanged; the original games.parquet is untouched.
"""

from __future__ import annotations

import json
from pathlib import Path

import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kplbp.env.draft import build_sequence  # noqa: E402
SRC = Path("<external-winrate-project>/data/history/20260004/matches")
REAL = ROOT / "data/processed/games_with_nov.parquet"
OUT = ROOT / "data/processed/games_with_nov_reconstructed.parquet"
AUDIT = ROOT / "reports/bench_label_audit/audit.json"

ACTION = {0: "ban", 1: "pick"}
SIDE = {1: "blue", 2: "red"}


def main() -> None:
    template: list[tuple[str, str]] = list(build_sequence(5))
    assert len(template) == 20

    n_games = n_struct_ok = n_keys = n_keys_sorted = n_heroes = n_heroes_sorted = 0
    diffs: list[dict] = []
    for path in sorted(SRC.glob("202611*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for b in payload["battles"]:
            bp = b.get("bp_list") or []
            if len(bp) != 20:
                continue
            n_games += 1
            actual = [(ACTION[int(x["is_ban_or_pick"])], SIDE[int(x["camp"])], int(x["hero_id"])) for x in bp]
            struct_ok = [a[:2] for a in actual] == template
            n_struct_ok += int(struct_ok)
            keys: dict[tuple[str, str], list[int]] = {}
            for action, side, hero in actual:
                keys.setdefault((action, side), []).append(hero)
            for key, heroes in keys.items():
                n_keys += 1
                n_heroes += len(heroes)
                if heroes == sorted(heroes):
                    n_keys_sorted += 1
                    n_heroes_sorted += len(heroes)
            if not struct_ok or any(v != sorted(v) for v in keys.values()):
                diffs.append({
                    "battle_id": str(b["battle_id"]),
                    "struct_ok": struct_ok,
                    "unsorted_keys": [f"{k[0]}/{k[1]}" for k, v in keys.items() if v != sorted(v)],
                })

    frame = pd.read_parquet(REAL)
    mask_nov = frame["league_id"].astype(str) == "20260004"
    nov_dates = pd.to_datetime(frame.loc[mask_nov, "date"])
    is_nov = mask_nov & (nov_dates >= "2026-11-01")
    twin = frame.copy()
    for col in ("picks_blue", "picks_red", "bans_blue", "bans_red"):
        twin.loc[is_nov, col] = twin.loc[is_nov, col].map(lambda v: sorted(int(h) for h in v))
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.write_text(json.dumps({
        "protocol": "prereg_s11_label_audit.md",
        "n_games": n_games,
        "template_struct_match": n_struct_ok,
        "n_keys": n_keys,
        "n_keys_equal_sorted": n_keys_sorted,
        "n_hero_positions": n_heroes,
        "n_hero_positions_equal_sorted": n_heroes_sorted,
        "n_games_with_any_difference": len(diffs),
        "differences": diffs[:50],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    twin.to_parquet(OUT, index=False)
    print(f"games={n_games} struct_match={n_struct_ok} "
          f"keys_sorted={n_keys_sorted}/{n_keys} heroes_sorted={n_heroes_sorted}/{n_heroes}")
    print(f"nov_rows={int(is_nov.sum())} -> {OUT.relative_to(ROOT)}")
    print(f"audit -> {AUDIT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
