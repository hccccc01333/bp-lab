"""Backfill serve-time metadata into the v31 checkpoints.

``evaluate_selector_v31_capabilities.py`` saves the model weights but not the two
keys ``selector_runtime.load_selector_assist`` needs:

- ``norms``     the relation / ban-relation normalisation constants (taken from
                the same eval cache the offline features use);
- ``caps_path`` where the capability CSV lives, so the runtime can rebuild the
                capability columns for a live draft.

This rewrites the checkpoints in place (no retraining).

Usage
-----
    python scripts/patch_v31_checkpoint_meta.py runs/selector_v31raw_ens_ban.pt ...
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> None:
    cache_path = Path("runs/selector_v25_cache.pt")
    if not cache_path.exists():
        raise SystemExit(f"missing {cache_path}; run evaluate_selector_v27.py first")
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)

    def norm(t: torch.Tensor) -> dict:
        x = t.numpy().astype("float64")
        return {"mean": float(x.mean()), "std": float(x.std() + 1e-6)}

    norms = {
        "rel": norm(torch.cat(list(cache["rel"].values()))),
        "banrel": norm(torch.cat(list(cache["banrel"].values()))),
    }
    caps_path = "data/kb/hero_capabilities_133.csv"
    roles_path = "data/kb/hero_roles_133.csv"
    games_path = "data/processed/games.parquet"
    if not Path(caps_path).exists():
        raise SystemExit(f"missing {caps_path}")
    if not Path(roles_path).exists():
        raise SystemExit(f"missing {roles_path}")

    paths = [Path(a) for a in sys.argv[1:]]
    if not paths:
        raise SystemExit("pass one or more checkpoint paths")
    for p in paths:
        blob = torch.load(p, map_location="cpu", weights_only=False)
        blob["norms"] = norms
        blob["caps_path"] = caps_path
        blob["roles_path"] = roles_path
        blob["games_path"] = games_path
        torch.save(blob, p)
        print(f"[patched] {p}  arch={blob.get('arch')} dim={blob['input_dim']} "
              f"caps={blob.get('capabilities')} scarcity={blob.get('scarcity')} "
              f"style={blob.get('team_style')} player={blob.get('use_player')}")


if __name__ == "__main__":
    main()
