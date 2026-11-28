"""Fix the relation-prior normalisation constants stored in selector checkpoints.

Root cause of the serve/offline mismatch concentrated in the pick phases:

``evaluate_camp_relation_prior.relation_prior`` ends with a *dataset-level*
z-score:  out = (out - out.mean()) / out.std()

``freeze_selector_v25.py`` then stored ``norms`` as the mean/std **of that already
standardised tensor**, which is by construction (0, 1).  The runtime applies
``(raw - mean) / std`` to the *raw* prior, so it ends up feeding the raw prior
while training saw a unit-variance one.  The relation features therefore enter
the model at the wrong scale at serve time -- and the damage is concentrated in
exactly the phases that use them (pick1 alpha 0.16, pick2 0.16, ban2 0.08);
ban1, which has no prior, matched 100%.

This script recomputes the *raw* prior statistics on the same evaluation split and
rewrites the constants in the checkpoints, so serve and offline apply the same
transform.

Usage
-----
    python scripts/fix_relation_norms.py runs/selector_v29np_ens_pick.pt ...
"""

from __future__ import annotations
import os

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_selector_v27 as v27  # noqa: E402
from evaluate_camp_relation_prior import ban_relation_prior, load_relation_matrices  # noqa: E402


def raw_relation_prior(data, counter, duo, trio, w_duo: float, w_trio: float) -> np.ndarray:
    """``relation_prior`` without the trailing dataset z-score."""
    n = len(data["actions"])
    out = np.zeros((n, counter.shape[0]), dtype=np.float32)
    ph = data["prefix_heroes"].numpy()
    pk = data["prefix_kind"].numpy()
    ps = data["prefix_side"].numpy()
    sides = data["sides"].numpy()
    for i in range(n):
        own = ph[i][(pk[i] == 1) & (ps[i] == sides[i]) & (ph[i] >= 0)]
        opp = ph[i][(pk[i] == 1) & (ps[i] != sides[i]) & (ph[i] >= 0)]
        if len(opp):
            out[i] += counter[:, opp].mean(axis=1)
        if len(own):
            out[i] += w_duo * duo[:, own].mean(axis=1)
        if len(own) >= 2 and w_trio:
            out[i] += w_trio * trio[:, own].mean(axis=1)
    return out


def raw_ban_relation_prior(data, counter, duo, w_duo: float) -> np.ndarray:
    """``ban_relation_prior`` without the trailing dataset z-score."""
    n = len(data["actions"])
    out = np.zeros((n, counter.shape[0]), dtype=np.float32)
    ph = data["prefix_heroes"].numpy()
    pk = data["prefix_kind"].numpy()
    ps = data["prefix_side"].numpy()
    sides = data["sides"].numpy()
    for i in range(n):
        own = ph[i][(pk[i] == 1) & (ps[i] == sides[i]) & (ph[i] >= 0)]
        opp = ph[i][(pk[i] == 1) & (ps[i] != sides[i]) & (ph[i] >= 0)]
        if len(own):
            out[i] += counter[:, own].mean(axis=1)
        if len(opp):
            out[i] += w_duo * duo[:, opp].mean(axis=1)
    return out


def main() -> None:
    ap_type = type("A", (), {})
    args = ap_type()
    args.meta = Path("runs/agent_kpl_v12_patch/hero_meta.npz")
    args.patch_descriptors = Path("runs/agent_kpl_v12_patch/patch_descriptors.npz")
    args.ranked_meta = Path("data/processed/camp_ranked_meta.npz")
    args.raw_games = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"
    args.train_start, args.train_end = "2026-08-01", "2026-09-01"
    args.val_start, args.val_end = "2026-09-01", "2026-10-01"
    args.test_start, args.test_end = "2026-10-01", "2026-11-01"

    data, table = v27.load_splits(args)
    import pandas as pd
    heroes = pd.read_parquet("data/processed/heroes.parquet")
    name_to_id = dict(zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int)))
    counter, duo, trio, _ = load_relation_matrices(
        Path("data/processed/camp_hero_relations_ui.jsonl"), table.hero_ids, name_to_id)
    print(f"matrices: counter={counter.shape} nonzero={int((counter != 0).sum())} "
          f"duo={duo.shape} nonzero={int((duo != 0).sum())}", flush=True)

    stats = {}
    for split in ("train", "val", "test"):
        raw = raw_relation_prior(data[split], counter, duo, trio, 0.5, 0.0)
        stats.setdefault("rel", []).append(raw.reshape(-1))
        rawb = raw_ban_relation_prior(data[split], counter, duo, 1.0)
        stats.setdefault("banrel", []).append(rawb.reshape(-1))

    norms = {}
    for k, arrs in stats.items():
        x = np.concatenate(arrs).astype(np.float64)
        norms[k] = {"mean": float(x.mean()), "std": float(x.std() + 1e-6)}
        print(f"{k}: raw mean={norms[k]['mean']:+.4f} std={norms[k]['std']:.4f} "
              f"(n={x.size})")

    for p in [Path(a) for a in sys.argv[1:]]:
        blob = torch.load(p, map_location="cpu", weights_only=False)
        before = blob.get("norms")
        blob["norms"] = norms
        torch.save(blob, p)
        print(f"[patched] {p}\n   before={before}\n   after ={norms}")


if __name__ == "__main__":
    main()
