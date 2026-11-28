"""Remove hero-strength main effects from a 91m matchup matrix.

Raw matchup win rates mostly encode "how strong is hero A" and "how strong is
hero B".  To get a usable counter prior we fit an additive logit model

    same-role:  logit(p_ij) = s_i - s_j + r_ij
    cross-role: logit(p_ja) = mu + s_j - t_a + r_ja

and keep the residual ``r``.  ``residual_win`` is the actual win rate minus the
strength-implied win rate, so it is comparable across heroes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EPS = 1e-4


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def wls(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    sw = np.sqrt(w)
    return np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]


def same_role(z, min_n: int, clip: float) -> dict:
    p = z["combined_win"].astype(np.float64)
    n = z["combined_n"].astype(np.float64)
    roles, heroes = p.shape[0], p.shape[1]
    out_logit = np.full_like(p, np.nan)
    out_win = np.full_like(p, np.nan)
    strength = np.zeros((roles, heroes), dtype=np.float32)

    for r in range(roles):
        ii, jj = np.where((n[r] >= min_n) & np.isfinite(p[r]))
        keep = ii != jj
        ii, jj = ii[keep], jj[keep]
        if len(ii) < 10:
            continue
        X = np.zeros((len(ii), heroes), dtype=np.float64)
        X[np.arange(len(ii)), ii] = 1.0
        X[np.arange(len(ii)), jj] = -1.0
        y = logit(p[r][ii, jj])
        w = n[r][ii, jj]
        s = wls(X, y, w)
        s -= s.mean()
        strength[r] = s.astype(np.float32)
        pred = X @ s
        res_logit = y - pred
        res_win = p[r][ii, jj] - sigmoid(pred)
        out_logit[r][ii, jj] = np.clip(res_logit, -clip, clip)
        out_win[r][ii, jj] = res_win
    return {
        "hero_ids": z["hero_ids"],
        "role_names": z["role_names"],
        "residual_logit": out_logit.astype(np.float32),
        "residual_win": out_win.astype(np.float32),
        "n": n.astype(np.int32),
        "strength": strength,
    }


def cross_role(z, min_n: int, clip: float) -> dict:
    p = z["combined_win"].astype(np.float64)
    n = z["combined_n"].astype(np.float64)
    na, nb = p.shape
    ii, jj = np.where((n >= min_n) & np.isfinite(p))
    if len(ii) < 10:
        raise SystemExit("not enough cross-role cells")
    X = np.zeros((len(ii), 1 + na + nb), dtype=np.float64)
    X[:, 0] = 1.0
    X[np.arange(len(ii)), 1 + ii] = 1.0
    X[np.arange(len(ii)), 1 + na + jj] = -1.0
    y = logit(p[ii, jj])
    w = n[ii, jj]
    beta = wls(X, y, w)
    mu = beta[0]
    s = beta[1 : 1 + na]
    t = beta[1 + na :]
    s -= s.mean()
    t -= t.mean()
    pred = mu + s[ii] - t[jj]
    res_logit = y - pred
    res_win = p[ii, jj] - sigmoid(pred)

    out_logit = np.full_like(p, np.nan)
    out_win = np.full_like(p, np.nan)
    out_logit[ii, jj] = np.clip(res_logit, -clip, clip)
    out_win[ii, jj] = res_win
    return {
        "a_role": z["a_role"],
        "b_role": z["b_role"],
        "a_ids": z["a_ids"],
        "b_ids": z["b_ids"],
        "residual_logit": out_logit.astype(np.float32),
        "residual_win": out_win.astype(np.float32),
        "n": n.astype(np.int32),
        "mu": float(mu),
        "a_strength": s.astype(np.float32),
        "b_strength": t.astype(np.float32),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matrix", type=Path, default=ROOT / "data/processed/91m/matchup_matrix.npz")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--min-n", type=int, default=50)
    ap.add_argument("--clip", type=float, default=1.5)
    ap.add_argument("--shrink-k", type=float, default=200.0)
    ap.add_argument("--examples", default="")
    args = ap.parse_args()

    z = np.load(args.matrix, allow_pickle=False)
    if "role_names" in z.files:
        doc = same_role(z, args.min_n, args.clip)
        out = args.out or args.matrix.with_name(args.matrix.stem + "_residual.npz")
        doc["residual_shrunk"] = doc["residual_win"] * (
            doc["n"] / (doc["n"] + args.shrink_k)
        )
        examples = {}
        hero_ids = [int(x) for x in doc["hero_ids"]]
        for hid in [int(x) for x in args.examples.split(",") if x.strip()]:
            if hid not in hero_ids:
                continue
            i = hero_ids.index(hid)
            rows = []
            for r, role in enumerate(doc["role_names"]):
                for j in range(len(hero_ids)):
                    if j != i and doc["n"][r, i, j] >= args.min_n:
                        rows.append(
                            {
                                "role": str(role),
                                "opponent_id": hero_ids[j],
                                "n": int(doc["n"][r, i, j]),
                                "residual_win": round(float(doc["residual_win"][r, i, j]), 4),
                            }
                        )
            rows.sort(key=lambda x: -x["residual_win"])
            examples[str(hid)] = {"best": rows[:5], "worst": rows[-5:][::-1]}
        doc["examples"] = examples
    else:
        doc = cross_role(z, args.min_n, args.clip)
        out = args.out or args.matrix.with_name(args.matrix.stem + "_residual.npz")
        doc["residual_shrunk"] = doc["residual_win"] * (
            doc["n"] / (doc["n"] + args.shrink_k)
        )
        examples = {}
        a_ids = [int(x) for x in doc["a_ids"]]
        b_ids = [int(x) for x in doc["b_ids"]]
        for hid in [int(x) for x in args.examples.split(",") if x.strip()]:
            if hid in a_ids:
                i = a_ids.index(hid)
                rows = [
                    (b_ids[j], int(doc["n"][i, j]), float(doc["residual_win"][i, j]))
                    for j in range(len(b_ids)) if doc["n"][i, j] >= args.min_n
                ]
                rows.sort(key=lambda x: -x[2])
                examples[f"a:{hid}"] = {
                    "best": rows[:5],
                    "worst": rows[-5:][::-1],
                }
            if hid in b_ids:
                j = b_ids.index(hid)
                rows = [
                    (a_ids[i], int(doc["n"][i, j]), float(-doc["residual_win"][i, j]))
                    for i in range(len(a_ids)) if doc["n"][i, j] >= args.min_n
                ]
                rows.sort(key=lambda x: -x[2])
                examples[f"b:{hid}"] = {
                    "best": rows[:5],
                    "worst": rows[-5:][::-1],
                }
        doc["examples"] = examples

    np.savez_compressed(out, **doc)
    summary = {
        "out": str(out),
        "keys": list(doc),
        "min_n": args.min_n,
    }
    if "role_names" in doc:
        summary["cells"] = int(np.isfinite(doc["residual_win"]).sum())
        summary["residual_range"] = [
            float(np.nanmin(doc["residual_win"])),
            float(np.nanmax(doc["residual_win"])),
        ]
    else:
        summary["cells"] = int(np.isfinite(doc["residual_win"]).sum())
        summary["mu"] = doc["mu"]
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if doc.get("examples"):
        print(json.dumps(doc["examples"], ensure_ascii=False, indent=2)[:3000])


if __name__ == "__main__":
    main()
