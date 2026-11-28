"""Build the 91m hero phase-strength prior (v32).

91m's ``getRanking aid=0`` snapshot carries a ``trend`` block per hero:
win rate conditioned on the *duration* bucket in which the game ended.
The site documents the buckets as (see ``common-initial*.js`` tooltip):

    前期 < 12 分钟 | 中期 12~18 分钟 | 后期 > 18 分钟

For hero ``j`` let ``w_e``/``w_m``/``w_l`` be the phase win rates and
``p_e``/``p_m``/``p_l`` the share of that hero's games ending in each bucket.
Then ``w_avg = sum(p_k * w_k) / 100`` is the hero's overall win rate over the
same games (each game lands in exactly one bucket), so the three phases are
internally consistent even when the snapshot's ``allWinRate`` disagrees.

Derived traits (all baseline-free, in win-rate points):

    scale       = (w_l - w_e) / 2       late-scaling trait, + = late game hero
    early_edge  = w_e - w_avg           over/under-performance in short games
    late_edge   = w_l - w_avg           over/under-performance in long games

``scale`` and ``late_edge`` are the two independent columns (early_edge is
``late_edge - 2 * scale``).  They are cross-sectionally z-scored over the 124
model heroes so the selector sees O(1) inputs.

Outputs
-------
data/processed/91m/hero_phase.parquet   133 heroes, raw + derived + z-scores
data/processed/91m/phase_prior.npz      124 model heroes x (scale_z, late_edge_z)
reports/91m_phase_prior.json            coverage / extremes / sanity checks

Caveat: the snapshot is current (2026-11-09), not historical.  Phase win rates
are used as *hero traits*, which are far more stable than pick/ban rates, but a
2026-10 backtest with this prior is still a current-snapshot evaluation and
must be paired with a hero-shuffle control (see evaluate_selector_v32_phase.py).

Usage
-----
    python -I scripts/build_phase_prior.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CURRENT = ROOT / "data/processed/91m/hero_current.parquet"
DEFAULT_SPEC = ROOT / "data/models/feature_spec_full.json"
DEFAULT_OUT = ROOT / "data/processed/91m"
DEFAULT_REPORT = ROOT / "reports/91m_phase_prior.json"


def parse_phase(value) -> dict | None:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return None
    return None


def num(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def build(cur_path: Path, spec_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(cur_path)
    rows = []
    for _, r in df.iterrows():
        early, mid, late = (parse_phase(r[k]) for k in ("early", "mid", "late"))
        if not (early and mid and late):
            continue
        e, m, l = (num(early["winRate"]), num(mid["winRate"]), num(late["winRate"]))
        pe, pm, pl = (num(early["pickRate"]), num(mid["pickRate"]), num(late["pickRate"]))
        if not all(np.isfinite([e, m, l, pe, pm, pl])):
            continue
        wavg = (e * pe + m * pm + l * pl) / 100.0
        rows.append(
            {
                "hero_id": int(r["id"]),
                "hero_name": r["name"],
                "all_win": num(r["allWinRate"]),
                "early_wr": e,
                "mid_wr": m,
                "late_wr": l,
                "early_share": pe,
                "mid_share": pm,
                "late_share": pl,
                "w_avg": wavg,
                "scale": (l - e) / 2.0,
                "mid_curve": m - (e + l) / 2.0,
                "early_edge": e - wavg,
                "late_edge": l - wavg,
            }
        )
    phase = pd.DataFrame(rows)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    model_ids = sorted(int(h) for h in spec["hero_ids"])
    sub = phase[phase["hero_id"].isin(model_ids)].copy()
    for col in ("scale", "mid_curve", "late_edge", "early_edge"):
        mu, sd = float(sub[col].mean()), float(sub[col].std(ddof=0))
        phase[f"{col}_z"] = (phase[col] - mu) / (sd if sd > 1e-9 else 1.0)
    phase.attrs["z_mu_sd"] = {
        c: (float(sub[c].mean()), float(sub[c].std(ddof=0)))
        for c in ("scale", "mid_curve", "late_edge", "early_edge")
    }
    phase.attrs["model_ids"] = model_ids
    return phase


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--current", type=Path, default=DEFAULT_CURRENT)
    ap.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = ap.parse_args()

    phase = build(args.current, args.spec)
    model_ids = phase.attrs["model_ids"]
    mu_sd = phase.attrs["z_mu_sd"]
    sub = phase[phase["hero_id"].isin(model_ids)].set_index("hero_id").reindex(model_ids)
    covered = int(sub["scale"].notna().sum())

    args.out.mkdir(parents=True, exist_ok=True)
    phase.to_parquet(args.out / "hero_phase.parquet", index=False)
    np.savez(
        args.out / "phase_prior.npz",
        hero_ids=np.asarray(model_ids, dtype=np.int64),
        scale_z=np.nan_to_num(sub["scale_z"].to_numpy(), nan=0.0).astype(np.float32),
        mid_curve_z=np.nan_to_num(sub["mid_curve_z"].to_numpy(), nan=0.0).astype(np.float32),
        late_edge_z=np.nan_to_num(sub["late_edge_z"].to_numpy(), nan=0.0).astype(np.float32),
        early_edge_z=np.nan_to_num(sub["early_edge_z"].to_numpy(), nan=0.0).astype(np.float32),
        scale=np.nan_to_num(sub["scale"].to_numpy(), nan=0.0).astype(np.float32),
        mid_curve=np.nan_to_num(sub["mid_curve"].to_numpy(), nan=0.0).astype(np.float32),
        late_edge=np.nan_to_num(sub["late_edge"].to_numpy(), nan=0.0).astype(np.float32),
        snapshot=np.asarray(["2026-11-09"]),
    )

    def extremes(col: str, n: int = 8) -> dict:
        s = sub.dropna(subset=[col])
        top = s.nlargest(n, col)
        bot = s.nsmallest(n, col)
        return {
            "high": [[r.hero_name, round(float(getattr(r, col)), 2)] for _, r in top.iterrows()],
            "low": [[r.hero_name, round(float(getattr(r, col)), 2)] for _, r in bot.iterrows()],
        }

    report = {
        "source": "91m getRanking aid=0 -> trend.{early,mid,late}",
        "buckets": {"early": "<12min", "mid": "12-18min", "late": ">18min"},
        "heroes_total": int(len(phase)),
        "heroes_model": len(model_ids),
        "heroes_covered": covered,
        "z_mu_sd": {k: [round(v[0], 3), round(v[1], 3)] for k, v in mu_sd.items()},
        "corr_scale_vs_late_edge": round(float(sub["scale"].corr(sub["late_edge"])), 3),
        "corr_scale_vs_mid_curve": round(float(sub["scale"].corr(sub["mid_curve"])), 3),
        "corr_scale_vs_all_win": round(float(sub["scale"].corr(sub["all_win"])), 3),
        "extremes": {
            "scale": extremes("scale"),
            "mid_curve": extremes("mid_curve"),
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[phase] heroes={len(phase)} covered={covered}/{len(model_ids)}")
    print(f"[phase] corr(scale, late_edge)={report['corr_scale_vs_late_edge']}")
    print("[phase] late-scaling:", report["extremes"]["scale"]["high"][:5])
    print("[phase] early-scaling:", report["extremes"]["scale"]["low"][:5])
    print(f"[phase] wrote {args.out / 'phase_prior.npz'} and {args.report}")


if __name__ == "__main__":
    sys.exit(main())
