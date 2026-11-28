"""
D1 exploration: profile all parquet assets in dapan_bp/data/processed/.
Read-only on source data; writes a text digest to dapan_bp/reports/D1_explore.txt
and a JSON digest to dapan_bp/findings/D1_explore.json.

Run:
  D:\\Projects\\KPLBPagentRL\\.venv_llm\\Scripts\\python.exe dapan_bp/scripts/d1_explore.py
"""
import os
import json
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = os.path.join(ROOT, "dapan_bp", "data", "processed")
OUT_TXT = os.path.join(ROOT, "dapan_bp", "reports", "D1_explore.txt")
OUT_JSON = os.path.join(ROOT, "dapan_bp", "findings", "D1_explore.json")

lines = []


def p(*args):
    s = " ".join(str(a) for a in args)
    lines.append(s)
    print(s)


def section(title):
    p("\n" + "=" * 78)
    p(title)
    p("=" * 78)


def profile(name, df):
    p(f"\n--- {name}: shape={df.shape} ---")
    p("dtypes:")
    for c in df.columns:
        try:
            nu = df[c].nunique(dropna=True)
        except TypeError:
            nu = "n/a(unhashable)"
        p(f"   {c:24s} {str(df[c].dtype):12s} nunique={str(nu):>7s} "
          f"nulls={df[c].isna().sum():>7d}")
    p("head(3):")
    p(df.head(3).to_string())


def main():
    files = {
        "player_bp_peak": "player_bp_peak.parquet",
        "peak_bp_fresh": "peak_bp_fresh.parquet",
        "dapan_prior": "dapan_prior.parquet",
        "dapan_prior_20261105": "dapan_prior_20261105.parquet",
        "heroes": "heroes.parquet",
        "games": "games.parquet",
    }
    dfs = {}
    for k, f in files.items():
        path = os.path.join(DATA, f)
        dfs[k] = pd.read_parquet(path)
        p(f"loaded {k}: {dfs[k].shape}")

    for k in files:
        section(f"PROFILE {k}")
        profile(k, dfs[k])

    # ---------------- player_bp_peak semantics ----------------
    section("player_bp_peak: game-level / target_won semantics")
    d = dfs["player_bp_peak"]
    p("rows", len(d), "unique battle_ts", d["battle_ts"].nunique())
    p("kind counts:", d["kind"].value_counts().to_dict())
    p("team counts:", d["team"].value_counts().to_dict())
    for c in ["target_won", "winCamp", "AcntCamp", "phase", "bp_complete", "team_ban_cnt"]:
        if c in d.columns:
            p(f"{c} value counts:", d[c].value_counts(dropna=False).head(20).to_dict())
    p("rows per game describe:", d.groupby("battle_ts").size().describe().to_string())
    p("global_order range:", d["global_order"].min(), d["global_order"].max())
    p("masterScore range:", d["masterScore"].min(), d["masterScore"].max())
    p("battle_ts range:", d["battle_ts"].min(), d["battle_ts"].max())
    if pd.api.types.is_datetime64_any_dtype(d["battle_ts"]):
        p("battle_ts as datetime OK")
    else:
        p("battle_ts dtype:", d["battle_ts"].dtype, "sample:", d["battle_ts"].head().tolist())

    # per-game consistency of labels
    g = d.groupby("battle_ts")
    p("nunique target_won per game:", g["target_won"].nunique().value_counts().to_dict())
    p("nunique winCamp per game:", g["winCamp"].nunique().value_counts().to_dict())
    # cross tab team x target_won (is target_won row-level = team won?)
    p("\ncrosstab team x target_won:")
    p(pd.crosstab(d["team"], d["target_won"]).to_string())
    p("\ncrosstab team x winCamp:")
    p(pd.crosstab(d["team"], d["winCamp"]).to_string())
    p("\ncrosstab winCamp x target_won:")
    p(pd.crosstab(d["winCamp"], d["target_won"]).to_string())
    if "AcntCamp" in d.columns:
        p("\ncrosstab team x AcntCamp:")
        p(pd.crosstab(d["team"], d["AcntCamp"]).to_string())

    # pick-only per game
    picks = d[d["kind"] == "pick"]
    pg = picks.groupby("battle_ts")
    p("\npicks per team per game describe:", pg["team"].value_counts().groupby("battle_ts").describe().to_string())
    p("picks per game describe:", pg.size().describe().to_string())

    # player_hash semantics
    if "player_hash" in d.columns:
        p("\nplayer_hash nunique:", d["player_hash"].nunique(), "nulls:", d["player_hash"].isna().sum())
        ph = picks.dropna(subset=["player_hash"])
        p("picks with player_hash:", len(ph), "/", len(picks))
        p("player_hash per game sample:", ph.groupby("battle_ts")["player_hash"].nunique().describe().to_string())
        # is the same player_hash linked to a fixed team (blue/red) across games?
        hp = ph.groupby("player_hash")["team"].nunique()
        p("teams per player_hash:", hp.value_counts().to_dict())

    # ---------------- peak_bp_fresh semantics ----------------
    section("peak_bp_fresh: game-level semantics")
    f = dfs["peak_bp_fresh"]
    p("rows", len(f), "unique game_key", f["game_key"].nunique())
    p("kind counts:", f["kind"].value_counts().to_dict())
    p("team counts:", f["team"].value_counts().to_dict())
    p("target_won counts:", f["target_won"].value_counts(dropna=False).to_dict())
    p("date range:", f["date"].min(), f["date"].max())
    p("rows per game:", f.groupby("game_key").size().describe().to_string())
    p("crosstab team x target_won:")
    p(pd.crosstab(f["team"], f["target_won"]).to_string())
    # overlap of (hero set) games between the two files? use battle_ts vs game_key types
    p("game_key sample:", f["game_key"].head().tolist())
    p("battle_ts sample:", d["battle_ts"].head().tolist())

    # ---------------- dapan_prior ----------------
    section("dapan_prior: snapshot schemas")
    for k in ["dapan_prior", "dapan_prior_20261105"]:
        x = dfs[k]
        p(f"\n{k} columns: {list(x.columns)}")
        p(f"{k} shape: {x.shape}")
        p(x.head(5).to_string())
        numc = [c for c in x.columns if pd.api.types.is_numeric_dtype(x[c])]
        p(f"{k} numeric describe:")
        p(x[numc].describe().T.to_string())

    # ---------------- games (KPL) ----------------
    section("games.parquet (KPL, read-only reference)")
    gg = dfs["games"]
    p("columns:", list(gg.columns))
    p("date-like cols:", [c for c in gg.columns if "date" in c.lower() or "time" in c.lower() or "ts" in c.lower()])

    # ---------------- write output ----------------
    os.makedirs(os.path.dirname(OUT_TXT), exist_ok=True)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_TXT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    digest = {
        "shapes": {k: list(v.shape) for k, v in dfs.items()},
        "columns": {k: list(v.columns) for k, v in dfs.items()},
        "player_bp_peak": {
            "n_rows": int(len(d)),
            "n_games": int(d["battle_ts"].nunique()),
            "kind_counts": d["kind"].value_counts().to_dict(),
            "team_counts": {str(k): int(v) for k, v in d["team"].value_counts().to_dict().items()},
            "target_won_counts": {str(k): int(v) for k, v in d["target_won"].value_counts(dropna=False).to_dict().items()},
            "winCamp_counts": {str(k): int(v) for k, v in d["winCamp"].value_counts(dropna=False).to_dict().items()},
        },
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(digest, fh, ensure_ascii=False, indent=2)
    p(f"\nWROTE {OUT_TXT}")
    p(f"WROTE {OUT_JSON}")


if __name__ == "__main__":
    main()
