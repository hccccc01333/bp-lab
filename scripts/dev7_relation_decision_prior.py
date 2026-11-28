"""dev7: do mechanism-tagged design-intent priors improve selector Top-3?

Pre-registration: docs/dev7_relation_decision_prior_prereg.md (written before results).
Arms: deployed control (frozen), official (v37 2 cols), mech (official + 24 tag cols).
Cluster bootstrap is by series_id, Bonferroni 97.5% CI across two phases.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_selector_v27 as v27  # noqa: E402
from evaluate_selector_v28 import append_composition  # noqa: E402
from evaluate_selector_v31_capabilities import append_capabilities, load_caps  # noqa: E402
from evaluate_selector_v33_exchange import score_frozen  # noqa: E402
from evaluate_selector_v37_official_relations import (
    build_official_matrices, official_prior, z_with,
)  # noqa: E402

PHASES = {"ban": {0, 2}, "pick": {1, 3}}
TOP_TAGS = ["反开", "机动", "切入", "持续输出", "控制", "爆发", "保护", "控制衔接"]
N_TAG = len(TOP_TAGS)
BOOT = 2000


def load_tag_maps(path: Path, table):
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    pos = {int(h): i for i, h in enumerate(table.hero_ids)}
    n = len(table.hero_ids)
    ctr = {(t, role): np.zeros((n, n), np.float32)
           for t in TOP_TAGS for role in ("off", "def")}
    duotag = {t: np.zeros((n, n), np.float32) for t in TOP_TAGS}
    counts = Counter()
    for r in rows:
        counts.update(r["mechanism_tags"])
        tags = [t for t in r["mechanism_tags"] if t in TOP_TAGS]
        if not tags:
            continue
        a, b = pos.get(int(r["source_hero_id"])), pos.get(int(r["other_hero_id"]))
        if a is None or b is None:
            continue
        key = "off" if r["relation"] == "counters" else "def" if r["relation"] == "countered_by" else "duo"
        for t in tags:
            if key == "duo":
                duotag[t][a, b] = duotag[t][b, a] = 1.0
            elif key == "off":
                ctr[(t, "off")][a, b] = 1.0
            else:
                ctr[(t, "def")][a, b] = 1.0   # b counters a -> b is the attacker
    return ctr, duotag, counts


def mechanism_prior(data, ctr, duotag):
    n = len(data["actions"])
    nh = ctr[(TOP_TAGS[0], "off")].shape[0]
    out = np.zeros((n, nh, len(TOP_TAGS) * 3), np.float32)
    ph = data["prefix_heroes"].numpy()
    pk = data["prefix_kind"].numpy()
    ps = data["prefix_side"].numpy()
    sides = data["sides"].numpy()
    for i in range(n):
        own = ph[i][(pk[i] == 1) & (ps[i] == sides[i]) & (ph[i] >= 0)]
        opp = ph[i][(pk[i] == 1) & (ps[i] != sides[i]) & (ph[i] >= 0)]
        for ti, t in enumerate(TOP_TAGS):
            if len(opp):
                out[i, :, ti] = ctr[(t, "off")][:, opp].mean(axis=1)
                out[i, :, N_TAG + ti] = ctr[(t, "def")][:, opp].mean(axis=1)
            if len(own):
                out[i, :, 2 * N_TAG + ti] = duotag[t][:, own].mean(axis=1)
    return out


def cluster_delta(base, after, clusters, seed=0, boot=BOOT, q=(0.0125, 0.9875)):
    diff = (after.astype(float) - base.astype(float))
    ids = np.asarray(clusters)
    groups = [np.flatnonzero(ids == c) for c in np.unique(ids)]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        boots.append(diff[idx].mean())
    return {"delta": float(diff.mean()),
            "ci": [float(np.quantile(boots, q[0])), float(np.quantile(boots, q[1]))],
            "clusters": len(groups)}


def train_arm(rows, phase, args, ref):
    tr, va, te = rows["train"], rows["val"], rows["test"]
    arch = "attn" if phase == "ban" else "mlp"
    d_in = tr[0]["x"].shape[1]
    state_dicts, all_scores = [], []
    for sd in args.seeds:
        torch.manual_seed(sd * 100 + v27.PHASE_SEED_OFFSET[phase])
        np.random.seed(sd)
        model = v27.SetAttentionRanker(d_in) if arch == "attn" else v27.MaskedMLP(d_in)
        model = v27.fit_torch(model, tr, va, args)
        state_dicts.append(copy.deepcopy(model.state_dict()))
    x, _y, pad = v27.pack(te)
    with torch.no_grad():
        for sd_dict in state_dicts:
            m = v27.SetAttentionRanker(d_in) if arch == "attn" else v27.MaskedMLP(d_in)
            m.load_state_dict(sd_dict)
            m.eval()
            all_scores.append(v27.split_packed(m(x, pad).numpy(), te))
    ens = [np.mean([s[i] for s in all_scores], axis=0) for i in range(len(te))]
    h1, h3 = v27.rank_metrics(te, ens)
    return {"top1": float(h1.mean()), "top3": float(h3.mean()), "hits3": h3,
            "input_dim": d_in, "n_test": len(te)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45])
    ap.add_argument("--pool", default="wide", choices=["base", "wide", "full"])
    ap.add_argument("--epochs", type=int, default=260)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--ref-ban", type=Path, default=Path("runs/selector_v31raw_ens_ban.pt"))
    ap.add_argument("--ref-pick", type=Path, default=Path("runs/selector_v29np_ens_pick.pt"))
    ap.add_argument("--caps", type=Path, default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--prior-kb", type=Path,
                    default=Path("data/kb/hero_relation_decision_priors_v1.jsonl"))
    ap.add_argument("--raw-games", type=Path,
                    default=Path("reports/pr1_review/empty_raw_games.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("reports/dev7_relation_decision_prior.json"))
    ap.add_argument("--meta", type=Path, default=Path("runs/agent_kpl_v12_patch/hero_meta.npz"))
    ap.add_argument("--patch-descriptors", type=Path,
                    default=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"))
    ap.add_argument("--ranked-meta", type=Path, default=Path("data/processed/camp_ranked_meta.npz"))
    ap.add_argument("--train-start", default="2026-08-01")
    ap.add_argument("--train-end", default="2026-09-01")
    ap.add_argument("--val-start", default="2026-09-01")
    ap.add_argument("--val-end", default="2026-10-01")
    ap.add_argument("--test-start", default="2026-10-01")
    ap.add_argument("--test-end", default="2026-11-01")
    args = ap.parse_args()

    torch.set_num_threads(4)
    args.raw_games.parent.mkdir(parents=True, exist_ok=True)
    args.raw_games.touch(exist_ok=True)
    data, table = v27.load_splits(args)
    rows_all = torch.load(args.rows_cache, map_location="cpu", weights_only=False)["rows"]
    caps, _ = load_caps(args.caps)
    counter, duo = build_official_matrices(
        ROOT / "data/kb/hero_relations_official.csv", table)
    ctr, duotag, tag_counts = load_tag_maps(args.prior_kb, table)
    print(f"[dev7] top tags={[(t, tag_counts[t]) for t in TOP_TAGS]}", flush=True)

    off = {k: official_prior(data[k], counter, duo, 0.5) for k in data}
    offs = {k: official_prior(data[k], counter, duo, 1.0) for k in data}
    mech = {k: mechanism_prior(data[k], ctr, duotag) for k in data}
    def stats(d):
        x = np.concatenate([d[k].reshape(-1) for k in data])
        return float(x.mean()), float(x.std() + 1e-6)
    def col_stats(arr):
        x = arr.reshape(-1)
        return float(x.mean()), float(x.std() + 1e-6)
    s_off, s_ban = stats(off), stats(offs)
    s_mech = [col_stats(np.concatenate([mech[k][:, :, j].reshape(-1) for k in data]))
              for j in range(mech["test"].shape[2])]

    report = {"prereg": "docs/dev7_relation_decision_prior_prereg.md",
              "top_tags": TOP_TAGS, "seeds": args.seeds, "phases": {}}
    for phase, ps in PHASES.items():
        rows = {k: [r for r in rows_all[args.pool][k] if r["ph"] in ps]
                for k in ("train", "val", "test")}
        rows = {k: append_composition(v, data[k], table) for k, v in rows.items()}
        if phase == "pick":
            rows = {k: v27.drop_player(v, 6) for k, v in rows.items()}
        if phase == "ban":
            rows = {k: append_capabilities(v, data[k], table, caps, "raw")
                    for k, v in rows.items()}
        ref_sc = score_frozen(args.ref_ban if phase == "ban" else args.ref_pick, rows["test"])
        ctrl = v27.rank_metrics(rows["test"], ref_sc)[1]

        base_rows = {k: [dict(r, x=r["x"].clone()) for r in rows[k]] for k in rows}
        for arm in ("official", "mech"):
            rows = {k: [dict(r, x=r["x"].clone()) for r in base_rows[k]] for k in base_rows}
            for split in rows:
                zo = z_with(s_off, off[split])
                zb = z_with(s_ban, offs[split])
                zm = np.stack([
                    (mech[split][:, :, j] - s_mech[j][0]) / s_mech[j][1]
                    for j in range(mech[split].shape[2])], axis=-1)
                for r in rows[split]:
                    i = r["di"]
                    cols = [torch.tensor([[zo[i, cc]] for cc in r["cand"]], dtype=torch.float32),
                            torch.tensor([[zb[i, cc]] for cc in r["cand"]], dtype=torch.float32)]
                    if arm == "mech":
                        cols.append(torch.tensor(zm[i][r["cand"]], dtype=torch.float32))
                    r["x"] = torch.cat([r["x"], *cols], dim=1)
            armres = train_arm(rows, phase, args, ref_sc)
            report["phases"].setdefault(phase, {})[arm] = {
                k: v for k, v in armres.items() if k != "hits3"}
            report["phases"][phase][arm]["hits3"] = armres["hits3"].tolist()

        clusters = [str(data["test"]["series_ids"][r["di"]]) for r in rows["test"]]
        of = np.array(report["phases"][phase]["official"]["hits3"])
        me = np.array(report["phases"][phase]["mech"]["hits3"])
        report["phases"][phase]["delta_mech_minus_official"] = cluster_delta(of, me, clusters)
        report["phases"][phase]["delta_official_minus_control"] = cluster_delta(
            ctrl, of, clusters)
        d = report["phases"][phase]["delta_mech_minus_official"]
        print(f"[{phase}] official={of.mean():.4f} mech={me.mean():.4f} "
              f"Δ={d['delta']*100:+.2f}pp CI[{d['ci'][0]*100:+.2f},{d['ci'][1]*100:+.2f}]",
              flush=True)

    res = {}
    for ph, v in report["phases"].items():
        res[ph] = v["delta_mech_minus_official"]
    if all(v["ci"][0] > 0 and v["delta"] >= 0.005 for v in res.values()):
        verdict = "POSITIVE"
    elif all(v["ci"][1] < 0.005 for v in res.values()):
        verdict = "DEFINITIVE_NEGATIVE_0.5pp"
    else:
        verdict = "UNRESOLVED_FINAL_BOUND"
    report["verdict"] = verdict
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    print(f"[verdict] {verdict}\n[out] {args.out}")


if __name__ == "__main__":
    main()
