"""dev6: is the opponent's next-hand intent predictable from visible information?

Protocol: docs/dev6_opponent_intent_prereg.md (written before any result).

Labels: runs/intent_labels.pt (10 weak intent classes, train Aug / val Sep / test Oct).
Baselines: prior, visible-prefix logistic, team-history prior, combined.
Final holdout: test (Oct); second holdout: val (Sep). Cluster bootstrap by match.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, balanced_accuracy_score, log_loss

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "runs/intent_labels.pt"
GAMES = ROOT / "data/processed/games.parquet"
HERO_META = ROOT / "runs/agent_kpl_v12_patch/hero_meta.npz"
REL = ROOT / "data/processed/camp_hero_relations_ui.npz"
HEROES = ROOT / "data/processed/heroes.parquet"
OUT = ROOT / "reports/dev6_opponent_intent.json"
OUT_MD = ROOT / "reports/dev6_opponent_intent.md"

PICK = ["P1_strength", "P2_combo", "P3_counter", "P4_replace", "P6_rolefill"]
BAN = ["B1_break_combo", "B2_deny_counter", "B3_protect", "B4_value_deny", "B5_cross_game"]
CLASSES = PICK + BAN
CLS_POS = {c: i for i, c in enumerate(CLASSES)}
ALPHA = 5.0
BOOT = 2000
SEED = 42


def load_context() -> dict:
    games = pd.read_parquet(GAMES)
    games["date"] = pd.to_datetime(games["date"])
    meta = np.load(HERO_META, allow_pickle=True)
    hid = [int(h) for h in meta["hero_ids"]]
    mp = {h: float(meta["meta_pick"][i]) for i, h in enumerate(hid)}
    mb = {h: float(meta["meta_ban"][i]) for i, h in enumerate(hid)}
    heroes = pd.read_parquet(HEROES)
    role = {int(r.hero_id): str(r.role) for r in heroes.itertuples(index=False)}
    rel = np.load(REL, allow_pickle=True)
    rel_ids = [int(h) for h in rel["hero_ids"]]
    ridx = {h: i for i, h in enumerate(rel_ids)}
    counter = np.asarray(rel["counter"], dtype=float)
    duo = np.asarray(rel["duo"], dtype=float)
    mid_date, mid_game = {}, {}
    for r in games.itertuples(index=False):
        k = int(r.match_id)
        mid_date[k] = np.datetime64(r.date, "D")
        mid_game[(k, int(r.game_no))] = r
    return {"mid_date": mid_date, "mid_game": mid_game, "mp": mp, "mb": mb,
            "role": role, "ridx": ridx, "counter": counter, "duo": duo}


def acting_team(rec, ctx) -> tuple[str, np.datetime64]:
    k, gno = int(rec["mid"]), int(rec["gno"])
    g = ctx["mid_game"].get((k, gno))
    if g is None:
        return "", ctx["mid_date"].get(k, np.datetime64("2020-01-01"))
    h = int(rec["action_hid"])
    blue = list(g.picks_blue) + list(g.bans_blue)
    red = list(g.picks_red) + list(g.bans_red)
    if h in blue and h not in red:
        team = str(g.blue_team_id)
    elif h in red and h not in blue:
        team = str(g.red_team_id)
    else:
        own = [int(x) for x in rec["own_picks"]]
        team = str(g.blue_team_id) if any(x in blue for x in own) else str(g.red_team_id)
    return team, ctx["mid_date"][k]


def state_features(rec, ctx) -> np.ndarray:
    own_p = [int(h) for h in rec["own_picks"]]
    opp_p = [int(h) for h in rec["opp_picks"]]
    own_b = [int(h) for h in rec["own_bans"]]
    opp_b = [int(h) for h in rec["opp_bans"]]
    ids = ctx["ridx"]
    ri = [ids[h] for h in own_p if h in ids]
    oj = [ids[h] for h in opp_p if h in ids]
    mp, mb = ctx["mp"], ctx["mb"]

    def mean(v, xs):
        vals = [v.get(h, 0.0) for h in xs]
        return float(np.mean(vals)) if vals else 0.0

    own_duo = float(ctx["duo"][ri][:, ri].mean()) if len(ri) > 1 else 0.0
    opp_duo = float(ctx["duo"][oj][:, oj].mean()) if len(oj) > 1 else 0.0
    ctr = float(ctx["counter"][ri][:, oj].mean()) if ri and oj else 0.0
    roles = {ctx["role"].get(h, "") for h in own_p} - {""}
    steps = len(own_p) + len(opp_p) + len(own_b) + len(opp_b)
    kind_ban = 1.0 if rec["kind"] == "ban" else 0.0
    ph = np.zeros(4)
    ph[int(rec["phase"])] = 1.0
    return np.array([
        kind_ban, *ph, steps / 20.0, 1.0 if steps == 0 else 0.0,
        len(own_p) / 5.0, len(opp_p) / 5.0, len(own_b) / 5.0, len(opp_b) / 5.0,
        mean(mp, own_p), mean(mp, opp_p), mean(mb, own_b), mean(mb, opp_b),
        mean(mp, own_b), mean(mp, opp_b), own_duo, opp_duo, ctr,
        len(roles) / 5.0, len(set(opp_b)) / 10.0,
    ], dtype=float)


def build_rows() -> list[dict]:
    ctx = load_context()
    cache = torch.load(LABELS, map_location="cpu", weights_only=False)
    rows = []
    for split in ("train", "val", "test"):
        for rec in cache[split]:
            if rec["label"] is None:
                continue
            team, date = acting_team(rec, ctx)
            rows.append({"split": split, "team": team, "date": date,
                         "mid": int(rec["mid"]), "gno": int(rec["gno"]),
                         "kind": rec["kind"], "label": rec["label"],
                         "x": state_features(rec, ctx)})
    print(f"[data] labelled rows={len(rows)} train={sum(r['split']=='train' for r in rows)} "
          f"val={sum(r['split']=='val' for r in rows)} test={sum(r['split']=='test' for r in rows)}",
          flush=True)
    return ctx, rows


def team_hist(row, pool: list[dict], global_prior: np.ndarray) -> np.ndarray:
    cnt = np.zeros(10)
    for r in pool:
        if r["team"] == row["team"] and r["kind"] == row["kind"] and r["date"] < row["date"]:
            cnt[CLS_POS[r["label"]]] += 1.0
    return (cnt + ALPHA * global_prior) / (cnt.sum() + ALPHA)


def fit_predict(train: list[dict], test: list[dict], kind: str,
                hist_for_train: dict[int, np.ndarray], test_hist: dict[int, np.ndarray],
                global_prior: np.ndarray):
    tr = [r for r in train if r["kind"] == kind]
    te = [r for r in test if r["kind"] == kind]
    if not tr or not te:
        return {}, {}
    cls = PICK if kind == "pick" else BAN
    ytr = [CLS_POS[r["label"]] for r in tr]
    yte = [CLS_POS[r["label"]] for r in te]
    prior = global_prior.copy()
    prior_probs = np.full((len(te), 10), prior)
    state = LogisticRegression(max_iter=2000, C=1.0).fit(
        np.array([r["x"] for r in tr]), ytr)
    st_probs = np.zeros((len(te), 10))
    st_probs[:, [CLS_POS[c] for c in cls]] = state.predict_proba(np.array([r["x"] for r in te]))
    combined_probs = np.zeros((len(te), 10))
    Xc = np.column_stack([
        np.array([r["x"] for r in te]),
        test_hist_for_rows(te, test_hist),
    ])
    Xtr_c = np.column_stack([
        np.array([r["x"] for r in tr]),
        hist_for_train_arrays(tr, hist_for_train),
    ])
    comb = LogisticRegression(max_iter=2000, C=1.0).fit(Xtr_c, ytr)
    combined_probs[:, [CLS_POS[c] for c in cls]] = comb.predict_proba(Xc)
    return {
        "Prior": prior_probs, "State": st_probs, "Combined": combined_probs,
        "TeamHist": test_hist_for_rows(te, test_hist),
    }, {"y": np.array(yte), "rows": te, "classes": cls}


def test_hist_for_rows(rows, hist_map):
    return np.array([hist_map[id(r)] for r in rows])


def hist_for_train_arrays(rows, hist_map):
    return np.array([hist_map[id(r)] for r in rows])


def metrics(y: np.ndarray, prob: np.ndarray) -> dict:
    pred = prob.argmax(1)
    return {"macro_f1": float(f1_score(y, pred, labels=range(10), average="macro", zero_division=0)),
            "bal_acc": float(balanced_accuracy_score(y, pred)),
            "logloss": float(log_loss(y, np.clip(prob, 1e-9, 1), labels=range(10)))}


def evaluate(holdout: str, rows: list[dict], boot: int, seed: int) -> dict:
    train = [r for r in rows if r["split"] != holdout and r["split"] != ("test" if holdout == "val" else "val")]
    if holdout == "test":
        train = [r for r in rows if r["split"] in ("train", "val")]
    else:
        train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == holdout]
    prior_counts = np.zeros(10)
    for r in train:
        prior_counts[CLS_POS[r["label"]]] += 1
    gp = (prior_counts + 1) / (prior_counts.sum() + 10)
    hist_train = {id(r): team_hist(r, train, gp) for r in train}
    hist_test = {id(r): team_hist(r, train + test, gp) for r in test}

    preds = {"Prior": np.zeros((len(test), 10)), "State": np.zeros((len(test), 10)),
             "Combined": np.zeros((len(test), 10)), "TeamHist": np.zeros((len(test), 10))}
    ys = []
    for kind in ("pick", "ban"):
        p, info = fit_predict(train, test, kind, hist_train, hist_test, gp)
        if not p:
            continue
        idx = [i for i, r in enumerate(test) if r["kind"] == kind]
        for name in preds:
            preds[name][idx] = p[name]
        ys.append(info)
    y = np.array([CLS_POS[r["label"]] for r in test])
    scores = {name: metrics(y, probs) for name, probs in preds.items()}

    # cluster bootstrap by match: rebuild predictions by resampling matches
    matches = np.array([r["mid"] for r in test])
    um = np.unique(matches)
    gid = [np.flatnonzero(matches == m) for m in um]
    rng = np.random.default_rng(seed)
    boots = {name: [] for name in preds}
    for _ in range(boot):
        pick = rng.integers(0, len(um), len(um))
        idx = np.concatenate([gid[i] for i in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        for name, probs in preds.items():
            boots[name].append(f1_score(y[idx], probs[idx].argmax(1),
                                        labels=range(10), average="macro", zero_division=0))
    boot_arr = {k: np.array(v) for k, v in boots.items()}
    deltas = {
        "State-Prior": boot_arr["State"] - boot_arr["Prior"],
        "Combined-Prior": boot_arr["Combined"] - boot_arr["Prior"],
    }
    ci = {k: [float(np.percentile(v, 1.25)), float(np.percentile(v, 98.75))]
          for k, v in deltas.items()}
    point = {k: float(v.mean()) for k, v in deltas.items()}
    return {"holdout": holdout, "n_decisions": len(test), "n_matches": len(um),
            "scores": scores, "delta_macro_f1": point, "delta_ci97_5": ci,
            "by_kind": {k: {"n": len(i)} for k, i in
                        (("pick", np.flatnonzero(np.array([r["kind"] for r in test]) == "pick")),
                         ("ban", np.flatnonzero(np.array([r["kind"] for r in test]) == "ban")))}}


def main() -> None:
    ctx, rows = build_rows()
    evals = {h: evaluate(h, rows, BOOT, SEED) for h in ("test", "val")}
    t = evals["test"]
    c1 = t["delta_ci97_5"]["State-Prior"]
    c2 = t["delta_ci97_5"]["Combined-Prior"]
    p1, p2 = t["delta_macro_f1"]["State-Prior"], t["delta_macro_f1"]["Combined-Prior"]
    v1 = evals["val"]["delta_macro_f1"]["State-Prior"]
    v2 = evals["val"]["delta_macro_f1"]["Combined-Prior"]
    if c1[0] > 0 and c2[0] > 0 and min(v1, v2) > 0:
        verdict = "POSITIVE"
    elif c1[1] < 0.02 and c2[1] < 0.02:
        verdict = "DEFINITIVE_NEGATIVE_2pp"
    else:
        verdict = "UNRESOLVED_FINAL_BOUND"
    out = {"prereg": "docs/dev6_opponent_intent_prereg.md",
           "boot": BOOT, "alpha_bonferroni": 0.025, "verdict": verdict,
           "evals": evals}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# dev6：对手下一手意图可预测性", "",
             "预注册：`docs/dev6_opponent_intent_prereg.md`（结果前写死）。", "",
             "| 留出 | n 决策 / n 大场 | 模型 | macro-F1 | balanced acc | log-loss |",
             "|---|---:|---|---:|---:|---:|"]
    for h, e in evals.items():
        for name, s in e["scores"].items():
            lines.append(f"| {h} | {e['n_decisions']} / {e['n_matches']} | {name} | "
                         f"{s['macro_f1']:.4f} | {s['bal_acc']:.4f} | {s['logloss']:.4f} |")
    lines += ["", "主对比（Δ macro-F1，97.5% 按大场聚类 bootstrap CI）：", ""]
    for name in ("State-Prior", "Combined-Prior"):
        c = t["delta_ci97_5"][name]
        lines.append(f"- {name}: {t['delta_macro_f1'][name]:+.4f} "
                     f"[{c[0]:+.4f}, {c[1]:+.4f}]；9月同口径 "
                     f"{evals['val']['delta_macro_f1'][name]:+.4f}")
    lines += ["", f"**判定：{verdict}**", ""]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": verdict, "test": t, "val": v1 and evals["val"]},
                     ensure_ascii=False, indent=2)[:4000])
    print(f"[out] {OUT}")


if __name__ == "__main__":
    main()
