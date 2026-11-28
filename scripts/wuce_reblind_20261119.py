"""Re-run the Wuce BP blind test against the CURRENT deployed selector (v29np).

Same states as the 2026-11-10 pilot (runs/wuce_bench_20.json, 20 games x 20
decisions), same metric (agreement with the coach's actual Ban/Pick), but:

  - Wuce side: fresh live calls to wucebp.top /api/ai/decide (CSRF + signed
    logic.js token, scraped from the page at run time).
  - Our side: the CURRENT deployed selector v29np (ban=v29 attention head,
    pick=v29np MLP head), via the same serve path used by forward_nov.py.

Writes raw per-decision results to reports/wuce_reblind_20261119.json and
prints Top-1/Top-3 overall/Ban/Pick plus a paired bootstrap for Top-3.

Usage:
    python scripts/wuce_reblind_20261119.py --stage wuce    # fetch Wuce candidates
    python scripts/wuce_reblind_20261119.py --stage ours    # score our selector
    python scripts/wuce_reblind_20261119.py --stage report  # combine + stats
"""
from __future__ import annotations
import os

import argparse
import http.cookiejar
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

BASE = "https://wucebp.top"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36")


# --------------------------------------------------------------------------
# Stage 1: Wuce API
# --------------------------------------------------------------------------
def _wuce_opener():
    cj = http.cookiejar.CookieJar()
    op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
    headers = {"User-Agent": UA, "Accept-Language": "zh-CN,zh;q=0.9"}
    home = op.open(urllib.request.Request(BASE + "/", headers=headers), timeout=30).read().decode("utf-8", "ignore")
    tok = re.search(r'window\.__CSRF_TOKEN__="([^"]+)"', home).group(1)
    return op, headers, tok


def fetch_wuce(op, headers, tok, st: dict) -> dict:
    body = {k: st.get(k) for k in (
        "availableHeroes", "myPicks", "enemyPicks", "myBans", "enemyBans",
        "allPicks", "allBans")}
    body.update({
        "type": st["type"], "slotCount": 1, "aiSide": st["side"],
        "strategy": "4|3|2|0|1", "mode": "ai", "currentGroupIndex": 0,
        "seriesRoundNumber": 1, "phaseSlots": [], "decisionSerial": 1,
        "kplHeroPositions": {}, "usedHeroes": [], "seriesUsage": {"blue": [], "red": []},
    })
    h = dict(headers)
    h.update({"Content-Type": "application/json", "X-CSRF-Token": tok,
              "Referer": BASE + "/", "Origin": BASE, "Accept": "application/json"})
    req = urllib.request.Request(BASE + "/api/ai/decide", data=json.dumps(body).encode(),
                                 headers=h, method="POST")
    r = op.open(req, timeout=120)
    return json.loads(r.read().decode("utf-8"))


def stage_wuce(out_path: Path, limit: int | None):
    states = json.load(open(ROOT / "runs/wuce_bench_20.json", encoding="utf-8"))
    if limit:
        states = states[:limit]
    op, headers, tok = _wuce_opener()
    out = []
    for gi, g in enumerate(states):
        game = {"match_id": g["match_id"], "date": g.get("date"), "rows": []}
        for st in g["steps"]:
            rec = {"step": st["step"], "side": st["side"], "type": st["type"],
                   "actual": st["actual"]}
            try:
                d = fetch_wuce(op, headers, tok, st)
                dm = d.get("decisionMeta", {})
                rec["top"] = [x.get("name") if isinstance(x, dict) else x
                              for x in dm.get("topCandidates", [])]
                rec["final"] = [x.get("name") if isinstance(x, dict) else x
                                for x in d.get("finalHeroes", [])]
                rec["elapsedMs"] = dm.get("elapsedMs")
                rec["err"] = None
            except Exception as e:
                rec["top"] = []
                rec["final"] = []
                rec["err"] = repr(e)
            game["rows"].append(rec)
            print(f"[wuce] {g['match_id']} step {st['step']:2d} {st['type']:4s} "
                  f"actual={st['actual']:8s} top3={rec['top'][:3]} err={rec['err']}", flush=True)
            time.sleep(0.35)  # low-frequency: be polite to the site
        out.append(game)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[wuce] saved {out_path} ({len(out)} games)")


def _rank(rec: dict) -> int | None:
    """1-based rank of the actual hero in the recommendation list (None if absent)."""
    top = rec.get("top") or []
    names = [x.get("name") if isinstance(x, dict) else x for x in top]
    return names.index(rec["actual"]) + 1 if rec["actual"] in names else None


# --------------------------------------------------------------------------
# Stage 2: our selector v29np
# --------------------------------------------------------------------------
def stage_ours(out_path: Path, limit: int | None):
    import pandas as pd
    import torch
    from kplbp.env.draft import DraftState, HeroTable, apply_meta_override
    from kplbp.paths import HEROES_PARQUET
    from kplbp.rl.policy import DraftPolicy
    from kplbp.rl.seq_policy import SeqDraftPolicy
    from kplbp.rl.seq_runtime import SeqBlendRuntime
    from kplbp.rl.selector_runtime import BLEND_W, load_selector_assist
    from evaluate_camp_relation_prior import load_relation_matrices
    import train_bc_seq as seq

    torch.set_num_threads(1)
    model_dir = ROOT / "runs/agent_kpl_v12_patch"
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(
        (ROOT / "data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    table = HeroTable.from_frame(heroes, hero_ids)
    apply_meta_override(table, model_dir / "hero_meta.npz")
    name_to_id = dict(zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int)))
    id_to_name = {v: k for k, v in name_to_id.items()}
    pos_of = {hid: i for i, hid in enumerate(table.hero_ids)}

    ppo = DraftPolicy.load(model_dir / "policy_ppo.pt")
    s1 = SeqDraftPolicy.load(model_dir / "policy_seq.pt")
    s2 = SeqDraftPolicy.load(model_dir / "policy_seq_s43.pt")
    runtime = SeqBlendRuntime(ppo=ppo, seq=s1, seq2=s2, table=table, seq_weights=BLEND_W, temperature=1.0)
    counter, duo, trio, _stats = load_relation_matrices(
        ROOT / "data/processed/camp_hero_relations_ui.jsonl", table.hero_ids, name_to_id)
    rel_ids = tuple(int(h) for h in table.hero_ids)
    runtime.set_relation_prior(counter=counter, duo=duo, trio=trio, hero_ids=rel_ids,
                               alpha_pick=0.0, alpha_ban=0.0, w_duo_pick=0.5, w_duo_ban=1.0)
    meta = np.load(ROOT / "data/processed/91m/meta_prior.npz")
    runtime.set_meta_prior(dates=tuple(str(x) for x in meta["dates"].tolist()),
                           matrix=meta["prior"],
                           hero_ids=tuple(int(x) for x in meta["hero_ids"].tolist()), alpha=0.40)
    raw_games = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"
    lineups, vocab, pool_arr, form_map = seq.build_player_context(raw_games, table, "2026-07-01")
    runtime.player_pool = torch.as_tensor(pool_arr, dtype=torch.float32)
    ranked_meta = ROOT / "data/processed/camp_ranked_meta.npz"

    assists = {}
    for phase, path in (("ban", "runs/selector_v29_ens_ban.pt"),
                        ("pick", "runs/selector_v29np_ens_pick.pt")):
        assists[phase] = load_selector_assist(
            base=runtime,
            v9_paths=[ROOT / "runs/bc_seq_v9a42" / "policy_seq.pt",
                      ROOT / "runs/bc_seq_v9a43" / "policy_seq.pt"],
            selector_path=ROOT / path, counter=counter, duo=duo,
            rel_hero_ids=rel_ids, ranked_meta_path=ranked_meta,
        )
    print(f"[ours] selector phases: {sorted(assists)}", flush=True)

    # The Wuce states are November matches; lineups are absent from the local
    # archive, so (exactly like forward_nov.py) every player falls back to the
    # unknown-player embedding. Without these attrs _player_vec returns None and
    # the feature vector is too short for the v29 48-dim attention head.
    runtime.blue_ids = torch.zeros(5, dtype=torch.long)
    runtime.blue_roles = torch.zeros(5, dtype=torch.long)
    runtime.red_ids = torch.zeros(5, dtype=torch.long)
    runtime.red_roles = torch.zeros(5, dtype=torch.long)
    runtime.current_date = "2026-11-08"

    states = json.load(open(ROOT / "runs/wuce_bench_20.json", encoding="utf-8"))
    if limit:
        states = states[:limit]
    out = []
    for g in states:
        game = {"match_id": g["match_id"], "date": g.get("date"), "rows": []}
        for st in g["steps"]:
            # rebuild DraftState from the pre-decision cumulative pools.
            # DraftState.bans()/picks() hold HERO IDs (not table positions) —
            # prefix_from_state/legal_mask do table.hero_ids.index(hid) themselves.
            ab, ap = st["allBans"], st["allPicks"]
            blue_bans = [name_to_id[n] for n in ab["blue"] if n in name_to_id]
            red_bans = [name_to_id[n] for n in ab["red"] if n in name_to_id]
            blue_picks = [name_to_id[n] for n in ap["blue"] if n in name_to_id]
            red_picks = [name_to_id[n] for n in ap["red"] if n in name_to_id]
            state = DraftState(
                hero_table=table, rules_ban_count=5, fearless=True,
                sequence_template="kpl", bo=7, game_index=1,
                series_score_blue=0, series_score_red=0,
                blue_used=set(), red_used=set(),
            )
            state.step = int(st["step"])
            state.blue_bans, state.red_bans = blue_bans, red_bans
            state.blue_picks, state.red_picks = blue_picks, red_picks
            phase = "ban" if st["type"] == "ban" else "pick"
            rec = {"step": st["step"], "side": st["side"], "type": st["type"],
                   "actual": st["actual"]}
            try:
                o = assists[phase].topk(state, k=8)
                sel = o.get("selector") or []
                rec["top"] = [id_to_name.get(int(x["hero_id"]), str(x["hero_id"])) for x in sel]
                rec["err"] = None
            except Exception as e:
                rec["top"] = []
                rec["err"] = repr(e)
            game["rows"].append(rec)
            print(f"[ours] {g['match_id']} step {st['step']:2d} {st['type']:4s} "
                  f"actual={st['actual']:8s} top3={rec['top'][:3]} err={rec['err']}", flush=True)
        out.append(game)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[ours] saved {out_path} ({len(out)} games)")


# --------------------------------------------------------------------------
# Stage 3: combine + paired bootstrap
# --------------------------------------------------------------------------
def _metrics(rows: list[dict]) -> dict:
    ban = [r for r in rows if r["type"] == "ban"]
    pick = [r for r in rows if r["type"] == "pick"]
    def acc(rs):
        ranks = [_rank(r) for r in rs]
        n = len(ranks)
        return {"n": n,
                "top1": sum(1 for x in ranks if x == 1) / n if n else 0,
                "top3": sum(1 for x in ranks if x is not None and x <= 3) / n if n else 0}
    return {"overall": acc(rows), "ban": acc(ban), "pick": acc(pick)}


def stage_report(wuce_path: Path, ours_path: Path, n_boot: int = 4000, seed: int = 11):
    wuce = json.load(open(wuce_path, encoding="utf-8"))
    ours = json.load(open(ours_path, encoding="utf-8"))
    assert len(wuce) == len(ours)
    # align by (match_id, step)
    ours_idx = {}
    for g in ours:
        for r in g["rows"]:
            ours_idx[(g["match_id"], r["step"])] = r
    pairs = []
    for g in wuce:
        for wr in g["rows"]:
            k = (g["match_id"], wr["step"])
            if k not in ours_idx:
                continue
            orow = ours_idx[k]
            if wr.get("err") or orow.get("err") or not wr.get("top") or not orow.get("top"):
                continue
            pairs.append({"match_id": g["match_id"], "step": wr["step"], "type": wr["type"],
                          "wuce": wr, "ours": orow})
    print(f"[report] paired decisions: {len(pairs)}")

    wm = _metrics([p["wuce"] for p in pairs])
    om = _metrics([p["ours"] for p in pairs])
    print("\n=== agreement with coach ===")
    for name, m in (("Wuce D4.0", wm), ("ours v29np", om)):
        for seg in ("overall", "ban", "pick"):
            a = m[seg]
            print(f"  {name:10s} {seg:8s} n={a['n']:3d}  Top1={a['top1']:.1%}  Top3={a['top3']:.1%}")

    # paired bootstrap on overall Top-3 (ours - wuce)
    rng = np.random.default_rng(seed)
    n = len(pairs)
    def top3(row):
        r = _rank(row)
        return 1 if (r is not None and r <= 3) else 0
    diff = np.array([top3(p["ours"]) - top3(p["wuce"]) for p in pairs], dtype=float)
    boots = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"\npaired bootstrap Top-3 (ours - Wuce): {diff.mean()*100:+.2f}pp "
          f"95% CI [{lo*100:+.2f}, {hi*100:+.2f}]")

    # write full report
    rep = {"date": "2026-11-19", "model": "selector v29np (deployed) vs Wuce D4.0 (live API)",
           "states": "runs/wuce_bench_20.json (20 games x 20 decisions)",
           "pairs": len(pairs), "wuce": wm, "ours": om,
           "paired_bootstrap_top3": {"diff_pp": diff.mean() * 100, "ci95_pp": [lo * 100, hi * 100],
                                     "n_boot": n_boot},
           "decisions": [{"match_id": p["match_id"], "step": p["step"], "type": p["type"],
                          "actual": p["wuce"]["actual"],
                          "wuce_top": p["wuce"]["top"][:3], "ours_top": p["ours"]["top"][:3],
                          "wuce_rank": _rank(p["wuce"]), "ours_rank": _rank(p["ours"])}
                         for p in pairs]}
    out = ROOT / "reports/wuce_reblind_20261119.json"
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[report] saved {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["wuce", "ours", "report"])
    ap.add_argument("--limit", type=int, default=None, help="limit games (for a quick smoke test)")
    args = ap.parse_args()
    if args.stage == "wuce":
        stage_wuce(ROOT / "reports/wuce_reblind_wuce_raw.json", args.limit)
    elif args.stage == "ours":
        stage_ours(ROOT / "reports/wuce_reblind_ours_raw.json", args.limit)
    else:
        stage_report(ROOT / "reports/wuce_reblind_wuce_raw.json",
                     ROOT / "reports/wuce_reblind_ours_raw.json")


if __name__ == "__main__":
    main()
