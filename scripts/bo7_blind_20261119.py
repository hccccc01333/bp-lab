"""Full BO7 global-BP (Fearless) blind test: v29np selector vs Wuce D4.0.

Replays complete BO7 series from the local archive, carrying the cross-game
Fearless used-pool across games (global BP), and at every one of the 20 BP
decisions per game asks BOTH systems for their next-action recommendation under
the identical state. Metric = agreement with the coach's actual action.

This is the 'complete BO7, multiple games, global BP' setting (as opposed to the
game-1-only pilot). Games come from the latest BO7 series in the local archive
(2026-10, 11 series); note these are in/near the training window, not OOS — the
comparison is still fair because both systems only do inference.

Usage:
    python scripts/bo7_blind_20261119.py --stage states   # build replay states
    python scripts/bo7_blind_20261119.py --stage wuce     # live Wuce calls
    python scripts/bo7_blind_20261119.py --stage ours     # v29np scoring
    python scripts/bo7_blind_20261119.py --stage report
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

from kplbp.env.blind import BlindPickState  # noqa: E402

ARCHIVE = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/history/20260004/matches"
BASE = "https://wucebp.top"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36")


class BlindPickForSelector(BlindPickState):
    """Game-7 blind pick adapter for the selector runtime.

    Subclasses BlindPickState so that prefix_from_state() and observe() keep
    the simultaneity semantics (opponent picks hidden, mirrors allowed).
    SelectorAssist additionally needs bans() and _phase_index(); the archive
    records the real (interleaved) camp order, so current_side follows the
    recorded action rather than blue-5-then-red-5.
    """

    def __init__(self, hero_table, blue_team, red_team, score, side_seq):
        super().__init__(hero_table=hero_table, game_index=7,
                         series_score_blue=score[0], series_score_red=score[1])
        self.blue_team, self.red_team = blue_team, red_team
        self._side_seq = list(side_seq)
        self._act_idx = 0
        self.step = 0

    @property
    def n_steps(self):
        return max(len(self._side_seq), 10)

    @property
    def current_side(self):
        return self._side_seq[min(self._act_idx, len(self._side_seq) - 1)]

    @property
    def current_action(self):
        return "pick"

    @property
    def done(self):
        return self._act_idx >= len(self._side_seq)

    def bans(self, side):
        return []

    def used(self, side):
        return set()

    def _phase_index(self):
        return 3

    def legal_mask(self):
        return self.legal_mask_for(self.current_side)

    def observe(self, side=None):
        return super().observe(side or self.current_side)

    def apply_hero_id(self, hid):
        self.picks(self.current_side).append(int(hid))
        self._act_idx += 1
        self.step = (len(self.picks("blue")) if self.current_side == "blue"
                     else 5 + len(self.picks("red")))


# --------------------------------------------------------------------------
# Stage 1: build full-series replay states with cross-game Fearless pool
# --------------------------------------------------------------------------
def stage_states(out_path: Path, oos: bool = False):
    """Replay BO7 series with TEAM-ID keyed Fearless pools.

    Fixes over the original side-keyed replay:
      * camps swap sides across games; the used pool belongs to the team, not
        to "blue"/"red".  We map team_id -> current side per game.
      * availableHeroes comes from DraftState.legal_mask(), which blocks only
        own-used heroes on picks and only opponent-used heroes on bans
        (KPL 6.2).  The old code blocked BOTH sides' pools on every step.
      * game 7 is blind pick: no bans, no cross-game restriction, opponent's
        picks hidden.  It gets a BlindPickForSelector state instead of being
        skipped for BP-order mismatch.
    """
    import pandas as pd
    from kplbp.env.draft import DraftState, HeroTable
    from kplbp.paths import HEROES_PARQUET

    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(
        (ROOT / "data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    table = HeroTable.from_frame(heroes, hero_ids)
    id_to_name = dict(zip(heroes["hero_id"].astype(int), heroes["hero_name"].astype(str)))

    if oos:
        files = []
        for f in sorted(ARCHIVE.glob("202611*.json")):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                seqs = [int(b.get("battle_seq", 0)) for b in d.get("battles", [])]
                if seqs and max(seqs) >= 4:
                    files.append(f)
            except Exception:
                pass
        print(f"[states] OOS November BO7 series: {len(files)}")
    else:
        series = pd.read_parquet(ROOT / "data/processed/series.parquet")
        bo7_ids = set(series[series["bo"] == 7]["match_id"].astype(str))
        files = sorted(f for f in ARCHIVE.glob("*.json") if f.stem in bo7_ids)
        print(f"[states] BO7 series in archive: {len(files)}")

    out = []
    n_forced = 0
    for mf in files:
        d = json.loads(mf.read_text(encoding="utf-8"))
        battles = sorted(d["battles"], key=lambda b: int(b.get("battle_seq", 0)))
        # Fearless pools are per TEAM, never per side.
        team_used: dict[str, set[int]] = {}
        team_picked: dict[str, set[int]] = {}
        score = {"blue": 0, "red": 0}
        game_recs = []
        for b in battles:
            seq = int(b.get("battle_seq", 0))
            blue_team = str((b.get("camp1") or {}).get("team_id") or "c1")
            red_team = str((b.get("camp2") or {}).get("team_id") or "c2")
            c2s = {1: "blue", 2: "red"}
            acts = b["bp_list"]
            blind = (seq == 7 and acts and
                     all(int(a.get("is_ban_or_pick", 0)) == 1 for a in acts))

            if blind:
                side_seq = [c2s.get(int(a.get("camp", 0)), "blue") for a in acts]
                st = BlindPickForSelector(table, blue_team, red_team,
                                          [score["blue"], score["red"]], side_seq)
            else:
                st = DraftState(
                    hero_table=table, rules_ban_count=5, fearless=True,
                    sequence_template="kpl", bo=7, game_index=seq,
                    series_score_blue=score["blue"], series_score_red=score["red"],
                    blue_used=set(team_used.get(blue_team, set())),
                    red_used=set(team_used.get(red_team, set())),
                )

            state_rows = []
            for step, act in enumerate(acts):
                camp = int(act.get("camp", 0))
                side = c2s.get(camp, "blue")
                kind = "pick" if int(act.get("is_ban_or_pick", 0)) == 1 else "ban"
                hid = int(act["hero_id"])
                if not blind and (kind, side) != (st.current_action, st.current_side):
                    state_rows = None
                    break

                def names(ids):
                    return [id_to_name[h] for h in ids if h in id_to_name]

                if blind:
                    avail_ids = [h for h, ok in zip(table.hero_ids, st.legal_mask()) if ok]
                    my_side, opp_side = side, ("red" if side == "blue" else "blue")
                    series_used = {"blue": [], "red": []}
                else:
                    avail_ids = st.legal_hero_ids()
                    my_side, opp_side = st.current_side, ("red" if st.current_side == "blue" else "blue")
                    series_used = {"blue": names(st.used("blue")), "red": names(st.used("red"))}

                forced = not blind and not st.is_legal_hero_id(hid)
                n_forced += int(forced)
                state_rows.append({
                    "match_id": mf.stem, "game": seq, "step": step,
                    "side": side, "type": kind, "actual": id_to_name.get(hid, str(hid)),
                    "myPicks": names(st.picks(my_side)),
                    "enemyPicks": names(st.picks(opp_side)) if not blind else [],
                    "myBans": names(st.bans(my_side)),
                    "enemyBans": names(st.bans(opp_side)),
                    "allPicks": {"blue": names(st.picks("blue")), "red": names(st.picks("red"))},
                    "allBans": {"blue": names(st.bans("blue")), "red": names(st.bans("red"))},
                    "seriesUsed": series_used,
                    "availableHeroes": [{"name": id_to_name[h], "role": []}
                                        for h in avail_ids if h in id_to_name],
                    "_blue_picks": list(st.picks("blue")), "_red_picks": list(st.picks("red")),
                    "_blue_bans": list(st.bans("blue")), "_red_bans": list(st.bans("red")),
                    "_blue_used": sorted(st.used("blue")), "_red_used": sorted(st.used("red")),
                    "_blue_team": blue_team, "_red_team": red_team,
                    "_blind": blind, "_forced": forced,
                    "_act_idx": int(st._act_idx) if blind else step,
                    "_score": [score["blue"], score["red"]],
                })
                # Coach actions can violate our engine's mask (KPL 6.2 corner
                # cases); force-apply so the real decision is still replayed.
                # Both systems score under the same engine mask, so the step is
                # fair -- it is simply unhittable for both.
                if blind or kind == "pick":
                    st.picks(side).append(hid)
                    if not blind and st.fearless:
                        st.used(side).add(hid)
                else:
                    st.bans(side).append(hid)
                if blind:
                    st._act_idx += 1
                    st.step = (len(st.picks("blue")) if side == "blue"
                               else 5 + len(st.picks("red")))
                else:
                    st.step += 1
            if state_rows is None:
                continue
            winner = int(b.get("win_camp", 0))
            win_side = c2s.get(winner)
            if win_side:
                score[win_side] += 1
            if not blind:
                team_used.setdefault(blue_team, set()).update(st.picks("blue"))
                team_used.setdefault(red_team, set()).update(st.picks("red"))
            game_recs.append({"game": seq, "rows": state_rows,
                              "blind": blind, "blue_team": blue_team, "red_team": red_team})
        if game_recs:
            out.append({"match_id": mf.stem, "games": game_recs})
    out_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    n_games = sum(len(m["games"]) for m in out)
    n_dec = sum(len(g["rows"]) for m in out for g in m["games"])
    n_blind = sum(1 for m in out for g in m["games"] if g.get("blind"))
    print(f"[states] saved {out_path}: {len(out)} series, {n_games} games "
          f"({n_blind} blind g7), {n_dec} decisions, {n_forced} forced/illegal actions")


# --------------------------------------------------------------------------
# Stage 2: Wuce API (with cross-game seriesUsage)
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
        "seriesRoundNumber": st["game"], "phaseSlots": [], "decisionSerial": st["step"] + 1,
        "kplHeroPositions": {},
        "usedHeroes": st["seriesUsed"]["blue"] + st["seriesUsed"]["red"],
        "seriesUsage": st["seriesUsed"],
    })
    h = dict(headers)
    h.update({"Content-Type": "application/json", "X-CSRF-Token": tok,
              "Referer": BASE + "/", "Origin": BASE, "Accept": "application/json"})
    req = urllib.request.Request(BASE + "/api/ai/decide", data=json.dumps(body).encode(),
                                 headers=h, method="POST")
    r = op.open(req, timeout=120)
    return json.loads(r.read().decode("utf-8"))


def stage_wuce(states_path: Path, out_path: Path, limit: int | None,
               retry: bool = False):
    """Call Wuce for every state.  With ``retry``, keep already-good rows and
    only re-request failures (network hiccups are common on this endpoint)."""
    series = json.loads(states_path.read_text(encoding="utf-8"))
    if limit:
        series = series[:limit]
    prior = {}
    if retry and out_path.exists():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        prior = {(m["match_id"], g["game"], r["step"]): r
                 for m in old for g in m["games"] for r in g["rows"]}
    op, headers, tok = _wuce_opener()
    out = []
    for m in series:
        games = []
        for g in m["games"]:
            rows = []
            for st in g["rows"]:
                key = (m["match_id"], g["game"], st["step"])
                old = prior.get(key)
                if old and not old.get("err") and old.get("top"):
                    rows.append(old)
                    continue
                rec = {"game": g["game"], "step": st["step"], "side": st["side"],
                       "type": st["type"], "actual": st["actual"]}
                try:
                    d = fetch_wuce(op, headers, tok, st)
                    dm = d.get("decisionMeta", {})
                    rec["top"] = [x.get("name") if isinstance(x, dict) else x
                                  for x in dm.get("topCandidates", [])]
                    rec["err"] = None
                except Exception as e:
                    rec["top"] = []
                    rec["err"] = repr(e)
                rows.append(rec)
                time.sleep(0.3)
            games.append({"game": g["game"], "rows": rows})
            print(f"[wuce] {m['match_id']} g{g['game']} ok={sum(1 for r in rows if not r['err'])}/{len(rows)}", flush=True)
        out.append({"match_id": m["match_id"], "games": games})
    out_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"[wuce] saved {out_path}")


# --------------------------------------------------------------------------
# Stage 3: our selector v29np (full DraftState with cross-game used)
# --------------------------------------------------------------------------
def stage_ours(states_path: Path, out_path: Path):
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
    md = ROOT / "runs/agent_kpl_v12_patch"
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(
        (ROOT / "data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    table = HeroTable.from_frame(heroes, hero_ids)
    apply_meta_override(table, md / "hero_meta.npz")
    n2i = dict(zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int)))
    id_to_name = {v: k for k, v in n2i.items()}

    rt = SeqBlendRuntime(ppo=DraftPolicy.load(md / "policy_ppo.pt"),
                         seq=SeqDraftPolicy.load(md / "policy_seq.pt"),
                         seq2=SeqDraftPolicy.load(md / "policy_seq_s43.pt"),
                         table=table, seq_weights=BLEND_W, temperature=1.0)
    counter, duo, trio, _ = load_relation_matrices(
        ROOT / "data/processed/camp_hero_relations_ui.jsonl", table.hero_ids, n2i)
    rel = tuple(int(h) for h in table.hero_ids)
    rt.set_relation_prior(counter=counter, duo=duo, trio=trio, hero_ids=rel,
                          alpha_pick=0.0, alpha_ban=0.0, w_duo_pick=0.5, w_duo_ban=1.0)
    meta = np.load(ROOT / "data/processed/91m/meta_prior.npz")
    rt.set_meta_prior(dates=tuple(str(x) for x in meta["dates"].tolist()),
                      matrix=meta["prior"],
                      hero_ids=tuple(int(x) for x in meta["hero_ids"].tolist()), alpha=0.40)
    raw = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"
    _ln, _vb, pool, _fm = seq.build_player_context(raw, table, "2026-07-01")
    rt.player_pool = torch.as_tensor(pool, dtype=torch.float32)
    assists = {}
    for phase, path in (("ban", "runs/selector_v29_ens_ban.pt"),
                        ("pick", "runs/selector_v29np_ens_pick.pt")):
        assists[phase] = load_selector_assist(
            base=rt,
            v9_paths=[ROOT / "runs/bc_seq_v9a42" / "policy_seq.pt",
                      ROOT / "runs/bc_seq_v9a43" / "policy_seq.pt"],
            selector_path=ROOT / path, counter=counter, duo=duo,
            rel_hero_ids=rel, ranked_meta_path=ROOT / "data/processed/camp_ranked_meta.npz")
    # October games: real lineups present in raw archive, but use unknown embedding
    # to stay consistent with the deployed forward path (and the Wuce side has none).
    rt.blue_ids = torch.zeros(5, dtype=torch.long)
    rt.blue_roles = torch.zeros(5, dtype=torch.long)
    rt.red_ids = torch.zeros(5, dtype=torch.long)
    rt.red_roles = torch.zeros(5, dtype=torch.long)

    series = json.loads(states_path.read_text(encoding="utf-8"))
    out = []
    for m in series:
        games = []
        for g in m["games"]:
            rows = []
            for st in g["rows"]:
                if st.get("_blind"):
                    # Game 7: blind pick, no series usage restriction; opponent
                    # picks are hidden by BlindPickState.observe().
                    side_seq = [r["side"] for r in g["rows"]]
                    state = BlindPickForSelector(
                        table, st["_blue_team"], st["_red_team"],
                        st["_score"], side_seq)
                    state.step = int(st["step"])
                    state.blue_picks = list(st["_blue_picks"])
                    state.red_picks = list(st["_red_picks"])
                    state._act_idx = int(st["_act_idx"])
                else:
                    state = DraftState(
                        hero_table=table, rules_ban_count=5, fearless=True,
                        sequence_template="kpl", bo=7, game_index=g["game"],
                        series_score_blue=st["_score"][0], series_score_red=st["_score"][1],
                        blue_used=set(st["_blue_used"]), red_used=set(st["_red_used"]),
                    )
                    state.step = int(st["step"])
                    state.blue_picks = list(st["_blue_picks"]); state.red_picks = list(st["_red_picks"])
                    state.blue_bans = list(st["_blue_bans"]); state.red_bans = list(st["_red_bans"])
                rt.current_date = "2026-10-20"
                rec = {"game": g["game"], "step": st["step"], "side": st["side"],
                       "type": st["type"], "actual": st["actual"]}
                try:
                    o = assists["ban" if st["type"] == "ban" else "pick"].topk(state, k=8)
                    rec["top"] = [id_to_name.get(int(x["hero_id"]), str(x["hero_id"]))
                                  for x in (o.get("selector") or [])]
                    rec["err"] = None
                except Exception as e:
                    rec["top"] = []
                    rec["err"] = repr(e)
                rows.append(rec)
            games.append({"game": g["game"], "rows": rows})
            print(f"[ours] {m['match_id']} g{g['game']} ok={sum(1 for r in rows if not r['err'])}/{len(rows)}", flush=True)
        out.append({"match_id": m["match_id"], "games": games})
    out_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"[ours] saved {out_path}")


# --------------------------------------------------------------------------
# Stage 4: report
# --------------------------------------------------------------------------
def _rank(rec):
    names = [x.get("name") if isinstance(x, dict) else x for x in (rec.get("top") or [])]
    return names.index(rec["actual"]) + 1 if rec["actual"] in names else None


def stage_report(wuce_path: Path, ours_path: Path, out_path: Path, n_boot=4000, seed=11):
    wuce = json.loads(wuce_path.read_text(encoding="utf-8"))
    ours = json.loads(ours_path.read_text(encoding="utf-8"))
    ow = {(m["match_id"], g["game"]): g for m in ours for g in m["games"]}
    pairs = []
    for m in wuce:
        for g in m["games"]:
            og = ow.get((m["match_id"], g["game"]))
            if not og:
                continue
            orows = {r["step"]: r for r in og["rows"]}
            for wr in g["rows"]:
                orow = orows.get(wr["step"])
                if not orow or wr.get("err") or orow.get("err") or not wr.get("top") or not orow.get("top"):
                    continue
                pairs.append({"match_id": m["match_id"], "game": g["game"], "step": wr["step"],
                              "type": wr["type"], "w": wr, "o": orow})

    def acc(rs):
        ranks = [_rank(r) for r in rs]
        n = len(ranks)
        return {"n": n,
                "top1": sum(1 for x in ranks if x == 1) / n if n else 0,
                "top3": sum(1 for x in ranks if x is not None and x <= 3) / n if n else 0}

    print(f"[report] paired decisions: {len(pairs)}")
    for label, key in (("Wuce D4.0", "w"), ("ours v29np", "o")):
        segs = {
            "overall": pairs,
            "ban": [p for p in pairs if p["type"] == "ban"],
            "pick": [p for p in pairs if p["type"] == "pick"],
            "g1": [p for p in pairs if p["game"] == 1],
            "g2-7": [p for p in pairs if p["game"] >= 2],
        }
        print(f"\n{label}:")
        for s, rs in segs.items():
            a = acc([p[key] for p in rs])
            print(f"  {s:8s} n={a['n']:4d}  Top1={a['top1']:.1%}  Top3={a['top3']:.1%}")

    # paired Top-3 difference; bootstrap by SERIES (decisions within a series
    # are highly correlated, so a decision-level CI is far too narrow).
    rng = np.random.default_rng(seed)

    def t3(r):
        x = _rank(r)
        return 1 if (x is not None and x <= 3) else 0

    diff = np.array([t3(p["o"]) - t3(p["w"]) for p in pairs], dtype=float)
    by_series: dict[str, list[float]] = {}
    for p, d in zip(pairs, diff):
        by_series.setdefault(p["match_id"], []).append(float(d))
    series_d = np.asarray([np.mean(v) for v in by_series.values()], dtype=float)
    k = len(series_d)
    boots = np.asarray([series_d[rng.integers(0, k, k)].mean()
                        for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    decision_boots = np.asarray([diff[rng.integers(0, len(diff), len(diff))].mean()
                                 for _ in range(n_boot)])
    dlo, dhi = np.percentile(decision_boots, [2.5, 97.5])
    print(f"\npaired Top-3 (ours - Wuce): {diff.mean()*100:+.2f}pp")
    print(f"  cluster bootstrap over {k} series : 95% CI [{lo*100:+.2f}, {hi*100:+.2f}]pp  <-- primary")
    print(f"  decision-level bootstrap (invalid): 95% CI [{dlo*100:+.2f}, {dhi*100:+.2f}]pp")

    is_oos = "_oos" in out_path.stem
    rep = {"date": "2026-11-19",
           "setting": "full BO7 global BP (cross-game Fearless), November 2026 OOS"
                      if is_oos else "full BO7 global BP (cross-game Fearless), local archive 2026-10",
           "series": k, "pairs": len(pairs),
           "note": "PURE OOS: November matches after the selector OOS boundary (archive cutoff 2026-10-27); both sides inference only"
                   if is_oos else "in/near training window (Oct), not OOS; both sides inference only",
           "paired_bootstrap_top3": {"diff_pp": diff.mean() * 100,
                                     "ci95_pp": [lo * 100, hi * 100],
                                     "unit": "series cluster bootstrap",
                                     "n_clusters": k},
           "decision_level_bootstrap_top3_invalid": {"ci95_pp": [dlo * 100, dhi * 100]},
           "series_deltas_pp": {mid: float(np.mean(v) * 100) for mid, v in by_series.items()},
           "decisions": [{"match_id": p["match_id"], "game": p["game"], "step": p["step"],
                          "type": p["type"], "actual": p["w"]["actual"],
                          "wuce_top": p["w"]["top"][:3], "ours_top": p["o"]["top"][:3],
                          "wuce_rank": _rank(p["w"]), "ours_rank": _rank(p["o"])} for p in pairs]}
    out_path.write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
    print(f"[report] saved {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["states", "wuce", "ours", "report"])
    ap.add_argument("--oos", action="store_true", help="use November 2026 BO7 series (pure OOS)")
    ap.add_argument("--tag", default="", help="artifact suffix, e.g. _fixed")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--retry", action="store_true",
                    help="keep successful Wuce rows and re-request only failures")
    args = ap.parse_args()
    suffix = args.tag or ("_oos" if args.oos else "")
    sp = ROOT / f"reports/bo7_blind_states{suffix}.json"
    if args.stage == "states":
        stage_states(sp, oos=args.oos)
    elif args.stage == "wuce":
        stage_wuce(sp, ROOT / f"reports/bo7_blind_wuce_raw{suffix}.json",
                   args.limit, retry=args.retry)
    elif args.stage == "ours":
        stage_ours(sp, ROOT / f"reports/bo7_blind_ours_raw{suffix}.json")
    else:
        stage_report(ROOT / f"reports/bo7_blind_wuce_raw{suffix}.json",
                     ROOT / f"reports/bo7_blind_ours_raw{suffix}.json",
                     out_path=ROOT / f"reports/bo7_blind{suffix}.json")


if __name__ == "__main__":
    main()
