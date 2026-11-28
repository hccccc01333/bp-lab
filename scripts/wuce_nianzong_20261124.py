"""Paired blind test on the full 2026 年总 (20260004): v29np vs A05 vs Wuce D4.0.

Protocol: docs/PREREG_WUCE_NIANZONG_20261124.md (frozen V1, 2026-11-24).

Stages
------
  dryrun  no network; freeze the 3,300-decision queue, verify both local models,
          write provenance + diagnostics
  states  write the Wuce-ready state queue
  ours    score the same queue with v29np and A05
  wuce    ONLY network stage: live Wuce D4.0 calls (low frequency, retryable)
  report  pair decisions, micro/stratified metrics, series-cluster bootstrap

The Wuce interface is used only for this low-frequency blind test; it never
enters the training pipeline.  Raw states/results are never rewritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "reports" / "wuce_nianzong"
PROTOCOL = ROOT / "docs" / "PREREG_WUCE_NIANZONG_20261124.md"
A05_CKPT = ROOT / "reports/a05_ablation/models/full__fixed__fixed_8/seed_42.pt"
BAN_CKPT = ROOT / "runs/selector_v29_ens_ban.pt"
PICK_CKPT = ROOT / "runs/selector_v29np_ens_pick.pt"
SPEC124 = ROOT / "data/models/feature_spec_full.json"
GAMES = ROOT / "data/processed/games.parquet"

MODELS = ("wuce", "v29np", "a05")
N_BOOT = 4000
BOOT_SEED = 42


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance() -> dict[str, Any]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        commit = "unknown"
    files = [PROTOCOL, Path(__file__), A05_CKPT, BAN_CKPT, PICK_CKPT, SPEC124, GAMES]
    return {
        "git_commit": commit,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "sha256": {str(p.relative_to(ROOT)): sha256(p) for p in files if p.exists()},
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }


def load_tasks() -> tuple[list[Any], dict[int, str], dict[int, str]]:
    """Build the frozen 20260004 decision queue from the processed corpus."""
    import pandas as pd
    from kplbp.bench.tasks import TaskBuilder, TaskSpec

    builder = TaskBuilder()
    result = builder.build(TaskSpec(
        name="wuce_nianzong_20261124", split="test", bo=0, ban_count=0,
        global_bp=True, blind_game7=False, as_of_date="2026-10-31",
    ))
    tasks = [t for t in result.tasks if str(t.league_id) == "20260004"]
    heroes = pd.read_parquet(ROOT / "data/processed/heroes.parquet")
    id_to_name = {int(h): str(n) for h, n in zip(heroes["hero_id"], heroes["hero_name"])}
    name_to_id = {v: k for k, v in id_to_name.items()}
    info = {
        "n_built": len(result.tasks),
        "n_tournament": len(tasks),
        "series": len({t.series_id for t in tasks}),
        "games": len({(t.series_id, t.game_index) for t in tasks}),
        "warnings": result.warnings[:5],
        "skip_reasons": result.skip_reasons,
    }
    return tasks, id_to_name, name_to_id


def load_scores() -> dict[tuple[str, int], tuple[int, int]]:
    import pandas as pd
    g = pd.read_parquet(GAMES, columns=["match_id", "game_no", "league_id",
                                        "series_score_blue_before", "series_score_red_before"])
    g = g[g["league_id"].astype(str) == "20260004"]
    return {(str(m), int(n)): (int(a), int(b)) for m, n, a, b in zip(
        g["match_id"], g["game_no"], g["series_score_blue_before"],
        g["series_score_red_before"])}


def make_state_rows(tasks: list[Any], id_to_name: dict[int, str],
                    scores: dict[tuple[str, int], tuple[int, int]]) -> list[dict[str, Any]]:
    """Convert DecisionTask states into the exact schema used by bo7_blind_20261119."""
    rows = []
    for task in tasks:
        st = task.state
        side = task.side
        opp = "red" if side == "blue" else "blue"

        def names(ids: Any) -> list[str]:
            return [id_to_name[int(h)] for h in ids if int(h) in id_to_name]

        avail = [id_to_name[int(h)] for h, ok in zip(st.hero_table.hero_ids, st.legal_mask())
                 if ok and int(h) in id_to_name]
        rec = {
            "decision_id": task.decision_id,
            "match_id": task.series_id,
            "game": task.game_index,
            "step": task.hand_index,
            "side": side,
            "type": task.phase,
            "actual": id_to_name.get(int(task.expert_hero_id), str(task.expert_hero_id)),
            "myPicks": names(st.picks(side)),
            "enemyPicks": names(st.picks(opp)),
            "myBans": names(st.bans(side)),
            "enemyBans": names(st.bans(opp)),
            "allPicks": {"blue": names(st.picks("blue")), "red": names(st.picks("red"))},
            "allBans": {"blue": names(st.bans("blue")), "red": names(st.bans("red"))},
            "seriesUsed": {
                "blue": names(st.used("blue")),
                "red": names(st.used("red")),
            },
            "availableHeroes": [{"name": n, "role": []} for n in avail],
            "_blue_picks": [int(h) for h in st.picks("blue")],
            "_red_picks": [int(h) for h in st.picks("red")],
            "_blue_bans": [int(h) for h in st.bans("blue")],
            "_red_bans": [int(h) for h in st.bans("red")],
            "_blue_used": sorted(int(h) for h in st.used("blue")),
            "_red_used": sorted(int(h) for h in st.used("red")),
            "_bo": int(task.bo),
            "_ban_count": int(task.ban_count),
            "_score": list(scores.get((task.series_id, task.game_index), (0, 0))),
            "_as_of": task.as_of_date,
            "_expert_id": int(task.expert_hero_id),
        }
        rows.append(rec)
    return rows


def build_selector_context() -> dict[str, Any]:
    """Serve-path runtime with unknown-player embedding (no external archive)."""
    import pandas as pd
    import torch
    from kplbp.env.draft import HeroTable, apply_meta_override
    from kplbp.paths import HEROES_PARQUET
    from kplbp.rl.policy import DraftPolicy
    from kplbp.rl.selector_runtime import BLEND_W, load_selector_assist
    from kplbp.rl.seq_policy import SeqDraftPolicy
    from kplbp.rl.seq_runtime import SeqBlendRuntime
    from evaluate_camp_relation_prior import load_relation_matrices

    torch.set_num_threads(1)
    md = ROOT / "runs/agent_kpl_v12_patch"
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = tuple(int(h) for h in sorted(json.loads(SPEC124.read_text(encoding="utf-8"))["hero_ids"]))
    table = HeroTable.from_frame(heroes, hero_ids)
    apply_meta_override(table, md / "hero_meta.npz")
    names = {int(h): str(n) for h, n in zip(heroes["hero_id"], heroes["hero_name"])}
    n2i = {v: k for k, v in names.items()}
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
    # unknown-player embedding: index 0 of the player pool is all zeros.
    # Must be set before load_selector_assist, which snapshots base.player_pool.
    rt.player_pool = torch.zeros((1, len(table.hero_ids)), dtype=torch.float32)
    rt.blue_ids = torch.zeros(5, dtype=torch.long)
    rt.blue_roles = torch.zeros(5, dtype=torch.long)
    rt.red_ids = torch.zeros(5, dtype=torch.long)
    rt.red_roles = torch.zeros(5, dtype=torch.long)
    assists = {}
    for phase, path in (("ban", BAN_CKPT), ("pick", PICK_CKPT)):
        assists[phase] = load_selector_assist(
            base=rt,
            v9_paths=[ROOT / "runs/bc_seq_v9a42" / "policy_seq.pt",
                      ROOT / "runs/bc_seq_v9a43" / "policy_seq.pt"],
            selector_path=path, counter=counter, duo=duo, rel_hero_ids=rel,
            ranked_meta_path=ROOT / "data/processed/camp_ranked_meta.npz")
    return {"runtime": rt, "table": table, "assists": assists, "ids124": set(hero_ids)}


def v29np_top(rc: dict[str, Any], task: Any) -> tuple[list[int], int]:
    from kplbp.env.draft import DraftState
    rt, table, ids124 = rc["runtime"], rc["table"], rc["ids124"]
    src = task.state
    st = DraftState(hero_table=table, rules_ban_count=task.ban_count, fearless=True,
                    bo=task.bo, game_index=task.game_index,
                    blue_used=set(src.blue_used) & ids124,
                    red_used=set(src.red_used) & ids124)
    st.step = task.hand_index
    st.blue_picks = [int(h) for h in src.blue_picks if int(h) in ids124]
    st.red_picks = [int(h) for h in src.red_picks if int(h) in ids124]
    st.blue_bans = [int(h) for h in src.blue_bans if int(h) in ids124]
    st.red_bans = [int(h) for h in src.red_bans if int(h) in ids124]
    rt.current_date = task.as_of_date
    assist = rc["assists"]["ban" if task.phase == "ban" else "pick"]
    out = assist.topk(st, k=8)
    tops = [int(x["hero_id"]) for x in (out.get("selector") or [])]
    return tops, len(tops)


# ---------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------
def stage_dryrun() -> None:
    from research.methods.deep_learning.transformer import TransformerPolicy
    from kplbp.env.draft import DraftState

    OUT.mkdir(parents=True, exist_ok=True)
    tasks, id_to_name, _ = load_tasks()
    scores = load_scores()
    rows = make_state_rows(tasks, id_to_name, scores)
    prov = provenance()

    a05 = TransformerPolicy().load(A05_CKPT)
    ids124 = set(json.loads(SPEC124.read_text(encoding="utf-8"))["hero_ids"])
    ids124 = {int(h) for h in ids124}
    rc = build_selector_context()

    smoke = []
    for task in tasks[:3]:
        p = a05.predict(task)
        top_a05 = [int(h) for h in p.candidate_ids if int(h) in ids124][:8]
        top_v29, pool = v29np_top(rc, task)
        smoke.append({
            "decision_id": task.decision_id,
            "a05_top": [id_to_name.get(h, str(h)) for h in top_a05],
            "v29np_top": [id_to_name.get(h, str(h)) for h in top_v29],
            "actual": id_to_name.get(task.expert_hero_id, str(task.expert_hero_id)),
            "pool": pool,
        })

    diag = {
        "status": "dryrun_ok",
        "network_calls": 0,
        "provenance": prov,
        "decisions": len(rows),
        "series": len({r["match_id"] for r in rows}),
        "games": len({(r["match_id"], r["game"]) for r in rows}),
        "bo_dist": {str(k): v for k, v in sorted(
            defaultdict(int, {b: sum(1 for r in rows if r["_bo"] == b)
                              for b in {r["_bo"] for r in rows}}).items())},
        "phase_dist": {p: sum(1 for r in rows if r["type"] == p) for p in ("ban", "pick")},
        "available_heroes_min": min(len(r["availableHeroes"]) for r in rows),
        "actual_in_124": sum(1 for r in rows if r["_expert_id"] in ids124),
        "a05_hero_space": len(a05.hero_ids),
        "common_hero_space": len(ids124),
        "smoke": smoke,
        "planned_wuce_calls": len(rows),
        "estimate_minutes_at_0p3s": round(len(rows) * 0.3 / 60 + 20, 1),
        "gate": "DO NOT call Wuce until user confirms dryrun",
    }
    (OUT / "dryrun.json").write_text(json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in diag.items() if k != "provenance"},
                     ensure_ascii=False, indent=2))
    print(f"[dryrun] wrote {OUT / 'dryrun.json'}")


def stage_states() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tasks, id_to_name, _ = load_tasks()
    rows = make_state_rows(tasks, id_to_name, load_scores())
    payload = {"protocol_sha256": sha256(PROTOCOL), "provenance": provenance(), "rows": rows}
    (OUT / "states.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"[states] wrote {len(rows)} decisions -> {OUT / 'states.json'}")


def stage_ours() -> None:
    from research.methods.deep_learning.transformer import TransformerPolicy

    state_path = OUT / "states.json"
    if not state_path.exists():
        raise SystemExit("run --stage states first")
    payload = json.loads(state_path.read_text(encoding="utf-8"))
    rows = payload["rows"]
    tasks, id_to_name, _ = load_tasks()
    by_id = {t.decision_id: t for t in tasks}
    ids124 = {int(h) for h in json.loads(SPEC124.read_text(encoding="utf-8"))["hero_ids"]}

    a05 = TransformerPolicy().load(A05_CKPT)
    rc = build_selector_context()
    out = []
    for i, row in enumerate(rows):
        task = by_id[row["decision_id"]]
        p = a05.predict(task)
        top_a05 = [int(h) for h in p.candidate_ids if int(h) in ids124][:8]
        top_v29, pool = v29np_top(rc, task)
        out.append({
            "decision_id": row["decision_id"],
            "v29np": [id_to_name.get(h, str(h)) for h in top_v29],
            "a05": [id_to_name.get(h, str(h)) for h in top_a05],
            "v29np_pool": pool,
            "err": None,
        })
        if (i + 1) % 500 == 0:
            print(f"[ours] {i+1}/{len(rows)}", flush=True)
    (OUT / "ours.json").write_text(json.dumps(
        {"provenance": provenance(), "rows": out}, ensure_ascii=False), encoding="utf-8")
    print(f"[ours] wrote {OUT / 'ours.json'}")


def stage_wuce(limit: int | None = None, retry: bool = False) -> None:
    from bo7_blind_20261119 import _wuce_opener, fetch_wuce

    state_path = OUT / "states.json"
    if not state_path.exists():
        raise SystemExit("run --stage states first")
    rows = json.loads(state_path.read_text(encoding="utf-8"))["rows"]
    if limit:
        rows = rows[:limit]
    out_path = OUT / "wuce_raw.json"
    prior = {}
    if retry and out_path.exists():
        old = json.loads(out_path.read_text(encoding="utf-8"))["rows"]
        prior = {r["decision_id"]: r for r in old}

    op, headers, tok = _wuce_opener()
    out = []
    for i, st in enumerate(rows):
        key = st["decision_id"]
        old = prior.get(key)
        if old and not old.get("err") and old.get("top"):
            out.append(old)
            continue
        rec = {"decision_id": key, "match_id": st["match_id"], "game": st["game"],
               "step": st["step"], "side": st["side"], "type": st["type"],
               "actual": st["actual"]}
        err = None
        for attempt in range(2):
            try:
                d = fetch_wuce(op, headers, tok, st)
                dm = d.get("decisionMeta", {})
                top = [x.get("name") if isinstance(x, dict) else x
                       for x in dm.get("topCandidates", [])]
                if not top:
                    raise ValueError("empty topCandidates")
                rec["top"] = top
                err = None
                break
            except Exception as exc:
                err = repr(exc)
                time.sleep(1.0)
        rec["top"] = rec.get("top") or []
        rec["err"] = err
        out.append(rec)
        time.sleep(0.3)
        if (i + 1) % 100 == 0:
            print(f"[wuce] {i+1}/{len(rows)} ok={sum(1 for r in out if r.get('top'))}", flush=True)
        if (i + 1) % 500 == 0:
            out_path.write_text(json.dumps({"provenance": provenance(), "rows": out},
                                           ensure_ascii=False), encoding="utf-8")
    out_path.write_text(json.dumps({"provenance": provenance(), "rows": out},
                                   ensure_ascii=False), encoding="utf-8")
    print(f"[wuce] wrote {out_path}")


def _rates(rows: list[dict[str, Any]], key: str) -> tuple[int, int, int]:
    n = len(rows)
    t1 = sum(1 for r in rows if r.get(key) and r["actual"] in r[key][:1])
    t3 = sum(1 for r in rows if r.get(key) and r["actual"] in r[key][:3])
    return n, t1, t3


def stage_report() -> None:
    sp = OUT / "states.json"
    op = OUT / "ours.json"
    wp = OUT / "wuce_raw.json"
    for p in (sp, op, wp):
        if not p.exists():
            raise SystemExit(f"missing {p}")
    states = json.loads(sp.read_text(encoding="utf-8"))["rows"]
    ours = {r["decision_id"]: r for r in json.loads(op.read_text(encoding="utf-8"))["rows"]}
    wuce = {r["decision_id"]: r for r in json.loads(wp.read_text(encoding="utf-8"))["rows"]}

    meta = {}
    for r in states:
        meta[r["decision_id"]] = {
            "series": r["match_id"], "game": r["game"], "step": r["step"],
            "phase": r["type"], "bo": r["_bo"], "actual": r["actual"],
        }
    joined = []
    for did, m in meta.items():
        w = wuce.get(did, {})
        o = ours.get(did, {})
        row = {"decision_id": did, **m,
               "wuce": w.get("top") or [], "v29np": o.get("v29np") or [],
               "a05": o.get("a05") or [],
               "wuce_err": w.get("err")}
        joined.append(row)
    paired = [r for r in joined if r["wuce"] and r["v29np"] and r["a05"]]

    def summarize(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
        out = {"subset": label, "n": len(rows)}
        for model in MODELS:
            n, t1, t3 = _rates(rows, model)
            out[model] = {"top1": round(t1 / n, 4) if n else None,
                          "top3": round(t3 / n, 4) if n else None}
        return out

    summary = {
        "wuce_all_available": summarize([r for r in joined if r["wuce"]], "wuce_all"),
        "ours_all": summarize(joined, "all_states"),
        "paired": summarize(paired, "three_way_paired"),
        "wuce_empty": sum(1 for r in joined if not r["wuce"]),
        "by_phase": {p: summarize([r for r in paired if r["phase"] == p], p)
                     for p in ("ban", "pick")},
        "by_bo": {str(b): summarize([r for r in paired if r["bo"] == b], str(b))
                  for b in sorted({r["bo"] for r in paired})},
        "by_game": {
            g: summarize([r for r in paired if (r["game"] == 1) == (g == "g1")], g)
            for g in ("g1", "g2+")
        },
    }

    # paired series-cluster bootstrap
    rng = np.random.default_rng(BOOT_SEED)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(paired):
        groups[r["series"]].append(i)
    series = sorted(groups)
    boots: dict[str, np.ndarray] = {}
    for model in MODELS:
        hits3 = np.array([r["actual"] in r[model][:3] for r in paired], dtype=np.float64)
        vals = np.empty(N_BOOT, dtype=np.float64)
        for b in range(N_BOOT):
            draw = rng.choice(series, size=len(series), replace=True)
            idx = np.concatenate([groups[s] for s in draw])
            vals[b] = hits3[idx].mean()
        boots[model] = vals

    contrasts = [("v29np", "wuce"), ("a05", "wuce"), ("a05", "v29np")]
    raw = []
    for a, b in contrasts:
        d = boots[a] - boots[b]
        lo, hi = np.percentile(d, [2.5, 97.5])
        point = np.mean([r["actual"] in r[a][:3] for r in paired]) - np.mean(
            [r["actual"] in r[b][:3] for r in paired])
        p = 2.0 * min((np.sum(d <= 0) + 1) / (N_BOOT + 1),
                      (np.sum(d >= 0) + 1) / (N_BOOT + 1))
        raw.append({"contrast": f"{a} - {b}", "delta": round(float(point), 4),
                    "ci95": [round(float(lo), 4), round(float(hi), 4)],
                    "p_boot": round(float(min(1.0, p)), 4)})
    # Holm step-down on the three Top-3 contrasts
    order = sorted(range(len(raw)), key=lambda i: raw[i]["p_boot"])
    adj = [0.0] * len(raw)
    running = 0.0
    for rank, i in enumerate(order):
        val = (len(raw) - rank) * raw[i]["p_boot"]
        running = max(running, val)
        adj[i] = min(1.0, running)
    for i, item in enumerate(raw):
        item["p_holm"] = round(adj[i], 4)
        item["significant"] = bool(adj[i] < 0.05)
        item["direction"] = ("前者更优" if item["delta"] > 0 else "后者更优") if item["significant"] else "n/a"

    result = {
        "status": "DIAGNOSTIC",
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "provenance": provenance(),
        "n_paired": len(paired),
        "n_series": len(series),
        "n_boot": N_BOOT,
        "summary": summary,
        "contrasts_top3": raw,
        "caveats": [
            "与教练动作一致率，不是胜率，也不是'AI 打败教练'",
            "历史集合按 build_sequence 模板重建，块内顺序不可辨；三方同状态公平，但非真实时序回放",
            "v29np 为 Top-15 union 受限池，A05 为全合法池∩124，无策为黑盒；三者数字仅分别与无策配对，不做池间能力横比",
            "v29np 使用 unknown-player embedding；A05 单 seed；v29np checkpoint 训练语料 validity=unknown",
            "dataset_quality=degraded（rolling_build_report.md），结果不得进入 ACTIVE 主结论或改部署",
            "无策空候选/异常只进入各自可用全量，不进入配对集",
            "【事后补充，非预注册】v9/v12 base 训练至 2026-10-27，覆盖本次 10-02～10-27 全部赛事；v29np 在本集上的成绩含 in-sample 成分，A05 训练截止 2026-09-01 为严格 OOS，无策训练口径未知——因此 A05−v29np 不能解读为公平的模型能力横比",
            "A05 在 3,300 手上的 Top-3=0.4361 与 V4 文档记录的 FINAL Top-3 完全一致（两者是同一 2026-10 赛事），这是打分管线的交叉校验，不是独立新证据",
            "报告阶段脚本在结果落盘后做过一次事后修订：仅修正对比判定措辞（负向显著不再误标为不显著）并补充上述 caveat；打分/联网阶段代码未改，故 dryrun/states/ours 中记录的脚本 SHA 与本报告不同",
        ],
    }
    (OUT / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 全 2026 年总：v29np / A05 vs 无策 D4.0（DIAGNOSTIC）", "",
             f"配对决策 **{len(paired)}** / 系列赛 **{len(series)}** / bootstrap {N_BOOT}（seed {BOOT_SEED}）", "",
             "## 配对结果", "",
             "| 子集 | n | 无策 T1/T3 | v29np T1/T3 | A05 T1/T3 |",
             "|---|---:|---:|---:|---:|"]
    for key in ("paired", "by_phase", "by_bo", "by_game"):
        obj = summary[key]
        if key == "paired":
            objs = [obj]
        else:
            objs = [v for v in obj.values()]
        for o in objs:
            def cell(model: str) -> str:
                return f"{o[model]['top1']}/{o[model]['top3']}"
            lines.append(f"| {o['subset']} | {o['n']} | {cell('wuce')} | "
                         f"{cell('v29np')} | {cell('a05')} |")
    lines += ["", "## 主对比（配对系列聚类 bootstrap，Holm 3）", "",
              "| 对比 | ΔTop-3 | 95% CI | raw p | Holm p | 判定 |",
              "|---|---:|---|---:|---:|---|"]
    for item in raw:
        lines.append(f"| {item['contrast']} | {item['delta']:+.4f} | "
                     f"[{item['ci95'][0]:+.4f}, {item['ci95'][1]:+.4f}] | "
                     f"{item['p_boot']} | {item['p_holm']} | "
                     f"{item['direction'] if item['significant'] else '不显著'} |")
    lines += ["", "## 边界", ""]
    lines += [f"- {c}" for c in result["caveats"]]
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[report] wrote {OUT / 'report.json'} and {OUT / 'report.md'}")
    for item in raw:
        print(f"  {item['contrast']}: {item['delta']:+.4f} "
              f"CI {item['ci95']} Holm p={item['p_holm']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True,
                    choices=("dryrun", "states", "ours", "wuce", "report"))
    ap.add_argument("--limit", type=int, default=None, help="wuce stage only")
    ap.add_argument("--retry", action="store_true", help="wuce stage only")
    args = ap.parse_args()
    if args.stage == "dryrun":
        stage_dryrun()
    elif args.stage == "states":
        stage_states()
    elif args.stage == "ours":
        stage_ours()
    elif args.stage == "wuce":
        stage_wuce(args.limit, args.retry)
    else:
        stage_report()


if __name__ == "__main__":
    main()
