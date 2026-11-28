"""Build a blind evaluation sheet for coach/judge review.

Samples decision points from recent official match JSONs, renders each as an
anonymous card: the draft state plus shuffled candidate actions (our deployed
selector's suggestions mixed with the coach's actual action, all unlabeled).
A judge marks their preferred action without knowing which is which; the
answer key is written to a separate file.  Score with score_blind_eval.py.

Run:
    python scripts/build_blind_eval.py \
      --history "${KPL_SOURCE_ROOT}/data/history" \
      --n-decisions 40 --out-prefix reports/blind_eval_nov
"""

from __future__ import annotations

import argparse
import html
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kplbp.env.draft import DraftState  # noqa: E402
from forward_nov import build_eval_context  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--history", type=Path, required=True)
    ap.add_argument("--league", default="20260004")
    ap.add_argument("--start", default="2026-11-01")
    ap.add_argument("--n-decisions", type=int, default=40)
    ap.add_argument("--per-match", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out-prefix", type=Path, default=Path("reports/blind_eval_nov"))
    args = ap.parse_args()

    ctx = build_eval_context(Path("runs/agent_kpl_v12_patch"))
    runtime, table, assists = ctx["runtime"], ctx["table"], ctx["assists"]
    vocab, role_map = ctx["vocab"], ctx["role_map"]
    id_to_pos = {int(h): i for i, h in enumerate(table.hero_ids)}
    pos_to_name = {i: table.names[i] for i in range(len(table.hero_ids))}
    hero_name = lambda hid: pos_to_name.get(id_to_pos.get(int(hid))) or str(hid)  # noqa: E731

    matches = sorted((args.history / args.league / "matches").glob("*.json"))
    matches = [m for m in matches if str(m.stem)[:8] >= args.start.replace("-", "")]
    rng = random.Random(args.seed)

    cards = []
    for mp in matches:
        payload = json.loads(mp.read_text(encoding="utf-8"))
        match = payload["match"]
        battles = sorted(payload["battles"], key=lambda b: int(b.get("battle_seq", 0)))
        if not battles or len(battles[0].get("battle_player_list") or []) < 10:
            continue
        match_date = str(match.get("start_time", ""))[:10]
        di = ctx["desc"]["date_to_idx"].get(match_date)
        if di is not None:
            runtime.patch_descriptor = torch.as_tensor(
                ctx["desc"]["features"][di], dtype=torch.float32)
        used: dict[str, set[int]] = {"1": set(), "2": set()}
        score = {1: 0, 2: 0}
        match_cards = []
        for battle in battles:
            if len(battle.get("bp_list") or []) != 20:
                continue
            by_camp: dict[int, list[str]] = {1: [], 2: []}
            for p in battle.get("battle_player_list") or []:
                camp = int(p.get("camp", 0))
                rawname = str(p.get("actual_player_name") or "")
                name = rawname.split(".")[-1] if "." in rawname else rawname
                if name:
                    by_camp.setdefault(camp, []).append(name)

            def pack(camp: int):
                names = by_camp[camp][:5]
                ids = [vocab.get(n, 0) for n in names] + [0] * (5 - len(names))
                roles = [role_map.get(n, i) for i, n in enumerate(names)]
                roles = roles + [0] * (5 - len(roles))
                return torch.tensor(ids, dtype=torch.long), torch.tensor(roles, dtype=torch.long)

            b_ids, b_roles = pack(1)
            r_ids, r_roles = pack(2)
            runtime.blue_ids, runtime.blue_roles = b_ids, b_roles
            runtime.red_ids, runtime.red_roles = r_ids, r_roles
            runtime.current_date = match_date

            c1, c2 = battle["camp1"]["team_name"], battle["camp2"]["team_name"]
            state = DraftState(
                hero_table=table, rules_ban_count=5, fearless=True,
                sequence_template="kpl", bo=int(match.get("bo", 7)),
                game_index=int(battle.get("battle_seq", 1)),
                series_score_blue=score[1], series_score_red=score[2],
                blue_used=set(used["1"]), red_used=set(used["2"]),
            )
            for step, act in enumerate(battle.get("bp_list") or []):
                kind = "pick" if int(act.get("is_ban_or_pick", 0)) == 1 else "ban"
                side = "blue" if int(act.get("camp", 0)) == 1 else "red"
                hid = int(act["hero_id"])
                if (kind, side) != (state.current_action, state.current_side):
                    break
                if not state.is_legal_hero_id(hid):
                    break
                phase = "ban" if kind == "ban" else "pick"
                out = assists[phase].topk(state, k=3) if phase in assists else None
                if out is not None and out.get("selector"):
                    sel = [x["hero"] for x in out["selector"]]
                    coach = act.get("hero_name") or hero_name(hid)
                    options = list(dict.fromkeys(sel + [coach]))
                    rng.shuffle(options)
                    match_cards.append({
                        "match": mp.stem,
                        "battle": str(battle.get("battle_id")),
                        "step": step,
                        "kind": kind,
                        "side": side,
                        "title": f"{c1} vs {c2} · G{battle.get('battle_seq', 1)} · 第 {step + 1} 手 · {side} {kind}",
                        "blue_bans": [hero_name(h) for h in state.bans("blue")],
                        "blue_picks": [hero_name(h) for h in state.picks("blue")],
                        "red_bans": [hero_name(h) for h in state.bans("red")],
                        "red_picks": [hero_name(h) for h in state.picks("red")],
                        "options": options,
                        "coach_option": options.index(coach),
                        "selector_options": sorted(set(sel)),
                    })
                state.apply_hero_id(hid)
            win = int(battle.get("win_camp", 0))
            if win in (1, 2):
                score[win] += 1
            used["1"].update(int(x) for x in state.picks("blue"))
            used["2"].update(int(x) for x in state.picks("red"))
        rng.shuffle(match_cards)
        cards.extend(match_cards[: args.per_match])
        if len(cards) >= args.n_decisions:
            break
    cards = cards[: args.n_decisions]

    key = [{"card": i, "match": c["match"], "battle": c["battle"], "step": c["step"],
            "kind": c["kind"], "coach_option": c["coach_option"],
            "selector_options": c["selector_options"]} for i, c in enumerate(cards)]
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{args.out_prefix}_key.json").write_text(
        json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")

    rows = []
    for i, c in enumerate(cards):
        opts = "".join(
            f'<label class="opt"><input type="radio" name="q{i}" value="{j}"> {html.escape(o)}</label>'
            for j, o in enumerate(c["options"])
        )
        sides = ""
        for s, label in (("blue", "蓝方"), ("red", "红方")):
            bans = "、".join(c[f"{s}_bans"]) or "—"
            picks = "、".join(c[f"{s}_picks"]) or "—"
            sides += (f'<div class="side"><b>{label}</b> Ban: {html.escape(bans)}'
                      f' ｜ Pick: {html.escape(picks)}</div>')
        rows.append(f'''
<div class="card" id="q{i}">
  <div class="title">#{i + 1} · {html.escape(c["title"])}</div>
  {sides}
  <div class="opts">{opts}</div>
</div>''')

    page = f'''<!doctype html><html><head><meta charset="utf-8">
<title>BP 盲评 · {len(cards)} 题</title><style>
body{{font-family:system-ui,"Microsoft YaHei",sans-serif;max-width:860px;margin:24px auto;padding:0 12px;background:#111;color:#eee}}
.card{{border:1px solid #333;border-radius:8px;padding:12px 14px;margin:14px 0;background:#181818}}
.title{{font-weight:600;margin-bottom:6px;color:#ffd479}}
.side{{font-size:13px;color:#bbb;margin:2px 0}}
.opts{{margin-top:8px;display:flex;flex-direction:column;gap:6px}}
.opt{{display:block;padding:6px 10px;border:1px solid #333;border-radius:6px;cursor:pointer}}
.opt:hover{{border-color:#ffd479}}
#bar{{position:sticky;top:0;background:#111;padding:10px 0;border-bottom:1px solid #333}}
button{{background:#ffd479;color:#111;border:0;border-radius:6px;padding:8px 14px;font-size:14px;cursor:pointer}}
#status{{margin-left:12px;color:#8f8}}
</style></head><body>
<div id="bar"><button onclick="exportAnswers()">导出答案 JSON</button>
<span id="status"></span></div>
<h2>BP 盲评卷</h2>
<p>每个局面下选出你认为<strong>最优的一手</strong>（不知道哪个是教练、哪个是 AI）。
全部选完后点"导出答案 JSON"，把文件交给打分脚本 score_blind_eval.py。</p>
{''.join(rows)}
<script>
function exportAnswers(){{
  const n = {len(cards)};
  const answers = [];
  for (let i = 0; i < n; i++) {{
    const el = document.querySelector(`input[name="q${{i}}"]:checked`);
    answers.push({{card: i, choice: el ? Number(el.value) : null}});
  }}
  const blob = new Blob([JSON.stringify(answers)], {{type: "application/json"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "blind_eval_answers.json";
  a.click();
  document.getElementById("status").textContent = "已导出 " + answers.filter(x=>x.choice!==null).length + "/" + n;
}}
</script></body></html>'''
    html_path = Path(f"{args.out_prefix}.html")
    html_path.write_text(page, encoding="utf-8")
    print(f"[blind] {len(cards)} cards -> {html_path}")
    print(f"[blind] key      -> {args.out_prefix}_key.json  (评分前不要看)")


if __name__ == "__main__":
    main()
