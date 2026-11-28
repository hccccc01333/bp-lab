"""Paired Top-1/Top-3 comparison: LLM-BP LoRA vs the LOTO selector on the SAME
candidate pool and the SAME decisions.

Fairness protocol (v41):
  * candidate pool = LOTO wide pool (identical rows for both arms);
  * decisions = one held-out tournament's wide rows (by global ``di``);
  * selector arm = v29np config retrained on the other tournaments of the fold
    (same as experiment_loto_selector.py, ban=attn / pick=mlp);
  * LLM arm = constrained decoding (logits masked to letter tokens A..Q);
  * statistic = per-decision Top-1/Top-3 hit vectors, paired, with a
    tournament-cluster bootstrap (here a single fold -> decision bootstrap).

Usage:
    .venv_llm/Scripts/python.exe scripts/evaluate_llm_bp.py \
        --test-tournament 20260004 --lora runs/llm_bp_3k --eval-subset 1500
"""

from __future__ import annotations

import argparse
import json
import string
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import experiment_loto_selector as loto
import evaluate_selector_v27 as v27

MODEL = Path("data/models/Qwen3-0.6B")
DATA = Path("data/processed/llm_bp_dataset.jsonl")
LETTERS = string.ascii_uppercase[:17]


def llm_hits(model, tok, ans_ids, records, batch_size=8) -> tuple[np.ndarray, np.ndarray]:
    """Constrained Top-1/Top-3 hit vectors for LLM records (gold = answer_idx)."""
    trunk = model.base_model.model.model
    head = model.get_output_embeddings()
    h1, h3 = [], []
    model.eval()
    items = []
    for r in records:
        p_ids = tok(r["prompt"], add_special_tokens=False)["input_ids"][-767:]
        items.append((p_ids, r["answer_idx"]))
    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            chunk = items[start:start + batch_size]
            maxlen = max(len(x[0]) for x in chunk)
            ids = torch.zeros((len(chunk), maxlen), dtype=torch.long)
            attn = torch.zeros((len(chunk), maxlen), dtype=torch.long)
            for i, (p, _) in enumerate(chunk):
                ids[i, :len(p)] = torch.tensor(p)
                attn[i, :len(p)] = 1
            hidden = trunk(input_ids=ids.cuda(), attention_mask=attn.cuda(),
                           use_cache=False).last_hidden_state
            logits = head(hidden[:, -1, :]).float()
            mask = torch.full_like(logits, -1e9)
            mask[:, ans_ids] = logits[:, ans_ids]
            top3 = mask.topk(3, dim=-1).indices.cpu()
            top1 = mask.argmax(dim=-1).cpu()
            for i, (_, gold) in enumerate(chunk):
                h1.append(int(top1[i].item() == ans_ids[gold]))
                h3.append(int(ans_ids[gold] in top3[i].tolist()))
    return np.asarray(h1), np.asarray(h3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-tournament", default="20260004")
    ap.add_argument("--lora", type=Path, default=Path("runs/llm_bp_3k"))
    ap.add_argument("--data", type=Path, default=DATA,
                    help="dataset jsonl (v2 uses --data data/processed/llm_bp_dataset_v2.jsonl)")
    ap.add_argument("--eval-subset", type=int, default=1500)
    ap.add_argument("--out", type=Path, default=Path("reports/llm_bp_vs_selector.json"))
    args = ap.parse_args()

    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(MODEL)
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda()
    model = PeftModel.from_pretrained(base, args.lora)
    ans_ids = [tok.encode(c, add_special_tokens=False)[0] for c in LETTERS]

    llm_recs = [json.loads(l) for l in args.data.open(encoding="utf-8")]
    llm_recs = [r for r in llm_recs if r["tournament"] == args.test_tournament]
    if args.eval_subset and len(llm_recs) > args.eval_subset:
        llm_recs = llm_recs[:args.eval_subset]
    llm_di = [int(r["id"]) for r in llm_recs]
    print(f"[llm] test records={len(llm_recs)}", flush=True)

    l1, l3 = llm_hits(model, tok, ans_ids, llm_recs)
    print(f"[llm] top1={l1.mean():.4f} top3={l3.mean():.4f}", flush=True)

    # ---- selector arm: retrain v29np on this fold, score the same decisions ----
    # Rebuild cache/data exactly as the LOTO protocol does.
    import argparse as apmod
    loto_args = apmod.Namespace(
        meta=Path("runs/agent_kpl_v12_patch/hero_meta.npz"),
        patch_descriptors=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"),
        ranked_meta=Path("data/processed/camp_ranked_meta.npz"),
        raw_games=Path("D:/AI数据分析/项目作品集/02-KPL实时胜率预测系统/data/processed/prematch_games_raw.jsonl"),
        v12_dir=Path("runs/bc_seq_v12a42"), v12_dir2=Path("runs/bc_seq_v12a43"),
        v12_ppo=Path("runs/agent_kpl_v12_patch/policy_ppo.pt"),
        v9_dir=Path("runs/bc_seq_v9a42"), v9_dir2=Path("runs/bc_seq_v9a43"),
        relations=Path("data/processed/camp_hero_relations_ui.jsonl"),
        daily=Path("data/processed/91m/hero_daily.parquet"),
        caps=Path("data/kb/hero_capabilities_133.csv"),
        asof=Path("runs/asof_hero_stats.npz"),
        sample_min_hits=2, steps=250, patience=60, lr=1e-3, wd=1e-3,
        label_smooth=0.0, seeds=[42, 43], epochs=260,
    )
    caps, _ = loto.load_caps(loto_args.caps)
    from evaluate_selector_v38_asof import load_asof
    asof = load_asof(loto_args.asof)
    import pandas as pd
    games_all = pd.read_parquet(loto.GAMES_PARQUET)
    hist, rate = loto.v35.build_history(games_all)
    from kplbp.paths import HEROES_PARQUET
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(
        Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    table = loto.build_table(games_all, "2026-10-01", 42, heroes, hero_ids, loto_args.meta)
    lineups_map, player_vocab, player_pool, form_map = loto.v25.seq.build_player_context(
        loto_args.raw_games, table, "2026-07-01")
    patch_desc = loto.v25.seq.load_patch_descriptors(loto_args.patch_descriptors)
    pool_games = games_all[(games_all["ban_count"] == 5) &
                           (games_all["date"] >= loto.LOTO_START) &
                           (games_all["date"] < loto.LOTO_END)].copy()
    data, _ = loto.load_data(pool_games, table, 20, lineups_map, player_vocab,
                             player_pool, form_map, patch_descriptors=patch_desc)
    blob = torch.load(loto.ROWS, map_location="cpu", weights_only=False)
    rows_all, league_of = blob["rows"], blob["league_of"]

    j = [t[0] for t in loto.TOURNAMENTS].index(args.test_tournament)
    val_lid = (loto.TOURNAMENTS[j - 1] if j > 0 else loto.TOURNAMENTS[j + 1])[0]
    train_lids = [l for l, _ in loto.TOURNAMENTS if l not in (args.test_tournament, val_lid)]

    results = {}
    for phase, phases, arch in (("ban", {0, 2}, "attn"), ("pick", {1, 3}, "mlp")):
        splits = loto.make_splits(data, rows_all["wide"], league_of,
                                  args.test_tournament, val_lid, train_lids)
        tr, va, _te_all = splits["train"][0], splits["val"][0], splits["test"][0]
        # make_splits REMAPS di to a local index; recover the global di via the
        # test-split global row indices (np.flatnonzero of the league mask).
        test_global_idx = np.flatnonzero(np.isin(league_of, [args.test_tournament]))
        llm_set = set(llm_di)
        te = []
        for r in _te_all:
            local_di = int(r["di"])
            global_di = int(test_global_idx[local_di])
            if global_di in llm_set:
                rr = dict(r)
                rr["gdi"] = global_di  # keep global id for later alignment
                te.append(rr)
        tr_rows = loto.build_rows(tr, data, table, caps, hist, rate,
                                  ("v29np", "wide", True, False, None, False), phase, asof=asof)
        va_rows = loto.build_rows(va, data, table, caps, hist, rate,
                                  ("v29np", "wide", True, False, None, False), phase, asof=asof)
        te_rows = loto.build_rows(te, data, table, caps, hist, rate,
                                  ("v29np", "wide", True, False, None, False), phase, asof=asof)
        d_in = tr_rows[0]["x"].shape[1]
        torch.manual_seed(42 * 100 + v27.PHASE_SEED_OFFSET[phase])
        model_s = (v27.SetAttentionRanker(d_in) if arch == "attn" else v27.MaskedMLP(d_in))
        model_s = loto.fit_steps(model_s, tr_rows, va_rows, loto_args, steps=250)
        sc = v27.score_rows("torch", model_s, te_rows)
        s1, s3 = v27.rank_metrics(te_rows, sc)

        # align LLM hits to this phase by GLOBAL di.  s1/s3 are indexed by
        # te_rows order; each te_row carries gdi (global decision index), which
        # is what the LLM dataset's "id" stores.
        di_to_pos = {d: i for i, d in enumerate(llm_di)}
        idx_in_llm = [di_to_pos[int(r["gdi"])] for r in te_rows]
        lp1, lp3 = l1[idx_in_llm], l3[idx_in_llm]

        delta3 = lp3.astype(float) - s3.astype(float)
        rng = np.random.default_rng(0)

        def boot_ci(arr, n_boot=3000):
            a = np.asarray(arr, dtype=float)
            bs = np.asarray([a[rng.integers(0, len(a), len(a))].mean() for _ in range(n_boot)])
            return [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]

        boots = boot_ci(delta3)
        results[phase] = {
            "n": len(te_rows),
            "selector_top1": float(s1.mean()), "selector_top3": float(s3.mean()),
            "selector_top3_ci95": boot_ci(s3),
            "llm_top1": float(lp1.mean()), "llm_top3": float(lp3.mean()),
            "llm_top3_ci95": boot_ci(lp3),
            "delta_top3": float(delta3.mean()),
            "delta_top3_ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
        }
        print(f"[{phase}] selector t3={s3.mean():.4f} llm t3={lp3.mean():.4f} "
              f"delta={delta3.mean()*100:+.2f}pp", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "test_tournament": args.test_tournament, "lora": str(args.lora),
        "n_eval": len(llm_recs), "results": results,
        "protocol": "paired Top-3, same wide pool + same decisions; selector retrained per LOTO fold",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {args.out}", flush=True)


if __name__ == "__main__":
    main()
