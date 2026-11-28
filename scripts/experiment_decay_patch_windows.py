"""预注册实验：指数时间衰减 / patch 对齐窗口（协议 docs/decay_patch_window_protocol.md）。

固定 base logits cache 与 test=2026-10；只改训练样本的权重或起止日。
用法：.venv_llm\\Scripts\\python.exe scripts/experiment_decay_patch_windows.py
产物：reports/decay_patch_windows_results.json（Markdown 由 report 脚本生成）
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from datetime import date
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
_site = os.environ.get("PY_SITE_PACKAGES")
if _site:
    sys.path.insert(0, _site)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_selector_v27 as v27  # noqa: E402

END = date(2026, 8, 1)
ARMS = {
    "M1": ("uniform", "2026-07-01"),
    "M2": ("uniform", "2026-06-01"),
    "E14": ("decay", 14),
    "E30": ("decay", 30),
    "E60": ("decay", 60),
    "P2": ("uniform", "2026-06-25"),
    "P3": ("uniform", "2026-04-29"),
}
PRIMARY = ("E30", "P2")
BASE = "M1"
ROW_CACHE = Path("runs/_window_sweep_rows.pt")


def weighted_loss(scores, y, pad, w, smooth=0.0):
    logp = F.log_softmax(scores.masked_fill(pad, -1e9), dim=-1)
    nll = -logp.gather(1, y.clamp_min(0).unsqueeze(1)).squeeze(1)
    if smooth > 0:
        nll = (1.0 - smooth) * nll + smooth * -logp.mean(dim=-1)
    valid = y >= 0
    return (nll[valid] * w[valid]).sum() / w[valid].sum().clamp_min(1e-8)


def fit_weighted(model, train_rows, val_rows, args, weights, batch_size=2048):
    """v27.fit_torch with per-row weights; val/early-stopping unchanged."""
    x, y, pad = v27.pack(train_rows)
    w = torch.as_tensor(weights, dtype=torch.float32)
    vx, vy, vpad = v27.pack(val_rows) if val_rows else (None, None, None)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    n = x.shape[0]
    mini = n > batch_size
    n_batches = max(1, int(np.ceil(n / batch_size))) if mini else 1
    epochs = max(args.epochs // n_batches, 12) if mini else args.epochs
    gen = torch.Generator().manual_seed(0)
    best = (float("inf"), None)
    stale = 0
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(n, generator=gen) if mini else torch.arange(n)
        for b in range(n_batches):
            if mini:
                idx = order[b * batch_size:(b + 1) * batch_size]
                if idx.numel() == 0:
                    continue
                xb, yb, pb, wb = x[idx], y[idx], pad[idx], w[idx]
            else:
                xb, yb, pb, wb = x, y, pad, w
            opt.zero_grad()
            loss = weighted_loss(model(xb, pb), yb, pb, wb, args.label_smooth)
            loss.backward()
            opt.step()
        if vx is not None and epoch % 5 == 0:
            model.eval()
            with torch.no_grad():
                vl = float(v27.listwise_loss(model(vx, vpad), vy, vpad, args.label_smooth))
            if vl < best[0]:
                best, stale = (vl, copy.deepcopy(model.state_dict())), 0
            else:
                stale += 5
                if stale >= args.patience:
                    break
    if best[1] is not None:
        model.load_state_dict(best[1])
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    cli = ap.parse_args()

    blob = torch.load(ROW_CACHE, map_location="cpu", weights_only=False)
    rows, days = blob["rows"], blob["days"]
    all_train = [r for r in rows["train"] if r["ph"] in (1, 3)]
    va = [r for r in rows["val"] if r["ph"] in (1, 3)]
    te = [r for r in rows["test"] if r["ph"] in (1, 3)]

    class A:  # minimal args for fit/early-stop
        lr, wd, label_smooth, epochs, patience = 1e-3, 1e-3, 0.0, 200, 50

    out = {"protocol": "docs/decay_patch_window_protocol.md", "row_cache": str(ROW_CACHE),
           "arms": ARMS, "seeds": cli.seeds, "n_test": len(te), "phase": "pick", "results": {}}

    for name, (kind, param) in ARMS.items():
        if kind == "uniform":
            tr = [r for r in all_train if param <= days[r["di"]] < END.isoformat()]
            weights = [1.0] * len(tr)
        else:
            tr = all_train
            weights = [0.5 ** ((END - date.fromisoformat(days[r["di"]])).days / float(param))
                       for r in tr]
        seed_hits = []
        for sd in cli.seeds:
            torch.manual_seed(sd * 100 + v27.PHASE_SEED_OFFSET["pick"])
            np.random.seed(sd)
            m = v27.MaskedMLP(tr[0]["x"].shape[1])
            m = fit_weighted(m, tr, va, A, weights)
            h1, h3 = v27.rank_metrics(te, v27.score_rows("torch", m, te))
            seed_hits.append((h1, h3))
            print(f"  [{name}] seed {sd} top1={h1.mean():.4f} top3={h3.mean():.4f}", flush=True)
        ens1 = np.mean([s[0] for s in seed_hits], axis=0)
        ens3 = np.mean([s[1] for s in seed_hits], axis=0)
        out["results"][name] = {
            "n_train": len(tr), "top1": round(float(ens1.mean()), 4),
            "top3": round(float(ens3.mean()), 4), "_hits3": ens3,
        }
        print(f"  [{name}] ENS top3={ens3.mean():.4f} n={len(tr)}", flush=True)

    base = out["results"][BASE]["_hits3"]
    full = out["results"]["E60"]["_hits3"]
    for name in ARMS:
        r = out["results"][name]
        r["paired_vs_M1"] = v27.paired_delta(base, r["_hits3"])
        r["paired_vs_E60"] = v27.paired_delta(full, r["_hits3"])
        r.pop("_hits3", None)
    out["verdict"] = {
        p: ("positive" if out["results"][p]["paired_vs_M1"]["delta"] > 0
            and out["results"][p]["paired_vs_M1"]["ci95"][0] > 0 else "no_evidence")
        for p in PRIMARY
    }
    path = ROOT / "reports/decay_patch_windows_results.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote", path, "verdict", out["verdict"])


if __name__ == "__main__":
    main()
