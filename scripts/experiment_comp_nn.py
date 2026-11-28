"""Throw-away experiment: can a hero-interaction model beat Elo?

Model: logit = elo_logit + bias + side + blue^T A blue + red^T A red
                + blue^T B red
where blue/red are sums of learned hero embeddings (5 heroes each).
The Elo term is an offset, so the network only learns lineup effects.

Run:
    python scripts/experiment_comp_nn.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.special import expit, logit
from sklearn.metrics import log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kplbp.models.outcome import FeatureSpec  # noqa: E402
from kplbp.paths import GAMES_PARQUET  # noqa: E402


class CompNet(nn.Module):
    def __init__(self, n_heroes: int, d: int = 8):
        super().__init__()
        self.emb = nn.Embedding(n_heroes, d)
        nn.init.normal_(self.emb.weight, std=0.05)
        self.A = nn.Parameter(torch.zeros(d, d))
        self.B = nn.Parameter(torch.zeros(d, d))
        self.bias = nn.Parameter(torch.zeros(1))
        self.side = nn.Parameter(torch.zeros(1))
        self.elo_scale = nn.Parameter(torch.ones(1))

    def forward(self, blue, red, elo_logit):
        eb = self.emb(blue).sum(dim=1)
        er = self.emb(red).sum(dim=1)
        syn = (eb @ self.A * eb).sum(dim=1) + (er @ self.A * er).sum(dim=1)
        counter = (eb @ self.B * er).sum(dim=1)
        return self.bias + self.side + self.elo_scale * elo_logit + syn + counter


def to_tensors(df, hero_index, H):
    blue = np.zeros((len(df), 5), dtype=np.int64)
    red = np.zeros((len(df), 5), dtype=np.int64)
    for i, row in enumerate(df.itertuples(index=False)):
        blue[i] = [hero_index.get(int(h), H) for h in row.picks_blue]
        red[i] = [hero_index.get(int(h), H) for h in row.picks_red]
    elo = expit(df["elo_diff_blue"].to_numpy() / 400.0 * np.log(10.0))
    return (
        torch.as_tensor(blue),
        torch.as_tensor(red),
        torch.as_tensor(logit(np.clip(elo, 1e-4, 1 - 1e-4)), dtype=torch.float32),
        torch.as_tensor(df["blue_win"].to_numpy(), dtype=torch.float32),
    )


def run(d=8, wd=1e-2, dropout=0.0, epochs=400, seed=0):
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) & (games["year"] >= 2024)].copy()
    games = games[games["elo_diff_blue"].notna()].copy()
    train = games[games["date"] < "2026-01-01"].copy()
    calib = games[(games["date"] >= "2026-01-01") & (games["date"] < "2026-04-25")].copy()
    test = games[games["date"] >= "2026-04-25"].copy()

    pool = pd.concat([train, calib], ignore_index=True)
    heroes = set()
    for row in pool.itertuples(index=False):
        heroes.update(map(int, row.picks_blue))
        heroes.update(map(int, row.picks_red))
    hero_ids = sorted(heroes)
    hero_index = {h: i for i, h in enumerate(hero_ids)}
    H = len(hero_ids)
    print(f"heroes={H} train={len(train)} calib={len(calib)} test={len(test)}")

    tb = to_tensors(train, hero_index, H)
    cb = to_tensors(calib, hero_index, H)
    vb = to_tensors(test, hero_index, H)

    torch.manual_seed(seed)
    model = CompNet(H + 1, d=d)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=wd)
    loss_fn = nn.BCEWithLogitsLoss()
    best_auc = -1
    best_state = None
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tb[0]))
        for start in range(0, len(perm), 256):
            idx = perm[start : start + 256]
            logits = model(tb[0][idx], tb[1][idx], tb[2][idx])
            loss = loss_fn(logits, tb[3][idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % 10 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                p = torch.sigmoid(model(*cb[:3])).numpy()
            auc = roc_auc_score(cb[3].numpy(), p)
            if auc > best_auc:
                best_auc = auc
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                best_epoch = epoch
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_c = torch.sigmoid(model(*cb[:3])).numpy()
        p_t = torch.sigmoid(model(*vb[:3])).numpy()
    elo_c = expit(cb[2].numpy())
    elo_t = expit(vb[2].numpy())
    print(
        f"d={d} wd={wd} best_epoch={best_epoch} "
        f"calib_auc={roc_auc_score(cb[3].numpy(), p_c):.4f} "
        f"test_auc={roc_auc_score(vb[3].numpy(), p_t):.4f} "
        f"test_ll={log_loss(vb[3].numpy(), p_t):.4f} "
        f"elo_test_auc={roc_auc_score(vb[3].numpy(), elo_t):.4f} "
        f"elo_test_ll={log_loss(vb[3].numpy(), elo_t):.4f}"
    )


if __name__ == "__main__":
    for d in (4, 8, 16):
        for wd in (1e-3, 1e-2, 1e-1):
            run(d=d, wd=wd, epochs=300)
