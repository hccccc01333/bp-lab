"""Integrity checks for dev6 (not an experiment)."""
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev6_opponent_intent as m  # noqa: E402

ctx, rows = m.build_rows()
teams = Counter(r["team"] for r in rows)
print("teams:", len(teams), "top:", teams.most_common(5))
cache = torch.load(m.LABELS, map_location="cpu", weights_only=False)
amb = 0
total = 0
for split in ("train", "val", "test"):
    for rec in cache[split]:
        if rec["label"] is None:
            continue
        total += 1
        g = ctx["mid_game"].get((int(rec["mid"]), int(rec["gno"])))
        if g is None:
            amb += 1
            continue
        h = int(rec["action_hid"])
        blue = list(g.picks_blue) + list(g.bans_blue)
        red = list(g.picks_red) + list(g.bans_red)
        if (h in blue) == (h in red):
            amb += 1
print(f"ambiguous action->side: {amb}/{total}")
# team history variation on test rows
test = [r for r in rows if r["split"] == "test"]
import numpy as np

train = [r for r in rows if r["split"] in ("train", "val")]
counts = np.zeros(10)
for r in train:
    counts[m.CLS_POS[r["label"]]] += 1
gp = (counts + 1) / (counts.sum() + 10)
hists = [m.team_hist(r, train, gp) for r in test[:200]]
h = np.array(hists)
print("test team-hist prob std (mean over classes):", float(h.std(0).mean()))
print("test team-hist max prob mean:", float(h.max(1).mean()))
