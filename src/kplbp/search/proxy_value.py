"""Transparent proxy lineup evaluator for exploratory search experiments B/C.

IMPORTANT: this is NOT a credible value model.  Experiment A failed its
pre-registered credibility gate (reports/value_credibility_a.md), so anything
computed here is a PROXY OBJECTIVE used only to test search mechanics and
robustness.  Never use it for deployment or win-rate claims.

All components are fixed, auditable rules derived from assets already in the
repo (91m meta prior, role table, KB capability bits, verified binding pairs,
91m same-role matchup residual).  Two weight sets are provided:

    V_SEARCH  - used inside the search
    V_AUDIT   - different components/weights, used only to judge leaves
                (prevents the search from grading its own homework)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

CORE_CAPS = ("前排", "开团", "控制", "保护", "爆发", "持续输出", "消耗", "机动")
ROLES = ("对抗路", "打野", "中路", "发育路", "游走")

# Search-side weights (rule-based proxy, not learned).
V_SEARCH = {
    "meta": 0.35, "roles": 0.20, "caps": 0.15,
    "binding": 0.20, "matchup": 0.10,
}
# Independent audit-side weights. Deliberately different, not a re-tuning.
V_AUDIT = {
    "meta": 0.10, "roles": 0.30, "caps": 0.30,
    "binding": 0.05, "matchup": 0.25,
}


class ProxyValue:
    def __init__(self, seed: int = 20261119):
        global ROLES_MAP
        heroes = pd.read_parquet(ROOT / "data/processed/heroes.parquet")
        self.name_to_id = {str(r.hero_name): int(r.hero_id) for r in heroes.itertuples(index=False)}
        self.role_of = {int(r.hero_id): str(r.role) for r in heroes.itertuples(index=False)}
        ROLES_MAP = self.role_of

        caps = pd.read_csv(ROOT / "data/kb/hero_capabilities_133.csv")
        self.caps = {
            int(r.hero_id): np.array([float(r[c]) for c in CORE_CAPS], dtype=np.float32)
            for _, r in caps.iterrows()
        }

        meta = np.load(ROOT / "data/processed/91m/meta_prior.npz")
        self.meta_dates = [str(x) for x in meta["dates"]]
        self.meta_ids = {int(h): i for i, h in enumerate(meta["hero_ids"])}
        self.meta_prior = np.asarray(meta["prior"], dtype=np.float64)
        self._meta_idx_cache: dict[str, int] = {}

        match = np.load(ROOT / "data/processed/91m/matchup_matrix_residual.npz", allow_pickle=True)
        self.match_ids = {int(h): i for i, h in enumerate(match["hero_ids"])}
        self.role_names = [str(x) for x in match["role_names"]]
        self.residual = np.nan_to_num(
            np.asarray(match["residual_logit"], dtype=np.float64), nan=0.0,
            posinf=0.0, neginf=0.0,
        )

        binding = json.loads(
            (ROOT / "reports/binding_belief.json").read_text(encoding="utf-8")
        )
        self.pairs = [
            (self.name_to_id[p["a"]], self.name_to_id[p["b"]])
            for p in binding["pairs"]
            if p["a"] in self.name_to_id and p["b"] in self.name_to_id
        ]

    # ---------- components ----------

    def _meta(self, picks: list[int], date: str) -> float:
        d = str(date)[:10]
        if d not in self._meta_idx_cache:
            idx = int(np.searchsorted(np.asarray(self.meta_dates), d, side="right")) - 1
            self._meta_idx_cache[d] = max(0, min(idx, self.meta_prior.shape[0] - 1))
        idx = self._meta_idx_cache[d]
        vals = [self.meta_prior[idx, self.meta_ids[int(h)]]
                for h in picks if int(h) in self.meta_ids]
        return float(np.mean(vals)) / 2.0 if vals else 0.0

    @staticmethod
    def _roles(picks: list[int]) -> float:
        return len({ROLES.index(r) for h in picks
                    if (r := ROLES_MAP.get(int(h))) in ROLES}) / 5.0

    def _caps(self, picks: list[int]) -> float:
        vec = np.sum([self.caps.get(int(h), np.zeros(len(CORE_CAPS)))
                      for h in picks], axis=0)
        return float(np.count_nonzero(vec > 0)) / len(CORE_CAPS)

    def _binding(self, picks: list[int]) -> float:
        s = set(int(h) for h in picks)
        return sum(1 for a, b in self.pairs if a in s and b in s) / 2.0

    def _matchup(self, own: list[int], opp: list[int]) -> float:
        """Mean same-role residual of own-vs-opp, with role alignment by index."""
        own = [int(h) for h in own][:5]
        opp = [int(h) for h in opp][:5]
        vals = []
        for i in range(min(len(own), len(opp), 5)):
            a, b = own[i], opp[i]
            if a in self.match_ids and b in self.match_ids:
                r = min(ROLES.index(ROLES_MAP.get(a, ROLES[0])) if ROLES_MAP.get(a) in ROLES else 0,
                        self.residual.shape[0] - 1)
                vals.append(float(self.residual[r, self.match_ids[a], self.match_ids[b]]))
        return float(np.clip(np.mean(vals) / 0.10, -1.0, 1.0)) if vals else 0.0

    # ---------- public API ----------

    def components(self, own: list[int], opp: list[int], date: str) -> dict[str, float]:
        return {
            "meta": self._meta(own, date) - self._meta(opp, date),
            "roles": self._roles(own) - self._roles(opp),
            "caps": self._caps(own) - self._caps(opp),
            "binding": self._binding(own) - self._binding(opp),
            "matchup": self._matchup(own, opp),
        }

    def score(self, own: list[int], opp: list[int], date: str,
              weights: dict[str, float] | None = None,
              perturb: np.random.Generator | None = None) -> float:
        c = self.components(own, opp, date)
        w = dict(weights or V_SEARCH)
        if perturb is not None:
            w = {k: v * float(perturb.uniform(0.8, 1.2)) for k, v in w.items()}
        return float(sum(w[k] * c[k] for k in w))


# Filled at import from heroes.parquet in ProxyValue.__init__ to avoid a second read.
ROLES_MAP: dict[int, str] = {}
