"""BP decision aid: given a partial lineup, rank candidates by projected win-rate gain.

Model: P(win) = sigmoid(a + b * V), V = sum(my hero win-rate gains) - sum(opp gains)
where gain(hero) = 赛事 win_rate(hero, date) - 0.5 (date-aligned, strict prior).

For each candidate c:
    gain_pp = [P(win | my picks + c) - P(win | my picks)] * 100

This is an interpretable, explainable BP aid: "picking X raises our projected
win rate by +2.3pp given the current lineup". Two modes:
  - pick: rank candidates to ADD to my lineup
  - ban:  rank candidates to REMOVE from opponent's options (by how much they'd
          help opponent if opponent picked them)

Demo: replay real 2026-10 games at each pick stage, show top candidates, and
report where the coach's actual pick ranked.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class LineupAid:
    def __init__(self, model_path, daily_path, strict=True, min_pick_rate=0.02):
        m = json.load(open(model_path, encoding="utf-8"))
        self.a, self.b = m["intercept"], m["coef"]
        self.k = m.get("shrink_k", 0.0)
        self.min_pr = min_pick_rate
        daily = pd.read_parquet(daily_path)
        sub = daily[daily.bracket == "赛事"].copy()
        pw = sub.pivot_table(index="date", columns="hero_id", values="win_rate", aggfunc="last")
        pp = sub.pivot_table(index="date", columns="hero_id", values="pick_rate", aggfunc="last").reindex(columns=pw.columns)
        self.dd = pd.to_datetime(pw.index).values.astype("datetime64[D]")
        self.hcol = {int(h): i for i, h in enumerate(pw.columns)}
        self.wr = pw.values
        self.pr = pp.values
        self.strict = strict

    def set_date(self, date_str):
        gdn = pd.to_datetime(str(date_str)[:10]).to_datetime64().astype("datetime64[D]")
        self.j = int(np.searchsorted(self.dd, np.array([gdn]), side="left" if self.strict else "right")[0] - 1)

    def gain(self, hero):
        """Shrunk win-rate gain; returns None if the hero has too few samples."""
        if self.j < 0 or int(hero) not in self.hcol: return None
        i = self.hcol[int(hero)]
        wr, pr = self.wr[self.j, i], self.pr[self.j, i]
        if not (np.isfinite(wr) and np.isfinite(pr)) or pr < self.min_pr:
            return None
        w = (wr * pr + 0.5 * self.k) / (pr + self.k) if (pr + self.k) > 0 else 0.5
        return float(w - 0.5)

    def win_rate(self, my_picks, opp_picks):
        def v(picks):
            return sum(g for h in picks if (g := self.gain(h)) is not None)
        return float(sigmoid(self.a + self.b * (v(my_picks) - v(opp_picks))))

    def rank(self, my_picks, opp_picks, pool, excluded):
        base = self.win_rate(my_picks, opp_picks)
        ex = set(int(x) for x in excluded)
        out = []
        for c in pool:
            c = int(c)
            if c in ex: continue
            g = self.gain(c)
            if g is None: continue   # insufficient data — don't rank it
            after = self.win_rate(my_picks + [c], opp_picks)
            out.append((c, (after - base) * 100.0, g))
        out.sort(key=lambda x: -x[1])
        return base, out


def make_names():
    h = pd.read_parquet(ROOT / "data/processed/heroes.parquet")
    return dict(zip(h.hero_id.astype(int), h.hero_name.astype(str)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo-date", default="2026-10-15")
    ap.add_argument("--n-games", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("reports/bp_decision_aid_demo.json"))
    args = ap.parse_args()

    aid = LineupAid(ROOT/"data/models/lineup_win_model.json", ROOT/"data/processed/91m/hero_daily.parquet")
    names = make_names()
    all_heroes = sorted(names)

    g = pd.read_parquet(ROOT/"data/processed/games.parquet")
    g = g[(g["ban_count"]==5) & (g["date"]>=args.demo_date)].sort_values("date")
    demo = []
    for r in g.head(args.n_games).itertuples(index=False):
        aid.set_date(str(r.date)[:10])
        bp=[int(x) for x in r.picks_blue]; br=[int(x) for x in r.picks_red]
        bb=[int(x) for x in r.bans_blue]+[int(x) for x in r.bans_red]
        entry={"date":str(r.date)[:10],"match":str(r.match_id),"game_no":int(r.game_no),
               "blue_win":float(r.blue_win),"stages":[]}
        for k in range(1,6):
            my, opp = bp[:k-1], br[:k-1]   # before the k-th blue pick
            base, ranked = aid.rank(my, opp, all_heroes, bb+my+opp)
            actual = bp[k-1]
            act_rank = next((i+1 for i,(c,_,_) in enumerate(ranked) if c==actual), -1)
            act_gain = next((g for c,g,_ in ranked if c==actual), 0.0)
            entry["stages"].append({
                "pick_no":k,"base_winrate":round(base,4),
                "top5":[{"hero":names.get(c,str(c)),"gain_pp":round(g,2),"wr_gain":round(wg,4)} for c,g,wg in ranked[:5]],
                "actual_pick":names.get(actual,str(actual)),"actual_rank":act_rank,"actual_gain_pp":round(act_gain,2),
            })
        demo.append(entry)
        print(f"\n=== {entry['date']} {r.blue_team} vs {r.red_team} G{entry['game_no']} (blue_win={entry['blue_win']}) ===",flush=True)
        for st in entry["stages"]:
            top=" ".join(f"{t['hero']}+{t['gain_pp']:.1f}" for t in st["top5"])
            print(f"  pick{st['pick_no']}: base {st['base_winrate']:.3f} | top5: {top} | 教练选 {st['actual_pick']}(rank {st['actual_rank']}, +{st['actual_gain_pp']:.1f}pp)",flush=True)

    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps({"model":{"a":aid.a,"b":aid.b},"demo":demo},ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"\n[out] {args.out}")


if __name__=="__main__":main()
