"""
D1 negative-result diagnosis:
 (a) hero-ID coverage of priors vs actual picks
 (b) hero one-hot logistic (flexible) out-of-time vs single-feature V
 (c) player-skill (masterScore / player_hash) signal
 (d) label integrity & base-rate checks
Writes findings/D1_diagnose.json, reports/D1_diagnose.txt
"""
import os, json
import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss

import d1_common as C

ROOT = C.ROOT
OUT_J = os.path.join(ROOT, "dapan_bp", "findings", "D1_diagnose.json")
OUT_T = os.path.join(ROOT, "dapan_bp", "reports", "D1_diagnose.txt")
SPLIT = "2026-11-01"
lines = []
def p(*a):
    s = " ".join(str(x) for x in a); lines.append(s); print(s)

def main():
    games = C.load_peak_games()
    tr = games[games.date < SPLIT].reset_index(drop=True)
    te = games[games.date >= SPLIT].reset_index(drop=True)

    # ---------------- (a) coverage ----------------
    p("="*90); p("(a) HERO-ID COVERAGE"); p("="*90)
    np_pr = C.load_priors("new")["peak_win"]
    kpl = pd.read_parquet(os.path.join(C.DATA,"games.parquet"))
    kp = C.load_kpl_prior(kpl, date_cut=SPLIT)
    all_pick_ids = [h for r in games.itertuples(index=False) for h in r.picks_blue+r.picks_red]
    uniq = set(all_pick_ids)
    p("unique hero ids picked in peak:", len(uniq))
    p(f"covered by dapan_prior: {len(uniq & set(np_pr))}/{len(uniq)} = {len(uniq&set(np_pr))/len(uniq):.3f}")
    p(f"covered by KPL hist prior: {len(uniq & set(kp))}/{len(uniq)} = {len(uniq&set(kp))/len(uniq):.3f}")
    frac = np.mean([sum(h in np_pr for h in r.picks_blue+r.picks_red)/10 for r in games.itertuples(index=False)])
    p(f"fraction of pick slots with a dapan prior value: {frac:.4f}")
    p("dapan_prior hero ids:", sorted(np_pr.keys()))
    p("missing (picked but no prior):", sorted(uniq - set(np_pr)))

    # ---------------- (b) flexible hero one-hot ----------------
    p("\n"+"="*90); p("(b) FLEXIBLE HERO ONE-HOT LOGISTIC (out-of-time)"); p("="*90)
    hero_ids = sorted(uniq | set(np_pr.keys()))
    hi = {h:i for i,h in enumerate(hero_ids)}
    def onehot(df):
        X = np.zeros((len(df), len(hero_ids)))
        for i,r in enumerate(df.itertuples(index=False)):
            for h in r.picks_blue: X[i, hi[h]] += 1
            for h in r.picks_red: X[i, hi[h]] -= 1
        return X
    Xtr, Xte = onehot(tr), onehot(te)
    for Cc in [0.001, 0.01, 0.1, 1.0, 10.0]:
        m = LogisticRegression(C=Cc, solver="liblinear", max_iter=3000)
        m.fit(Xtr, tr.y.values)
        pr = m.predict_proba(Xte)[:,1]
        p(f"  C={Cc:<7} train_AUC={roc_auc_score(tr.y.values,m.predict_proba(Xtr)[:,1]):.4f} "
          f"test_AUC={roc_auc_score(te.y.values,pr):.4f} Brier={brier_score_loss(te.y.values,pr):.4f}")

    # ---------------- (c) player skill ----------------
    p("\n"+"="*90); p("(c) PLAYER-SKILL SIGNALS"); p("="*90)
    ms_tr = tr.master_score.values
    ms_te = te.master_score.values
    tw_tr = pd.to_numeric(tr.target_won, errors="coerce").values
    tw_te = pd.to_numeric(te.target_won, errors="coerce").values
    ok_tr = ~np.isnan(ms_tr) & ~np.isnan(tw_tr)
    ok_te = ~np.isnan(ms_te) & ~np.isnan(tw_te)
    p(f"masterScore coverage: train {ok_tr.sum()}/{len(tr)} test {ok_te.sum()}/{len(te)}")
    # account perspective: target_won=1 if account won. Predict target_won from masterScore directly.
    m = LogisticRegression(solver="lbfgs", max_iter=1000)
    m.fit(ms_tr[ok_tr].reshape(-1,1), tw_tr[ok_tr])
    pr = m.predict_proba(ms_te[ok_te].reshape(-1,1))[:,1]
    p(f"  P(account won) ~ masterScore: test AUC={roc_auc_score(tw_te[ok_te],pr):.4f} "
      f"b={m.coef_[0,0]:.5f}")
    # in-sample empirical player win rate from previous games (as-of)
    player_hist = defaultdict(lambda:[0,0])
    ph_tr_feat = np.zeros(len(tr)); ph_te_feat = np.zeros(len(te))
    for i,r in tr.iterrows():
        h=r.player_hash
        if h and player_hist[h][1]>0:
            ph_tr_feat[i]=player_hist[h][0]/player_hist[h][1]
        tw=int(r.target_won) if pd.notna(r.target_won) else 0
        if h: player_hist[h][0]+=tw; player_hist[h][1]+=1
    for i,r in te.iterrows():
        h=r.player_hash
        if h and player_hist[h][1]>0: ph_te_feat[i]=player_hist[h][0]/player_hist[h][1]
    p(f"  as-of player win-rate feature coverage: train {(ph_tr_feat>0).sum()}/{len(tr)} test {(ph_te_feat>0).sum()}/{len(te)}")
    if (ph_te_feat>0).sum()>30:
        m=LogisticRegression(solver="lbfgs",max_iter=1000)
        m.fit(ph_tr_feat.reshape(-1,1),tw_tr)
        pr=m.predict_proba(ph_te_feat.reshape(-1,1))[:,1]
        okp = ~np.isnan(tw_te)
        p(f"  P(account won) ~ as-of player WR: test AUC={roc_auc_score(tw_te[okp],pr[okp]):.4f}")

    # ---------------- (d) label sanity ----------------
    p("\n"+"="*90); p("(d) LABEL SANITY"); p("="*90)
    p("camp1 win rate train/test:", tr.y.mean(), te.y.mean())
    p("target_won mean train/test:", tr.target_won.mean(), te.target_won.mean())
    p("winCamp counts (all):", games.winner_camp.value_counts().to_dict())
    p("corr(y, target_won):", games[['y','target_won']].corr().iloc[0,1])
    # does masterScore relate to y via acntCamp? camp1 win when account is camp1 & won, or account camp2 & lost
    g2 = games.dropna(subset=['master_score','acnt_camp','target_won']).copy()
    pred_w = ((g2.acnt_camp==1) & (g2.target_won==1)) | ((g2.acnt_camp==2) & (g2.target_won==0))
    p("consistency y == (account won from camp perspective):", (g2.y==pred_w.astype(int)).mean())
    # camp1=blue assumption check via team of account? not identifiable; report invariance.
    p("NOTE: camp1='blue' is a naming convention; V is camp1-camp2 difference, AUC invariant.")

    with open(OUT_T,"w",encoding="utf-8") as fh: fh.write("\n".join(lines))
    with open(OUT_J,"w",encoding="utf-8") as fh:
        json.dump({
            "coverage": {
                "n_unique_picked_heroes": len(uniq),
                "n_covered_by_dapan_prior": len(uniq&set(np_pr)),
                "frac_pick_slots_with_prior": float(frac),
                "n_covered_by_kpl_prior": len(uniq&set(kp)),
            },
            "label_sanity": {
                "camp1_win_rate": float(games.y.mean()),
                "target_won_mean": float(games.target_won.mean()),
                "consistency_y_vs_account_perspective": float((g2.y==pred_w.astype(int)).mean()),
            }
        }, fh, ensure_ascii=False, indent=2, default=float)
    p(f"\nWROTE {OUT_T}\nWROTE {OUT_J}")

if __name__=="__main__": main()
