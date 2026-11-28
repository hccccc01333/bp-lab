# Mathematical Foundations of the KPL Ban/Pick Decision Process

> Self-contained foundations note for the KPL BP research project. It formalises the decision
> process, the series-win DP, opponent-belief updating, CFR/regret matching, off-policy
> evaluation, and calibration/inference, and states which tools add information versus
> re-encode the same offline distribution. Every empirical number is cited to a local file;
> no new experiments are reported. This is the only file created by this task.
>
> Reading guide: §1 fixes the game and what is observable; §2–§4 formalise objectives and
> solution concepts; §5–§6 formalise counterfactual evaluation and measurement; §7 separates
> genuine information from re-encodings. Formulas are in LaTeX-style notation; every
> empirical statement carries a local path citation.

---

## 0. Notation

$\mathcal H$ = hero set, $|\mathcal H|=H\approx100$ (`docs/bp_series_framework.md` §0). Players are teams $i\in\{A,B\}$; each hand is taken by side $c\in\{\text{blue},\text{red}\}$, mapped by $\sigma_g$ in game $g$. From game 2 the previous loser chooses side (default red; in game 7 the first-to-three team chooses, default blue): `src/kplbp/env/series.py:136-174,267-279`; `docs/bp_series_framework.md` line 28. Wins needed $n=\mathrm{bo}/2+1$ ($2,3,4$ for BO3/5/7): `src/kplbp/env/series.py:98`. Game index $g$, score $z=(z_A,z_B)$. $U_g^A,U_g^B\subseteq\mathcal H$ are heroes already **picked** by each team in games $<g$ (per team; cross-team reuse legal; bans reset): `docs/bp_series_framework.md` §1.1 lines 35-40; `src/kplbp/env/draft.py:13-15`. $P_t^c,B_t^c$ = picks/bans already made in the current game by side $c$; $\Delta_{\text{elo}}$ the Elo difference (`src/kplbp/env/series.py:200-211`). Hand horizon $T=20$ in the 5-ban era ($4+6+6+4$), $18$ in the 4-ban era, $10$ in game 7: `docs/bp_series_framework.md` §1.2; `src/kplbp/env/draft.py:100-141`; `src/kplbp/env/blind.py:44-45`.

---

## 1. BP as a partially observable stochastic / extensive-form game

### 1.1 State

Public state at hand $t$ of game $g$:
$$s_t=\big(z,\;g,\;\sigma_g,\;U_g^A,\;U_g^B,\;(P_t^{\text{blue}},P_t^{\text{red}}),\;(B_t^{\text{blue}},B_t^{\text{red}}),\;\Delta_{\text{elo}},\;t,\;\phi_t\big),$$
with phase $\phi_t\in\{\text{ban1},\text{pick1},\text{ban2},\text{pick2}\}$ (`src/kplbp/env/draft.py:468-480`). Private state of team $i$ is its hidden system/intent $S_i$ plus unobserved fear-set/adaptation parameters (`docs/bp_series_framework.md` §2.1). Chance state is $Y_g\sim\mathrm{Bernoulli}(p_g^{\text{blue}})$, sampled at game resolution (`src/kplbp/env/series.py:195-213`). Hence a finite-horizon **POSG with chance nodes**, equivalently a two-player imperfect-information extensive-form game plus nature.

### 1.2 Action space and exact legal mask

Actions are single heroes, $\mathcal A_t=\mathcal H$. Let $C_t=P_t^{\text{blue}}\cup P_t^{\text{red}}\cup B_t^{\text{blue}}\cup B_t^{\text{red}}$ and $-i$ the acting team's opponent. The mask, exactly as in `docs/bp_series_framework.md` §1.1 lines 42-49 and `src/kplbp/env/draft.py:332-355`, is

$$
\mathcal L(s_t)=\begin{cases}
\mathcal H\setminus(C_t\cup U^{i}), & g\le6,\ \text{pick}\quad[\text{global BP: no own reuse}],\\
\mathcal H\setminus(C_t\cup U^{-i}), & g\le6,\ \text{ban}\quad[\text{2026 rule 6.2: no opponent-used}],\\
\mathcal H\setminus P_t^{c}, & g=7\ \text{(blind: no bans, mirrors allowed, }U\text{ ignored)}.
\end{cases}$$

Corpus checks: 92/98,530 same-team repeat picks (0.093%) and 31/26,160 cross-game ban hits (0.12%) (`docs/bp_series_framework.md` §1.1); 53/63,487 game-2+ bans hitting opponent-used heroes (0.08%) (`src/kplbp/env/draft.py:344-347`). Masked size $|\mathcal L|=H-|C_t\cup U^{i\ \text{or}\ -i}|$; in game 7 only own picks are blocked and opponent picks are hidden (`src/kplbp/env/blind.py:66-87`).

The hand order itself is asymmetric and part of the state: $B\,R\,B\,R$ bans, then
$B\,R\,R\,B\,B\,R$ picks, then $R\,B\,R\,B\,R\,B$ bans, then $R\,B\,B\,R$ picks
(`docs/bp_series_framework.md` §1.2). Blue has first pick plus the 8–9 double pick and the
last ban of phase 2; red has the 2–3 double pick, the first ban of phase 2 and the last
pick. The archive does not resolve order inside consecutive same-team blocks, and the
5-ban template is an "average script": 123 audited series differed 48 times only by such
in-block swaps (`docs/bp_series_framework.md` §1.3, lines 76-86); hand index is therefore
only a proxy for (hands remaining, who acts, phase).

### 1.3 Information sets

The acting side observes own/opp pick-and-ban flags, both used pools, score, game index, side, action type, step fraction, BO size, meta rates and role one-hot (`src/kplbp/env/draft.py:261-268,393-455`); in game 7 opponent pick flags are zeroed (`src/kplbp/env/blind.py:112-147`). Define $\mathcal I_t=\{h_t:\mathrm{obs}(h_t)=o_t\}$: teams have perfect recall of **public actions** but not of the payoff-relevant hidden type $S_{-i}$ (intent/system, fear set, sandbagging). Four intents are unobservable (`docs/bp_series_framework.md` §3.1, §7); pick-intent entropy 2.35–2.42 with accuracy 20–26% versus ban "拆组合" entropy 1.73/accuracy 46% (`docs/eval_ope_conclusion.md` lines 25-33).

### 1.4 Reward / objective options

1. **Coach-action likelihood**: $u_{\mathrm{IL}}(a_t\mid h_t)=\log\pi_b(a_t\mid h_t)$ or $\mathbf 1[a_t=a_t^{\text{coach}}]$; measures imitation of the behaviour policy, *not* win quality. Its softmax is usable as $\pi_b$ proxy: high-confidence decisions are ~4× more accurate (`docs/eval_ope_conclusion.md` lines 15-23).
2. **Series win probability**: terminal $u_i=\mathbf 1[i\text{ wins series}]$, interim value $V(z)$ of §2, fed by single-game $p_g$ from the simulator (`src/kplbp/env/series.py:205-213`). Best reported per-game signal is weak: test AUC 0.596→0.605 with hero quality (`reports/research_conclusions_202611.md` §5), v16 player-conditioned AUC 0.63 (`reports/series_value_dp.md` §5), ordered features 0.490 ≤ unordered 0.497 (`reports/research_conclusions_202611.md` §5).
3. **Proxy draft value**: $V_{\text{proxy}}=\sum_k w_k c_k$, $c=(\Delta\text{meta},\Delta\text{roles},\Delta\text{caps},\Delta\text{binding},\text{matchup})$ with two weight sets (`src/kplbp/search/proxy_value.py:30-39,120-136`); its header states it is **not credible** (credibility gate failed, `reports/value_credibility_a.md`). ILP coefficients are descriptive, "not causal", and P2 counters failed out-of-time (−1.1pp): `src/kplbp/optimizer.py:14-15,276-358`.

### 1.5 Observed vs latent

| Quantity | Status | Source |
|---|---|---|
| $z,g,\sigma_g,U^A,U^B,P^c,B^c$, Elo | observed / reconstructible | `docs/bp_series_framework.md` §1.1 |
| Opponent ban/pick sequence | observed games 1–6, hidden G7 | `src/kplbp/env/blind.py:112-120` |
| System $S$, fear set, intent, adaptation, sandbagging | **latent** | `docs/bp_series_framework.md` §§2.1,3.1,7 |
| $Y_g$ | latent until resolved by nature | `src/kplbp/env/series.py:205-231` |
| Snapshot "meta" features | observed but contaminated unless lagged ≥2 days | `reports/research_conclusions_202611.md` §1 (AUC 0.808 at 0-day → 0.497 at 1-day) |

---

## 2. Series win-probability DP

### 2.1 Recurrence and boundaries

$V(a,b)$ = probability of reaching $n$ wins before the opponent from score $(a,b)$, with per-game probabilities $p_0,p_1,\dots$ indexed by games played (`reports/series_value_dp.md` §1; `src/kplbp/env/series_value.py:31-57`):

$$V(a,b)=p_{a+b}V(a+1,b)+(1-p_{a+b})V(a,b+1),\quad 0\le a<n,\ 0\le b<n,$$
$$V(n,b)=1\ (b<n),\qquad V(a,n)=0\ (a<n),$$

requiring at least $(n-a)+(n-b)-1$ probabilities (`src/kplbp/env/series_value.py:45-46`). $p_{a+b}$ may differ per game — different drafts, blind game 7 — which is why the score-indexed DP is needed.

### 2.2 Closed form and marginal value of a game

For constant $p$, BO$(2k+1)$ with $k=n-1$ (`src/kplbp/env/series_value.py:60-63`;
used as the closed-form test oracle in `tests/test_series_value.py`, 22 cases,
`reports/series_value_dp.md` line 17):
$$P_{\mathrm{BO}}(p)=\sum_{i=0}^{k}\binom{k+i}{i}p^{k+1}(1-p)^i.$$
Game marginal (value of winning the next game, in series-probability points):
$$m(z;p)=V(z+e_A;p)-V(z;p)\qquad(\texttt{game\_marginal},\ \texttt{series\_value.py:71-76}).$$
BO7 evidence: at 0–0, $p=0.50$, $m=0.1562$; at 3–3, $p=0.50$, $m=0.5000$; at 0–0 the marginal *falls* with own strength (0.156 at $p=0.50$ vs 0.111 at $p=0.60$) — the mathematics of "势" (`reports/series_value_dp.md` §3). DP vs sum at $p=0.55$ BO7: 0.6083 vs 3.850; at $p=0.60$: 0.7102 vs 4.200 (`reports/series_value_dp.md` §2).

### 2.3 Order invariance

First-to-$n$ in BO$(2n-1)$ equals "≥$n$ wins among $2n-1$ independent Bernoulli trials":
$$V=\sum_{j=n}^{2n-1}[x^j]\prod_{g=1}^{2n-1}\big((1-p_g)+p_gx\big),$$
a coefficient of a product whose generating polynomial is symmetric in the **multiset** $\{p_g\}$. Hence $[0.9,0.5,0.5]$, $[0.5,0.9,0.5]$, $[0.5,0.5,0.9]$ all give 0.700000 (`reports/series_value_dp.md` §4). So "saving a strong lineup for game 5" does not change ex-ante $V$; it changes the *conditional* marginals $m(z;p)$ at reached states under the remaining hero pool (`reports/series_value_dp.md` §4).

### 2.4 Why JueWuDraft's sum is not a probability

JueWuDraft uses $r=\sum_{g=0}^{D-1}\phi(\text{lineup}_g)$ (`src/kplbp/env/series_value.py:1-8`). At constant $p=0.55$ over BO7 this is 3.85 (`reports/series_value_dp.md` line 4, §2 table): it exceeds 1, grows unbounded in $D$, fails to saturate at $p\to1$, violates $V(n,\cdot)=1$, and is maximised by taking games already won (`src/kplbp/env/series_value.py:6-10`). It is a heuristic score, not a probability or proper scoring rule.

---

## 3. Belief-state update for opponent intent/system

### 3.1 Posterior and likelihood terms

$S\in\mathcal S$ is the opponent's hidden system/intent with prior $b_0(S)=\pi_{\text{coach}}(S)$. After opponent action $a_t^{\text{opp}}$:
$$\ell_t(S)=P(a_t^{\text{opp}}\mid S,h_t)\propto\begin{cases}\kappa_{\text{ban}}\mathbf 1[h\in k(S)\cup E(S)]+\varepsilon,&a_t^{\text{opp}}=\text{ban }h,\\ \kappa_{\text{pick}}P(h\in C(S)\mid S)+\varepsilon,&a_t^{\text{opp}}=\text{pick }h,\end{cases}$$
with keystone $k(S)$, enablers $E(S)$, composition $C(S)$. Binding pairs make $\ell_t$ informative: $P(\text{张良}\mid\text{王昭君})=0.74$ (lift 24.1), $P(\text{太乙真人}\mid\text{孙尚香})=0.91$ (lift 11.0), $P(\text{盾山}\mid\text{艾琳})=0.75$ (lift 7.1), $P(\text{钟馗}\mid\text{小乔})=0.29$ (lift 5.7); held-out "see A, predict B in final lineup" gave 0.509 vs meta 0.063 ($+0.446$, $n=2297$), ~8× (`docs/opponent_belief.md` 尝试 B).

### 3.2 Recursive Bayes with cross-game decay

Within a game, with decay exponent $\alpha\in(0,1]$:
$$b_t(S)=\frac{b_{t-1}(S)^{\alpha}\ell_t(S)}{\sum_{S'}b_{t-1}(S')^{\alpha}\ell_t(S')}.$$
Across games the framework requires $b_{g+1}=\mathrm{update}(b_g,\text{20 hands}+\text{result})$ with decay (`docs/bp_series_framework.md` §2.3); a hierarchical form is
$$b_{g+1,0}(S)=(1-\beta_g)\pi_{\text{coach}}(S)+\beta_g b_{g,T}(S),\quad \beta_g\in[0,1]\ \text{(e.g. }\rho^g\text{)}.$$
Decay is justified empirically: over 4,608 team-game transitions, next game repeats 0.96/5 bans, ban-set Jaccard 0.12, and no revenge ban (0.36/5 after loss vs 0.42/5 after win) — a weak damped prior, not a hard rule (`docs/bp_series_framework.md` §2.2).

### 3.3 Expected-denial value of a ban

With system strength $w_S$ (`docs/bp_series_framework.md` §4):
$$V_{\mathrm{deny}}(a)=\sum_S b_t(S)\Big[w_S\mathbf 1\big(a\in k(S)\cup E(S)\big)+w_S P\big(S\text{ needs }a\text{ as counter}\big)\Big]+\mathrm{Meta}(a),$$
i.e. $\mathbb E_{S\sim b_t}[\Delta_S(a)]$ with $\Delta_S(a)=V(S)-V(S\mid a\ \text{removed})$.

### 3.4 Verified redundancy

The belief signal is real but adds no decision value: 1-of-58 feature ban $\Delta$Top-3 $+0.36$pp CI $[-0.48,+1.27]$, pick $+0.30$pp CI $[-0.24,+0.85]$; opponent-desire $+0.00/+0.30$pp; score prior monotonically worse ($-1.0$pp at $\alpha=2$) (`docs/opponent_belief.md` 尝试 C table). Mechanism: $b_t$ is a deterministic function of history $h_t$ and co-occurrence statistics, and base logits compress the same history/corpus, so once logits condition on $h_t$, $\mathbb E[Y\mid h_t,b_t]=\mathbb E[Y\mid h_t]$ (`docs/opponent_belief.md` lines 61-67). This explains all structured-prior negatives concretely.

---

## 4. Regret matching / CFR

### 4.1 Counterfactual values

For profile $\sigma$, reach $\pi^\sigma(h)=\prod_j\pi_j^\sigma(h)$, $\pi_{-i}^\sigma(h)=\prod_{j\ne i}\pi_j^\sigma(h)$; for $I\in\mathcal I_i$, $a\in A(I)$:
$$v_i(\sigma,I,a)=\sum_{h\in I}\pi_{-i}^\sigma(h)\sum_{z\in Z(h,a)}\pi_i^\sigma(h\to z)\,u_i(z),$$
with nature in the reach term; game-7 simultaneity is modelled as sequential moves with hidden observations (`src/kplbp/env/blind.py:8-11`).

### 4.2 Regret and strategy

$$R_i^{T}(I,a)=\sum_{t=1}^{T}\Big[v_i(\sigma^{t},I,a)-\sum_{a'\in A(I)}\sigma_i^{t}(I,a')v_i(\sigma^{t},I,a')\Big],$$
$$\sigma_i^{T+1}(I,a)=\frac{[R_i^{T}(I,a)]_+}{\sum_{a'\in A(I)}[R_i^{T}(I,a')]_+}\quad\text{(uniform if denominator 0).}$$
With payoff range $\Delta_i$, $\bar R_i^T\le\Delta_i\sqrt{|A_i|/T}$ (or $\Delta_i\sqrt{|\mathcal I_i||A_i|/T}$ with sampled updates), giving Nash convergence at $O(1/\sqrt T)$ in two-player zero-sum games.

### 4.3 Exploitability and feasibility

$$\varepsilon(\sigma)=\tfrac12\sum_{i=1}^2\Big(\max_{\sigma_i'}u_i(\sigma_i',\sigma_{-i})-u_i(\sigma)\Big),$$
zero iff Nash. **Complexity**: one game's public tree has $\prod_{t=0}^{19}(H-t)\approx100!/80!\sim10^{39}$ nodes before game count, chance and side-choice nodes, with $|A(I)|$ up to ~100; CFR traverses it each iteration — impossible on CPU (or any current hardware) without drastic abstraction. Worse, imitation likelihood is not a zero-sum payoff, series win needs credible $p_g$ (AUC ~0.60, `reports/research_conclusions_202611.md` §5), proxy value is non-credible (`src/kplbp/search/proxy_value.py:1-15`), and ILP coefficients are descriptive (`src/kplbp/optimizer.py:14-15`). Regret bounds would hold **for the mis-specified game**, so the formal result has no deployment value here.

---

## 5. Off-policy evaluation

Behaviour $\pi_b$ = coach, target $\pi_e$ = agent, logged $\mathcal D=\{(h_j,a_j,r_j)\}$, $a_j\sim\pi_b$.

### 5.1 Single-step IPS

$\widehat V_{\mathrm{IPS}}=\frac1n\sum_j\rho_j r_j$, $\rho_j=\pi_e(a_j|h_j)/\pi_b(a_j|h_j)$; top-1 target gives $1/\pi_b(a_j^{\text{top1}}|h_j)$. Applied per hand with single-game win reward: ban $-0.67$pp CI $[-4.9,+3.4]$, pick $+2.05$pp CI $[-1.1,+5.0]$ (`docs/eval_ope_conclusion.md` lines 37-44). But it is the wrong model: changing hand $k$ changes all later states and the reward depends on the full 10-pick lineup, so the bandit context is endogenous to earlier actions; recorded, not concluded.

### 5.2 Trajectory IPS and SNIPS

For trajectory $\tau$ of $H$ hands, terminal reward $R(\tau)$:
$$w(\tau)=\prod_{h=1}^{H}\frac{\pi_e(a_h|s_h)}{\pi_b(a_h|s_h)},\qquad \widehat V_{\mathrm{traj}}=\frac1N\sum_\tau w(\tau)R(\tau),\qquad \widehat V_{\mathrm{SNIPS}}=\frac{\sum_\tau w(\tau)R(\tau)}{\sum_\tau w(\tau)}.$$
SNIPS is biased but lower variance; it cannot rescue a collapsed effective sample size.

### 5.3 Doubly robust

With $Q(s,a)$, $V(s)=\sum_a\pi_e(a|s)Q(s,a)$, terminal reward $r_h=0$ for $h<H$, $r_H=R$:
$$\widehat V_{\mathrm{DR}}=\frac1N\sum_\tau\Big[V(s_1)+\sum_{h=1}^H\rho_{1:h}\big(r_h+V(s_{h+1})-Q(s_h,a_h)\big)\Big],\quad\rho_{1:h}=\prod_{j\le h}\rho_j.$$
Unbiased if either $\pi_b$ or $Q$ is correct; with terminal-only rewards $Q$ must be a full-horizon draft value model. The project's model is AUC 0.63 with invalid sigma, so DR degenerates to biased direct method (`docs/eval_ope_conclusion.md` lines 59-63).

### 5.4 Why weights explode

$\log w=\sum_{h=1}^{H}\log\rho_h$ over $H=16$–$20$ hands gives $\operatorname{Var}(\log w)\approx H\sigma^2$ and a span of order $e^{16}$. With $\mathrm{ESS}=(\sum_\tau w)^2/\sum_\tau w^2$, the trajectory check measured **1.30/165 (0.8%)** ban and **1.98/165 (1.2%)** pick, log weights $[1.3,17.5]$ and $[2.3,17.7]$, one game contributing 87.4%/70.4% of total weight (`docs/eval_ope_conclusion.md` lines 46-57; `reports/ope_trajectory_check.json`). Usability requires all of: (i) ≥10× more trajectories, (ii) per-hand immediate rewards to shorten the product, (iii) a much better $Q$ for DR — absent and not constructible without a new data source (`docs/eval_ope_conclusion.md` lines 65-70).

---

## 6. Calibration and evaluation mathematics

### 6.1 Proper scores and ECE

$\mathrm{NLL}=-\frac1n\sum_i\log p_{i,y_i}$; $\mathrm{Brier}=\frac1n\sum_i\sum_c(p_{ic}-\mathbf 1[y_i=c])^2$; $\mathrm{ECE}=\sum_{m=1}^M\frac{|B_m|}{n}|\mathrm{acc}(B_m)-\mathrm{conf}(B_m)|$. Temperature scaling is nearly useless (ban $T=1.10$ lowers NLL by 0.0009, CI crosses 0; pick $T=1.00$ unchanged), ECE ban 0.036 / pick 0.076 — softmax already calibrated (`docs/eval_ope_conclusion.md` lines 6-13; `reports/selector_calibration.json`). Confidence is real: low-50% accuracy 17.8%/18.5%, high-50% 48.6%/36.8%, high-90% 75.2%/77.3% (same file, lines 15-23).

### 6.2 Paired cluster bootstrap

Resample **clusters** (matches), not hands; paired means both models use the same resampled cluster indices. For estimator $\hat\theta$ and $B$ replicates:
$$\widehat{\mathrm{Var}}(\hat\theta)=\frac{1}{B-1}\sum_{b=1}^B\big(\hat\theta^{*(b)}-\bar\theta^*\big)^2,\qquad \mathrm{CI}_{95\%}=\hat\theta\pm1.96\,\widehat{\mathrm{SE}}$$
(or percentile $[\mathrm q_{0.025},\mathrm q_{0.975}]$). The project uses this "按比赛聚类 bootstrap 95% CI": full-history vs short-window Top-3 paired differences $-0.0285[-0.0412,-0.0158]$ (pick), $-0.0352[-0.0491,-0.0212]$ (ban) (`reports/research_conclusions_202611.md` §2, caption line 16 and table lines 53-58).

### 6.3 Wilson interval

$\hat p=k/n$, $z=1.96$:
$$c=\frac{\hat p+z^2/(2n)}{1+z^2/n},\quad h=\frac{z\sqrt{\hat p(1-\hat p)/n+z^2/(4n^2)}}{1+z^2/n},\quad \mathrm{CI}=[c-h,c+h]$$
(exactly `src/kplbp/optimizer.py:29-39`).

### 6.4 Agreement-with-coach: limits

Top-1/Top-3 agreement is imitation fidelity to $\pi_b$, not win probability or optimality: (a) high scores can be inflated by leakage (0-day AUC 0.808 → 0.497 at ≥1-day, `reports/research_conclusions_202611.md` §1); (b) on-template drafts show no win-rate gain ($\beta=+0.003\pm0.016$, same file §5); (c) intent ambiguity makes a single "correct" action undefined for high-entropy hands (`docs/eval_ope_conclusion.md` lines 25-33). It *can* establish that the model learned $\pi_b$ and that confidences proxy $\pi_b$; "better than coach" needs a credible counterfactual, which OPE/value lack.

---

## 7. What mathematics can and cannot buy us here

**Genuine additions.** The legal mask removes illegal actions at zero statistical cost (`docs/bp_series_framework.md` §1.1; `src/kplbp/env/draft.py:332-355`). The series DP (§2) replaces a mis-specified objective with the correct probability and exposes state-dependent marginals (`reports/series_value_dp.md`), but still needs credible $p_g$. Leakage correction and recent-window training are genuine information fixes — the only two verified positive findings (`reports/research_conclusions_202611.md` §§1-2). Calibration, clustered bootstrap and Wilson intervals improve the ruler, not the agent (`docs/eval_ope_conclusion.md` direction 3).

**Re-encodings (no new information).** Intent/belief features, binding priors, opponent desire, MoE gating and coach distillation are functions of histories/corpora already compressed into base logits; every downstream insertion was zero or negative (`docs/opponent_belief.md` 尝试 C; `reports/research_conclusions_202611.md` §§3-4: gate AUC 0.53–0.58, oracle gap unrealisable, 14-coach distillation 0/25 positive). Proxy value, ILP objectives and search compute descriptive co-occurrence/win-rate statistics, not causal payoffs (`src/kplbp/search/proxy_value.py:1-15`; `src/kplbp/optimizer.py:14-15`; `reports/research_conclusions_202611.md` 全局判定: value/search NO-GO). OPE cannot manufacture counterfactual support from one behaviour policy; ESS 1–2/165 is structural (`docs/eval_ope_conclusion.md` lines 46-70). CFR changes the computation of a strategy, not the game's information; its regret guarantee is vacuous with a weak/re-encoded payoff, and its tree is CPU-intractable.

**Bottom line.** Mathematics can constrain actions, correct objectives, quantify uncertainty and prove why tracks fail. It cannot recover private information never logged (opponent intent, sandbagging, live adaptation), nor turn an AUC-0.6 outcome model into a credible reward for search, OPE or CFR. The honest frontier is empirical: find signals absent from base logits, then reuse this formalism to evaluate them.
