# 对手信念 b(S)：深度尝试与结论

> 2026-11-18。选定"对手信念 b(S)"作为深度尝试方向。过程中用户两次纠正我，
> 最终证明：**我最初"体系不可计算"的判断是错的**——用户的领域知识是对的。

## 用户的关键领域纠正（决定方向）

1. **BP 不固定分路**：0 号位可 pick 任何分路。我从统计倾向错误推断"游走位在最后"，被纠正。
2. **体系是真实强绑定 pair**：指出"鲁班大师+鲁班七号、盾山+艾琳、小乔+钟馗"，
   "选一个另一个明显"、"鲁班七号基本不可能单出"。这推翻了我"体系不可计算"的判断。
3. **服务 BP**：信念最终用于 BP 决策。

## 尝试 A：lift 挖"keystone+3 enabler"（失败——我的方法错了）

`scripts/opponent_belief.py` / `opponent_belief_v2.py`

从全历史高频共现挖 keystone + 3 enabler 当"体系"。决定性诊断：
`P(next∈enablers|keystone)=0.037 < base 0.098`，体系与行为方向相反。

**根因（事后认清）**：这是**我的方法错误**，不是体系不存在。E=3 个 enabler 把真绑定
pair 稀释成噪声（"钟馗:小乔,芈月,后羿"里只有小乔是真伙伴），且用全历史跨版本、
验证任务"预测下一手"本身错误（绑定 pair 不是连续选的）。纠正后放弃此法。

## 尝试 B：用户领域知识 → 强绑定 pair（验证成功！）

`scripts/binding_belief.py`

按研究思路，从 2026 数据挖 lift≥4 的双向强绑定 pair：

```
王昭君+张良     lift 24.1  P(张良|王昭君)=0.74
孙尚香+太乙真人  lift 11.0  P(太乙|孙尚香)=0.91   ← 重点的组合
艾琳+盾山       lift 7.1   P(盾山|艾琳)=0.75      ← 重点的组合
小乔+钟馗       lift 5.7   P(钟馗|小乔)=0.29      ← 重点的组合
```

**信念验证（正确任务：看到 A 后预测 B 在对手最终阵容）**：

```
val:  observed 0.426 vs meta 0.057  (+0.369)
test: observed 0.509 vs meta 0.063  (+0.446)   ← 8 倍，n=2297
```

**用户的领域知识完全正确**：强绑定 pair 是真实的、可从数据验证的、且高度可预测。
我最初的"体系不可计算"结论被推翻。

## 尝试 C：绑定信念接入 BP 决策（三种方式全部无增量）

信号真实，但能否提升我方决策才是"服务 BP"的关键。试了三种接入：

| 接入方式 | 脚本 | ban ΔTop-3 | pick ΔTop-3 |
|---|---|---:|---:|
| 1-of-58 特征维度 | `binding_belief_downstream.py` | +0.36pp CI[−0.48,+1.27] | +0.30pp CI[−0.24,+0.85] |
| 对手欲望特征 | `opponent_desire_downstream.py` | +0.00pp | +0.30pp CI[−0.24,+0.85] |
| score 直接加成 | `binding_score_prior.py` | 单调变差 | α=2 时 −1.0pp |

**三种接入全部无增量**，score prior 甚至单调变差。

## 最终结论（诚实的、区分层面的）

1. **对手信念是真实的**：用户的领域知识正确——强绑定 pair 存在、可验证、可预测（8 倍于 meta）。这不是噪声。
2. **但它对 BP 决策零增量**：三种接入方式都失败。原因不是信号弱，而是**信息冗余**——
   selector 的 base 特征（base 模型 logits、关系先验）已经隐含了绑定信息。若盾山被 pick，
   艾琳的 base logit 本就升高（模型从历史学到共现）。再显式喂绑定分 = 重复编码。
3. **这也解释了所有 prior 负结果**：不是"特征饱和"的抽象口号，而是具体的——
   base logits 是从全历史学的"万物共现压缩表示"，任何从同一历史派生的结构化信号
   （意图、价值、绑定、对手欲望）都是它的函数，无法提供新信息。

## 这说明什么（不夸大、不收口）

- 对手建模方向**没有被证伪**——只是当前接入方式（喂给 same-features 的 selector）无效。
- 要产生增量必须引入**base logits 里没有的信息**：例如实时对手教练风格、系列赛动态、
  或用户领域知识中以另一种形式存在的信号（如"赛马"资源决策、临场 adaptation）。
- 这交给判断——用户是领域专家，且明确反对我过早"收口"。

## 产物

```
scripts/opponent_belief.py / v2.py       -> reports/opponent_belief*.json  (错误方法，留档)
scripts/opponent_system_diagnostic.py     -> reports/opponent_system_diagnostic.json
scripts/opponent_desire.py                -> reports/opponent_desire.json
scripts/opponent_desire_downstream.py     -> reports/opponent_desire_downstream.json
scripts/binding_belief.py                 -> reports/binding_belief.json  (验证成功)
scripts/binding_belief_downstream.py      -> reports/binding_belief_downstream.json
scripts/binding_score_prior.py            -> reports/binding_score_prior.json
```
