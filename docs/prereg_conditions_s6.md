# 预注册：条件 S6 — ListNet 温度校准诊断（结果前写定，轮 3）

> `reports/bench_p3_listnet_power/CONCLUSION.md`：ListNet Top-3 显著 +1.45pp 但 NLL +0.317。
> 本轴检验"NLL 劣势是否纯粹是校准问题"。**温度在评测集上扫描，属于 oracle 诊断，
> 不能部署**；若有效，下一步才做训练期拟合温度的真正验证。

---

## 1. 设置

- split=test、sample=300、seed=42、n-boot=1000；
- `--listnet-temperature` ∈ {0.5, 0.75, 1.0, 1.5, 2.0}；
- 算法固定：`uniform_legal`（基线）、`masked_bc`（锚点）、`listnet_hero_id`；
- 输出 `reports/bench_conditions_s6/`。

## 2. 假设与判据

**H-S6a**：存在 T > 1 使 ListNet 的 NLL 低于 masked_bc（配对 CI 上界 < 0）。
- 若成立 → 排序增益可用，校准可修；下一步做训练期温度拟合。
**H-S6b**：温度扫描不改变 Top-3（ListNet 的排序与温度单调无关）。
- 若不成立 → 数值实现或 masked fill 有问题，需修 harness。
**H-S6c**：oracle 最优温度的 NLL 改善幅度记录为上限（ Upper bound），
不得当作可部署收益。

## 3. 边界

- 在评测集上选 T = 数据泄漏，结论只能是"校准可修复的上限";
- 单 seed / 300 决策，方向性诊断。
