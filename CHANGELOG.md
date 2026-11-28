# Changelog / 版本记录

This file summarizes research milestones. Detailed evidence lives in `docs/`
and `reports/`; raw experiment artifacts live in `runs/` and `data/`.

本文件记录研究里程碑；详细证据见 `docs/` 与 `reports/`，原始实验产物在 `runs/` 与 `data/`。

## Open-source release / 开源首发

- Clean public snapshot: conventional directory layout (`src/`, `scripts/`, `tests/`,
  `docs/`, `research/`, `data/`, `reports/`, `runs/`, `configs/`, `web/`, `dapan_bp/`).
- LLM features now use standard OpenAI-compatible environment variables
  (`LLM_API_KEY` / `OPENAI_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`).
- Scratch artifacts consolidated under `_scratch/`; research results and datasets preserved.
- README: grouped table of contents with stable anchors, polished header, and a new
  Dapan BP visual summary generated from committed findings JSON files.
- Research outputs: overview technical-report outline with a 33-row evidence map, and
  HoKDraftBench v0 evaluation protocol with tiered tasks and leakage controls (drafts).
- HoKDraftBench P1: `--phase` task filter in the bench runner plus an internal T01/T02
  baseline adapter and report (four scorers, two seeds, cluster bootstrap).
- 公开快照：目录结构规范化；LLM 功能改用标准环境变量；临时物统一归入 `_scratch/`；
  README 增加分组目录与大盘研究可视化；研究与数据产物完整保留。

## Research milestones / 研究里程碑

| Phase | Focus | Outcome |
|---|---|---|
| Foundation | Dataset pipeline, hero table, as-of features, bench harness | Reproducible data foundation under `data/processed/` and `src/kplbp/` |
| Imitation | Selector v29 / v29np, wide candidate pool, composition features | Deployed model; Top-3 coach agreement ~50% on 2026-10 holdout |
| Evaluation | BO7 full-series blind test, forward OOS evaluation | Pure-OOS advantage over external baseline in Top-3 agreement |
| "Ought" track | Value models, search, optimization, off-policy evaluation | No positive evidence under current data; negative results documented |
| Knowledge | Design-intent knowledge base, official hero relations, LLM annotations | Retrieved knowledge used as decision-time evidence, not numeric features |
| Versioning | Data-version contract, dual hash, as-of integrity gates | Manifest / audit tooling in `src/kplbp/versioning/` |
| Dapan BP | Second research line for peak/ranked draft | Independent D1–D16 findings; no credible pre-match win signal |

> The project distinguishes **agreement with coach actions** from **win rate**.
> No credible win-rate model exists; see the boundary notes in `README.md`.
>
> 项目严格区分「与教练动作的一致率」和「胜率」；当前没有可信胜率模型，
> 表述边界见 `README.md`。
