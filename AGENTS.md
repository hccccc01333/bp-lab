# 协作约定 / Working agreements

适用于在本仓库工作的所有代理与贡献者。These rules apply to every agent and contributor in this repository.

## 1. 推送节奏 / When to push

- **研究迭代期间只做本地提交,不推送。** During active research iterations, commit locally; do not push.
- 推送只在**一个研究主题形成闭环**时进行:结论有仓库内证据支撑、代码可运行、测试通过、
  文档与 README 同步、隐私扫描通过。 Push only when a research thread reaches a coherent,
  self-contained milestone: claims trace to in-repo evidence, code runs, tests pass,
  docs and README are in sync, and the privacy scan is clean.
- **每次推送前必须显式征得用户确认**,并展示将要推送的提交列表与变更摘要。
  Always ask for explicit user confirmation before pushing, showing the commits and a change summary.
- **禁止 force push / history rewrite**,除非用户明确要求清理历史。
  Never force-push or rewrite history unless the user explicitly asks for it.

## 2. 公开仓库内容 / Public-repo hygiene

- 不得出现本地机器绝对路径、AI 会话/提示词/角色措辞、私有数据路径或外部项目绝对路径。
  No local absolute paths, AI-session/prompt/role wording, private data paths, or external
  project absolute paths.
- 生成产物(JSON/manifest/CSV)中的路径也必须是仓库相对路径。
  Generated manifests and artifacts must use repo-relative paths only.
- 区分"教练动作一致率"与"决策质量/胜率";代理指标必须显式标注,不能写成策略优劣证据。
  Distinguish coach-action agreement from decision quality / win rate; proxy metrics must be
  labelled and never presented as evidence of better strategy.
- 负结果与边缘结果如实标注,不得包装成正结果。
  Negative and marginal findings must be labelled honestly, never packaged as positive results.

## 3. 复现与验证 / Reproducibility

- 数字必须能指到仓库内的报告或 findings 文件;不得编造。
  Every number must trace to an in-repo report or findings file; never invent one.
- 提交前运行相关测试、编译检查、链接有效性检查与隐私扫描。
  Before committing, run relevant tests, compile checks, link checks, and the privacy scan.
- 数据授权状态未确认时写 `TBD / 需确认`,不得声称数据集已发布或排行榜已上线。
  Unconfirmed data licensing is `TBD / 需确认`; never claim a released dataset or live leaderboard.
