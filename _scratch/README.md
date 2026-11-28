# `_scratch/` — 本地临时工作区 / Local scratch space

This directory is the **single place** for local-only, throwaway artifacts.
Nothing in here is committed (contents are ignored by `.gitignore`); only this
README and the `.gitkeep` markers are tracked so the layout exists in fresh clones.

本目录是本地临时产物的**统一存放处**，内容不会提交进 git，只有本说明和
`.gitkeep` 占位文件被跟踪，以保证新克隆时目录结构存在。

| Subfolder | Use / 用途 |
|---|---|
| `cache/` | LLM / experiment caches, generated empty inputs (e.g. `empty_raw_games.jsonl`). 实验缓存、生成的占位输入。 |
| `downloads/` | Raw scraped page dumps, downloaded archives kept only for reverse-engineering. 抓取网页转储、仅供逆向分析的下载物。 |
| `reference/` | Third-party reference clones / vendored snippets (never part of this project). 第三方参考仓库克隆、借鉴代码片段。 |

## Rules / 约定

1. Anything here must be reproducible or disposable — never put unique research
   results, datasets, or final reports here. Put those in `data/`, `reports/`, `runs/`.
   此处内容必须可复现或可丢弃——不要放唯一的研究结果、数据集或最终报告。
2. Scripts should create their own cache files under `cache/` and tolerate a
   missing file by regenerating it. 脚本应在 `cache/` 下生成缓存，缺失时自行重建。
3. When a scratch artifact becomes a real deliverable, move it to the proper
   top-level folder and commit it explicitly. 临时产物若要转正，移到对应顶层目录再提交。
