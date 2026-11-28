# 项目目录规范 / Project Structure

> 本文件说明仓库的目录职责与归档约定。**核心文件夹名保持行业标准命名，不做重命名**——
> `src/kplbp/paths.py`、约 380 个 `scripts/*.py` 与 `README.md` 都直接引用这些路径，改名会破坏可复现性。
>
> Core folder names follow standard Python project conventions and are intentionally kept stable:
> they are referenced by `src/kplbp/paths.py`, ~380 scripts, and the 1,200-line README.

## 顶层目录 / Top-level layout

| 目录 | 职责 | 是否提交 |
|---|---|---|
| `src/kplbp/` | 可安装 Python 包（`pyproject.toml` 中 `packages.find where=["src"]`）。核心库：env / data / models / rl / search / eval / stack / versioning / bench。 | ✅ 全部提交 |
| `scripts/` | 一次性与常驻实验脚本：训练、评估、抓取、构建、预注册实验（约 380 个）。 | ✅ 提交脚本本身 |
| `tests/` | `pytest` 测试套件（约 40 个）。 | ✅ 提交 |
| `docs/` | 研究/工程文档：预注册、实验方案、复盘、图集（`figures/`）。 | ✅ 提交 |
| `research/` | 研究侧模块与语料：`core/` `methods/` `baselines/` `benchmarks/` `experiments/` `expert_bp_corpus/` `findings/` 等。 | ✅ 提交源码与结论，大数据产物按 `.gitignore` 排除 |
| `dapan_bp/` | 第二研究线（大盘 BP）的独立子项目，自带 `src/scripts/docs/data/reports/tests`。 | ✅ 提交，口径与 KPL 主线不混用 |
| `configs/` | 配置目录；`src/kplbp/paths.py:CONFIGS_DIR` 指向此处。含 `.gitkeep` 以保证新克隆存在。 | ✅ 仅配置模板 |
| `web/` | 轻量 Web 演示（`app.js` / `index.html` / `style.css`）。 | ✅ 提交 |
| `data/` | 数据与派生产物：`processed/` `models/` `external/` 等。大体量文件由 `.gitignore` 排除。 | ⚠️ 仅元数据 / `.gitkeep` |
| `runs/` | 训练/推理运行产物（模型权重、日志）。 | ⚠️ 忽略产物，保留目录占位 |
| `reports/` | 生成的报告、图表、评估 JSON/MD。 | ✅ 提交 `.md` 结论；忽略大 `.json/.csv/.parquet/.log` |
| `_scratch/` | **本地临时工作区**，见下节。 | ❌ 内容不提交，仅 `README.md` 与 `.gitkeep` |
| `.secrets/` | 本地凭据（Camp 登录态等）。 | ❌ 永不提交 |
| `.venv_llm/` | 本地 Python 虚拟环境。 | ❌ 永不提交 |

根目录文件：`README.md`（研究与工程手册，主入口）、`pyproject.toml`（包与 ruff 配置）、
`requirements.txt`（依赖）、`.gitignore`（归档规则）、本文件。

## 临时工作区约定 / `_scratch/`

统一替代旧的散落临时物（`.tmp/`、`.tmp_login/`、根目录抓取网页转储、`*.tmp_patch*.py`）：

- `_scratch/cache/` — 实验缓存、自动生成的占位输入（脚本缺失时应自行重建）。
- `_scratch/downloads/` — 抓取网页/JS 转储、仅供 API 逆向分析的下载物。
- `_scratch/reference/` — 第三方参考仓库克隆与借鉴片段（不属于本项目）。

规则见 [_scratch/README.md](_scratch/README.md)。内容由 `.gitignore` 全量忽略，
仅 `README.md` 与各子目录 `.gitkeep` 入库，确保新克隆即可见目录结构。

## 归档判断规则 / What counts as redundant

**可删除**：`_scratch/` 内任何内容、git-ignored 的抓取转储、一次性 patch 脚本。
**不可删除**：`data/`、`reports/`、`runs/` 中的研究数据与结果——它们不可由代码重建，
或重建成本极高，不属于"多余文件"。`docs/` 中的预注册与复盘是科研记录，同样保留。

新增临时文件时放入 `_scratch/` 对应子目录；若产物需要转正为交付物，
移到对应顶层目录（数据 → `data/`，报告 → `reports/`，脚本 → `scripts/`）再显式提交。
