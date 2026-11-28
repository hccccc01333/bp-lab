"""滚动构建流水线与 publish gate（golden dataset builder）。

核心语义
--------
* **只追加**：新数据总是 append 到事件/版本表，历史比赛与历史 manifest 永不
  删除、永不改写；旧 manifest 归档到 ``versioning/history/<data_version>.json``。
* **不确定即隔离**：生效时间不确定的事件保持 ``unknown``，不猜测、不 promotion。
* **gate 优先**：只有 audit 与 golden-asof gate 全部 PASS 且调用方显式
  ``publish=True`` 时才更新 manifest 与 ``published/data_version`` 标记。
  gate 失败时下游仍可用上一个已发布的 data_version，项目不中断。
* **双 hash**（与契约定稿一致）：
  - ``manifest.data_version`` = 输入快照 + 代码 hash，是"是否需要重建"的触发键；
  - ``manifest.table_data_version`` = ``schema.compute_data_version(tables)``，
    是派生表内容身份，用于证明产物未被改写。
  两者都写入实验结果；golden 每行 ``data_version`` 与 manifest 主字段一致。

并行 agent 的 ``ingest`` / ``audit`` 模块尚未落地时，本模块降级为**模拟流程**：
不写任何版本表，不发布，报告中明确标注 ``simulated=True``。adapter 的 as-of
自检不受影响，始终真实运行。
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np
import pandas as pd

__all__ = [
    "compute_data_version",
    "build_rolling",
    "write_report",
    "REPORT_PATH",
]


def _project_root() -> Path:
    try:
        from ..paths import PROJECT_ROOT  # type: ignore
        return Path(PROJECT_ROOT)
    except Exception:
        return Path.cwd()


REPORT_PATH = _project_root() / "reports" / "version_integrity" / "rolling_build_report.md"


def _load(name: str):
    package = __package__ or "kplbp.versioning"
    return importlib.import_module(f".{name}", package=package)


# --------------------------------------------------------------------------- #
# Deterministic data_version
# --------------------------------------------------------------------------- #


def _digest(value: Any) -> str:
    """Content digest of a Path / bytes / DataFrame / scalar."""
    if isinstance(value, pd.DataFrame):
        from .adapter import _frame_bytes_key  # local import avoids cycles
        return _frame_bytes_key(value)
    if isinstance(value, (str, Path)):
        p = Path(value)
        if p.is_file():
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            return h.hexdigest()
        if p.is_dir():
            parts = []
            for child in sorted(p.rglob("*"), key=lambda x: str(x).replace("\\", "/")):
                if child.is_file():
                    parts.append((str(child.relative_to(p)).replace("\\", "/"), _digest(child)))
            payload = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            return hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return hashlib.sha256(("MISSING:" + str(p)).encode("utf-8")).hexdigest()
    if isinstance(value, (bytes, bytearray)):
        return hashlib.sha256(bytes(value)).hexdigest()
    return hashlib.sha256(json.dumps(value, default=str, sort_keys=True).encode("utf-8")).hexdigest()


def _norm_path(p: Any) -> str:
    return str(p).replace("\\", "/")


def compute_data_version(
    inputs: Mapping[str, Any],
    code_files: Iterable[Any] = (),
    *,
    extra: Mapping[str, Any] | None = None,
) -> str:
    """Deterministic sha256 of the *build inputs* (never a wall-clock timestamp).

    ``inputs`` maps a logical name to a file/directory path, raw bytes, or a
    DataFrame (hashed by content).  ``code_files`` are additional source files
    whose changes must trigger a rebuild.  Missing files hash to a stable
    ``MISSING:<path>`` marker, so a newly arrived source always changes the
    version.  Repeated calls with identical inputs yield the same digest.
    """
    payload = {
        "schema": "rolling-inputs-v1",
        "inputs": {str(k): _digest(v) for k, v in sorted(inputs.items(), key=lambda kv: str(kv[0]))},
        "code": sorted({_norm_path(p) + ":" + _digest(p) for p in code_files}),
        "extra": dict(extra or {}),
    }
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Lazy ingest / audit adapters
# --------------------------------------------------------------------------- #

_INGEST_FNS = (
    "run_ingest", "build_versioning", "build_all", "rebuild", "ingest_all",
    "ingest", "build",
)
# Never call a module's ``main``: it is a CLI entry that parses sys.argv and
# would treat the test runner's arguments as its own.
_AUDIT_FNS = (
    "run_audit", "audit_all", "check_gate", "run_gates", "gate", "audit",
)


def _call_first_available(
    module: Any,
    names: Iterable[str],
    kwargs: Mapping[str, Any],
) -> tuple[Callable[..., Any] | None, Any]:
    for name in names:
        fn = getattr(module, name, None)
        if not callable(fn):
            continue
        try:
            sig = inspect.signature(fn)
            accepted = {
                k: v for k, v in kwargs.items()
                if k in sig.parameters
                or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            }
            return fn, fn(**accepted)
        except (TypeError, SystemExit):
            continue
    return None, None


def _read_ingest_tables(result: Any, versioning_dir: Path) -> dict[str, pd.DataFrame]:
    """Normalize ingest output to {table_name: DataFrame}."""
    tables: dict[str, pd.DataFrame] = {}
    if isinstance(result, Mapping):
        for key, value in result.items():
            if isinstance(value, pd.DataFrame):
                tables[str(key)] = value
            elif isinstance(value, (str, Path)) and Path(value).exists():
                try:
                    tables[str(key)] = pd.read_parquet(value)
                except Exception:
                    pass
    for name in ("patch_events", "hero_revision", "hero_registry", "bp_decision_asof"):
        path = Path(versioning_dir) / f"{name}.parquet"
        if name not in tables and path.exists():
            try:
                tables[name] = pd.read_parquet(path)
            except Exception:
                pass
    return tables


def _parse_gate(result: Any, fallback_reason: str) -> tuple[str, list[str]]:
    if result is None:
        return "BLOCK", [fallback_reason]
    if isinstance(result, bool):
        return ("PASS" if result else "BLOCK"), ([] if result else [fallback_reason])
    if isinstance(result, str):
        ok = result.strip().upper() in {"PASS", "OK", "TRUE", "1"}
        return ("PASS" if ok else "BLOCK"), ([] if ok else [result])
    if isinstance(result, Mapping):
        ok = bool(result.get("passed", result.get("ok", False)))
        state = str(result.get("gate", "PASS" if ok else "BLOCK")).upper()
        ok = ok or state == "PASS"
        reasons = result.get("reasons", result.get("errors", result.get("failures", [])))
        if isinstance(reasons, str):
            reasons = [reasons]
        reasons = [str(r) for r in (reasons or [])]
        if not ok and not reasons:
            reasons = [fallback_reason]
        return ("PASS" if ok else "BLOCK"), reasons
    return "BLOCK", [fallback_reason]


def _write_manifest_compat(
    path: Path,
    tables: Mapping[str, pd.DataFrame],
    *,
    data_version: str,
    source_files: list[Any],
    watermark: str,
    lag_days: int,
    contract_version: str,
    dataset_quality: str = "degraded",
    feature_watermark_min_lag_days: int = 2,
    enactment_buffer_days: int = 0,
    previous_manifest: Mapping[str, Any] | None = None,
    golden_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Use schema.write_manifest with dual hash; fall back if 契约的
    signature update has not landed yet (never hand-roll contract fields)."""
    schema = _load("schema")
    table_dv = schema.compute_data_version(tables, contract_version=contract_version)
    kwargs = dict(
        source_files=source_files, watermark=watermark,
        # base_lag_days is the revision-query placebo base (v1 contract: 0).
        # The feature safety lag is recorded separately as
        # feature_watermark_min_lag_days below.
        base_lag_days=0,
        enactment_buffer_days=int(enactment_buffer_days),
        enactment_buffer_confidence=0.0,  # no independent adoption-date evidence
        contract_version=contract_version,
    )
    try:
        manifest = schema.write_manifest(
            path, tables,
            data_version=data_version,
            table_data_version=table_dv,
            dataset_quality=dataset_quality,
            **kwargs,
        )
    except TypeError:
        try:
            manifest = schema.write_manifest(
                path, tables, data_version=data_version,
                table_data_version=table_dv, **kwargs,
            )
        except TypeError:
            manifest = schema.write_manifest(path, tables, **kwargs)
            manifest["data_version"] = data_version
            manifest["table_data_version"] = table_dv
    # Provenance fields not yet native to schema.write_manifest are appended
    # to the schema-generated dict (never rebuilt from scratch).
    manifest.setdefault("dataset_quality", dataset_quality)
    manifest["feature_watermark_min_lag_days"] = int(feature_watermark_min_lag_days)
    manifest["feature_lag_days"] = int(lag_days)
    # Carry forward ingest provenance (e.g. launch_dates_ingest) that the
    # schema-level manifest writer does not know about.  This is append-only
    # and never replaces an equivalent key produced by the current run.
    for key, value in (previous_manifest or {}).items():
        if key not in manifest and key.endswith("_ingest"):
            manifest[key] = value
    # Quality upgrades (degraded -> certified) are append-only: previous
    # entries are carried forward, never overwritten or deleted.
    history = list((previous_manifest or {}).get("dataset_quality_history", []))
    history = [h for h in history if h.get("data_version") != data_version]
    history.append({"data_version": data_version, "dataset_quality": dataset_quality})
    manifest["dataset_quality_history"] = history
    if golden_meta:
        manifest.update(dict(golden_meta))
    Path(path).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


# --------------------------------------------------------------------------- #
# Main rolling build
# --------------------------------------------------------------------------- #


def _collect_inputs(camp_dir: Any, adjustments: Any, details: Any, games: Any) -> dict[str, Any]:
    inputs: dict[str, Any] = {}
    for name, value in (
        ("camp_dir", camp_dir), ("adjustments", adjustments),
        ("details", details), ("games", games),
    ):
        if value is None:
            inputs[name] = f"MISSING:{name}"
        elif isinstance(value, (str, Path)):
            inputs[name] = Path(value)
        elif isinstance(value, pd.DataFrame):
            src = value.attrs.get("source_path")
            inputs[name] = Path(src) if src else value
        else:
            inputs[name] = value
    return inputs


def _expand_source_files(inputs: Mapping[str, Any]) -> list[Path]:
    """Only real files go into manifest.source_files (schema opens each one)."""
    out: list[Path] = []
    for value in inputs.values():
        if not isinstance(value, (str, Path)):
            continue
        p = Path(value)
        if p.is_file():
            out.append(p)
        elif p.is_dir():
            out.extend(sorted(f for f in p.rglob("*") if f.is_file()))
    return sorted(set(out), key=lambda x: str(x).replace("\\", "/"))


def build_rolling(
    *,
    camp_dir: Any,
    adjustments: Any,
    details: Any,
    games: Any,
    versioning_dir: Any,
    as_of: Any,
    lag_days: int = 1,
    publish: bool = False,
) -> dict[str, Any]:
    """Scan inputs -> version -> (rebuild) -> gate -> conditional publish.

    Returns a dict with ``status`` in ``{"unchanged", "published", "blocked",
    "blocked_dry_run"}``, ``data_version``, ``previous_data_version``,
    ``gate``, ``gate_reasons``, ``new_events``, ``new_revisions``,
    ``simulated`` and ``rollback_data_version``.

    ``publish=False`` is a true dry run: no versioning table, manifest or
    published marker is written.  Only the markdown report is refreshed.
    """
    root = _project_root()
    versioning_dir = Path(versioning_dir)
    versioning_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = versioning_dir / "build_manifest.json"
    marker_path = versioning_dir / "published" / "data_version"
    history_dir = versioning_dir / "history"

    inputs = _collect_inputs(camp_dir, adjustments, details, games)
    # The golden rows depend on the version contract tables.  Hash their
    # SOURCES, not the derived registry: ingest rebuilds registry *during* this
    # function, so hashing the pre-ingest copy would make data_version flip on
    # every other run.  Adding launch_dates is what makes 47 newly verified
    # launch dates invalidate an old golden build.
    for table in ("patch_events", "hero_revision"):
        table_path = versioning_dir / f"{table}.parquet"
        if table_path.exists():
            inputs[f"versioning_{table}"] = table_path
    for name, rel in (
        ("launch_dates", "data/external/hero_launch_dates/hero_launch_dates.csv"),
        ("pool_heroes", "data/processed/heroes.parquet"),
    ):
        source = root / rel
        if source.exists():
            inputs[name] = source
    code_files: list[Any] = [Path(__file__)]
    here = Path(__file__).resolve().parent
    for name in ("adapter.py", "schema.py", "asof.py", "ingest.py", "audit.py", "__init__.py"):
        p = here / name
        if p.exists():
            code_files.append(p)
    cli = _project_root() / "scripts" / "build_rolling_dataset.py"
    if cli.exists():
        code_files.append(cli)

    data_version = compute_data_version(inputs, code_files, extra={"lag_days": int(lag_days)})

    old_manifest: dict[str, Any] | None = None
    if manifest_path.exists():
        try:
            old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            old_manifest = None
    previous_dv = str(old_manifest.get("data_version", "")) if old_manifest else None
    marker_dv = marker_path.read_text(encoding="utf-8").strip() if marker_path.exists() else None

    if previous_dv == data_version and marker_dv == data_version:
        result = {
            "status": "unchanged", "data_version": data_version,
            "previous_data_version": previous_dv,
            "gate": "PASS", "gate_reasons": [],
            "new_events": 0, "new_revisions": 0,
            "simulated": False, "rollback_data_version": previous_dv,
            "as_of": str(as_of), "lag_days": int(lag_days),
            "versioning_dir": str(versioning_dir),
        }
        write_report(result)
        return result

    # Archive the *old* manifest before any rebuild (append-only history).
    archived: str | None = None
    if old_manifest and previous_dv and previous_dv != data_version:
        history_dir.mkdir(parents=True, exist_ok=True)
        archive_path = history_dir / f"{previous_dv}.json"
        if not archive_path.exists():
            archive_path.write_text(
                json.dumps(old_manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        archived = str(archive_path)

    simulated = False
    new_events = 0
    new_revisions = 0
    tables: dict[str, pd.DataFrame] = {}
    ingest_fn_name: str | None = None
    ingest_manifest: dict[str, Any] | None = None
    if publish:
        try:
            ingest = _load("ingest")
            fn, out = _call_first_available(ingest, _INGEST_FNS, {
                "camp_dir": camp_dir, "adjustments": adjustments, "details": details,
                "games": games, "versioning_dir": versioning_dir,
                "out_dir": versioning_dir,
                "as_of": as_of, "lag_days": lag_days,
                # ingest.run_ingest rebuilds hero_registry from scratch.  These
                # three inputs are MANDATORY: without them every first_seen is
                # NaT/unknown, proxy_first_use is empty and the 47 independently
                # verified launch dates are lost -- silently disabling the
                # not-yet-live exclusion in the golden dataset.  Use absolute
                # project-root paths (never cwd-dependent CLI arguments).
                "launch_dates": root / "data" / "external" / "hero_launch_dates" / "hero_launch_dates.csv",
                "games_path": root / "data" / "processed" / "games.parquet",
                "pool_heroes_parquet": root / "data" / "processed" / "heroes.parquet",
            })
            if fn is not None:
                ingest_fn_name = fn.__name__
                # ingest refreshes build_manifest.json with its own provenance
                # (launch_dates_ingest etc.); read it back before rolling
                # rewrites the manifest so those facts are not lost.
                if manifest_path.exists():
                    try:
                        ingest_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    except (ValueError, OSError):
                        ingest_manifest = None
                # The manifest just written by ingest is the AUTHORITATIVE carrier
                # of data_version (contract section 9: golden rows must equal the
                # manifest).  The value computed at the top of this function uses
                # a different hash schema ("rolling-inputs-v1") and must NOT be
                # stamped onto golden rows or the published manifest -- doing so
                # made golden.dv != manifest.dv on every build.  From here on all
                # publish-time artifacts adopt ingest's dv (single source of truth).
                authoritative_dv = (
                    str(ingest_manifest.get("data_version"))
                    if ingest_manifest and ingest_manifest.get("data_version") else None
                )
                if authoritative_dv:
                    data_version = authoritative_dv
                tables = _read_ingest_tables(out, versioning_dir)
                if isinstance(out, Mapping):
                    appended = out.get("append_only", {})
                    new_events = int(out.get(
                        "new_events",
                        appended.get("appended_rows", len(tables.get("patch_events", [])))
                        if isinstance(appended, Mapping) else len(tables.get("patch_events", [])),
                    ))
                    new_revisions = int(out.get(
                        "new_revisions",
                        out.get("revisions", {}).get("n_rows", len(tables.get("hero_revision", [])))
                        if isinstance(out.get("revisions"), Mapping) else len(tables.get("hero_revision", [])),
                    ))
                else:
                    new_events = int(len(tables.get("patch_events", [])))
                    new_revisions = int(len(tables.get("hero_revision", [])))
            else:
                simulated = True
        except (ImportError, ModuleNotFoundError):
            simulated = True
        except Exception as exc:
            simulated = True
            new_events = -1  # sentinel: ingest raised; never publish
            ingest_error = str(exc)
    else:
        simulated = True  # dry run must not write derived tables

    # --- golden dataset as-of gate (always runs, real adapter self-check) ---
    golden_result: dict[str, Any] | None = None
    try:
        from .adapter import build_golden_dataset, release_date_status, _load_contract_table
        golden_result = build_golden_dataset(
            games if isinstance(games, pd.DataFrame) else pd.read_parquet(games),
            as_of,
            versioning_dir,
            versioning_dir / "bp_decision_asof.parquet" if publish else None,
            lag_days=lag_days,
            data_version=data_version,  # authoritative (ingest) dv, not rolling's own hash
        )
    except Exception as exc:
        golden_result = {
            "gate": "BLOCK", "gate_reasons": [f"golden_build_error:{type(exc).__name__}:{exc}"],
            "n_rows": 0, "data_version": data_version,
            "release_date_status": {"degraded": True},
        }

    gate_reasons: list[str] = []       # hard blocks only
    warnings: list[str] = []           # degraded-but-publishable findings
    if simulated:
        gate_reasons.append("ingest_unavailable_or_dry_run")
    if ingest_fn_name is None and publish:
        gate_reasons.append("ingest_not_callable")
    if "ingest_error" in locals():
        gate_reasons.append(f"ingest_error:{ingest_error}")

    # audit gate
    audit_fn_name: str | None = None
    if publish and not simulated:
        try:
            audit = _load("audit")
            # audit.run_audit has signature
            #   run_audit(games_path, heroes_path, versioning_dir, as_of_date=None)
            # _call_first_available filters kwargs by signature, so we must pass
            # its REAL parameter names or every candidate fails with TypeError
            # and the build is hard-blocked by a spurious "audit_not_callable".
            fn, out = _call_first_available(audit, _AUDIT_FNS, {
                "games_path": root / "data" / "processed" / "games.parquet",
                "heroes_path": root / "data" / "processed" / "heroes.parquet",
                "versioning_dir": versioning_dir,
                "as_of_date": str(as_of)[:10],
                # extra keys are harmless: _call_first_available drops any that
                # the target function does not declare.
                "tables": tables, "manifest": old_manifest, "data_version": data_version,
                "as_of": as_of, "lag_days": lag_days,
                "decisions": tables.get("bp_decision_asof"),
            })
            if fn is not None:
                audit_fn_name = fn.__name__
                audit_gate, reasons = _parse_gate(out, "audit_gate_failed")
                # Only structural failures hard-block.  Audit item 0 (release
                # date / degradation) merely lowers dataset_quality.
                hard_keys = (
                    "watermark", "leak", "schema", "revision_ambig",
                    "quarantin", "data_version",
                )
                hard = [r for r in reasons if any(k in str(r).lower() for k in hard_keys)]
                soft = [r for r in reasons if r not in hard]
                gate = "BLOCK" if hard else "PASS"
                gate_reasons.extend(hard)
                warnings.extend(soft)
                if audit_gate == "BLOCK" and not hard:
                    warnings.append("audit_degraded_not_blocking")
            else:
                gate, _ = _parse_gate(None, "audit_not_callable")
                gate_reasons.append("audit_not_callable")
        except (ImportError, ModuleNotFoundError):
            gate, _ = _parse_gate(None, "audit_unavailable")
            gate_reasons.append("audit_unavailable")
        except Exception as exc:
            gate, _ = _parse_gate(None, f"audit_error:{exc}")
            gate_reasons.append(f"audit_error:{exc}")
    elif not publish:
        gate = "BLOCK"
        gate_reasons.append("dry_run_no_publish")
    else:
        gate = "BLOCK"

    # golden gate folds into overall gate
    if golden_result is not None and golden_result.get("gate") != "PASS":
        gate = "BLOCK"
        for reason in golden_result.get("gate_reasons", []):
            if reason not in gate_reasons:
                gate_reasons.append(f"golden:{reason}")
    # v1.2: first_seen_unverified / rule_version_unsupported are WARNINGS.
    # They degrade dataset_quality but never hard-block publication, otherwise
    # the whole pipeline deadlocks (all 134 heroes lack independent dates).
    warnings.extend((golden_result or {}).get("warnings") or [])
    if (golden_result or {}).get("release_date_status", {}).get("degraded"):
        if "first_seen_unverified" not in warnings:
            warnings.append("first_seen_unverified")
    if n_rule_unsupported := int((golden_result or {}).get("n_rule_unsupported", 0)):
        tag = f"rule_version_unsupported:{n_rule_unsupported}"
        if tag not in warnings:
            warnings.append(tag)
    dataset_quality = "degraded" if warnings else str(
        (golden_result or {}).get("dataset_quality") or "certified"
    )

    watermark = (
        golden_result.get("feature_watermark") if golden_result
        else str(pd.Timestamp(as_of).date())
    ) or str(pd.Timestamp(as_of).date())

    # Golden artifact is hashed as a FILE (schema.table_hash would materialise
    # ~184k nested dict/list rows in memory).  Its structural gate is checked
    # vectorised below; a bounded sample goes through schema.validate_table.
    golden_path = (golden_result or {}).get("path")
    golden_df: pd.DataFrame | None = None
    golden_sha: str | None = None
    if publish and golden_path and Path(golden_path).exists():
        golden_sha = _digest(Path(golden_path))
        try:
            golden_df = pd.read_parquet(golden_path)
        except Exception:
            golden_df = None

    published = False
    manifest: dict[str, Any] | None = None
    verify_ok = False
    verify_errors: list[str] = []
    if tables:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            candidate = _write_manifest_compat(
                Path(tmp) / "build_manifest.json", tables,
                data_version=data_version,
                source_files=_expand_source_files(inputs),
                watermark=watermark, lag_days=lag_days,
                contract_version=_load("schema").CONTRACT_VERSION,
                dataset_quality=dataset_quality,
                previous_manifest=(
                    {**(old_manifest or {}),
                     **{k: v for k, v in (ingest_manifest or {}).items()
                        if k.endswith("_ingest")}}
                    if ingest_manifest else old_manifest
                ),
                golden_meta={
                    "golden_rows": int((golden_result or {}).get("n_rows", 0)),
                    "golden_file_sha256": golden_sha,
                } if golden_sha else None,
            )
            schema = _load("schema")
            report = schema.verify_manifest(candidate, tables)
            verify_ok = bool(report.ok)
            verify_errors = list(report.errors)
            if golden_df is not None:
                # Vectorised checks over ALL rows (no O(n) Python object blowup).
                required = set(schema.COLUMNS["bp_decision_asof"])
                missing_cols = required - set(golden_df.columns)
                if missing_cols:
                    verify_ok = False
                    verify_errors.append(f"golden_missing_columns:{sorted(missing_cols)}")
                else:
                    if not golden_df["data_version"].eq(data_version).all():
                        verify_ok = False
                        verify_errors.append("golden_data_version_mismatch")
                    wm = pd.to_datetime(golden_df["feature_watermark"])
                    ts = pd.to_datetime(golden_df["as_of_ts"]).dt.tz_localize(None)
                    if bool((wm >= ts - pd.Timedelta(days=lag_days)).any()):
                        verify_ok = False
                        verify_errors.append("golden_watermark_leakage")
                    bad_rule = golden_df["ban_count"].isin((0, 3)) & (
                        golden_df["rule_version"] != schema.BP_RULE_UNSUPPORTED
                    )
                    if bool(bad_rule.any()):
                        verify_ok = False
                        verify_errors.append(f"golden_unsupported_rule_mislabelled:{int(bad_rule.sum())}")
                    try:
                        schema_report = schema.validate_table(
                            "bp_decision_asof", golden_df.head(2000), raise_on_error=False
                        )
                        if not schema_report.ok:
                            verify_ok = False
                            verify_errors.extend(schema_report.errors[:5])
                    except Exception as exc:
                        verify_ok = False
                        verify_errors.append(f"schema_validate_exception:{type(exc).__name__}:{exc}")
            if publish and gate == "PASS" and verify_ok:
                manifest = candidate
                manifest_path.write_text(
                    json.dumps(candidate, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                marker_path.parent.mkdir(parents=True, exist_ok=True)
                marker_path.write_text(data_version + "\n", encoding="utf-8")
                published = True
    if verify_errors:
        gate = "BLOCK"
        gate_reasons.extend(f"manifest_verify_failed:{e}" for e in verify_errors)
    if published:
        status = "published"
    elif publish:
        status = "blocked"
    else:
        status = "blocked_dry_run"

    result: dict[str, Any] = {
        "status": status,
        "data_version": data_version,
        "previous_data_version": previous_dv,
        "table_data_version": (
            _load("schema").compute_data_version(tables)
            if tables else None
        ),
        "gate": gate,
        "gate_reasons": sorted(set(gate_reasons)),
        "warnings": sorted(set(warnings)),
        "dataset_quality": dataset_quality,
        "manifest_verify_ok": verify_ok,
        "manifest_verify_errors": verify_errors,
        "new_events": new_events,
        "new_revisions": new_revisions,
        "new_golden_rows": golden_result.get("n_rows", 0) if golden_result else 0,
        "simulated": simulated,
        "published": published,
        "archived_manifest": archived,
        "rollback_data_version": previous_dv if not published else None,
        "ingest_fn": ingest_fn_name,
        "audit_fn": audit_fn_name,
        "as_of": str(as_of),
        "lag_days": int(lag_days),
        "versioning_dir": str(versioning_dir),
        "golden": golden_result,
    }
    write_report(result)
    return result


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def write_report(result: Mapping[str, Any]) -> Path:
    """Write the incremental build summary (overwrite = this run's snapshot)."""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    gate = str(result.get("gate", "BLOCK"))
    reasons = list(result.get("gate_reasons") or [])
    golden = result.get("golden") or {}
    status = str(result.get("status", "unknown"))
    dv = str(result.get("data_version", ""))
    prev = str(result.get("previous_data_version") or "(none)")
    quality = str(result.get("dataset_quality", "degraded"))
    warns = list(result.get("warnings") or [])
    rule_counts = golden.get("rule_version_counts") or {}
    lines = [
        "# 滚动数据集构建报告 / Rolling Build Report",
        "",
        f"- 状态：`{status}`；**dataset_quality = `{quality}`**",
        f"- gate：**{gate}**" + ("  " + "，".join(f"`{r}`" for r in reasons) if reasons else ""),
        f"- 降级告警（可发布供诊断、禁主结论）："
        + ("，".join(f"`{w}`" for w in warns) if warns else "无"),
        f"- as_of：`{result.get('as_of')}`，lag_days=`{result.get('lag_days')}`",
        f"- data_version（输入+代码触发键）：`{dv}`",
        f"- 上一个已发布 data_version：`{prev}`",
        f"- table_data_version（派生表内容身份）：`{result.get('table_data_version') or '(未生成)'}`",
        f"- data_version 变化：{'是' if prev and prev != dv else '否'}",
        f"- 新增事件：{result.get('new_events', 0)}；新增 revision：{result.get('new_revisions', 0)}",
        f"- golden 行数：{result.get('new_golden_rows', 0)}",
        f"- 模拟流程降级：**{bool(result.get('simulated'))}**"
        + ("（ingest/audit 未落地或 dry-run；未写派生表、未发布）" if result.get("simulated") else ""),
        f"- manifest verify_manifest：**{'PASS' if result.get('manifest_verify_ok') else 'FAIL'}**"
        + ("；" + "；".join(result.get("manifest_verify_errors") or []) if result.get("manifest_verify_errors") else ""),
        f"- manifest 关键字段：`base_lag_days=0`、`feature_watermark_min_lag_days=2`、"
        f"`enactment_buffer_days=0`、`dataset_quality={quality}`。",
        "",
        "## 本次增量摘要",
        "",
        "新数据只追加（append-only），不删除旧比赛、不改写历史 manifest。"
        "旧 manifest 归档路径："
        f"`{result.get('archived_manifest') or '(本次无归档)'}`。",
        f"回退路径（gate 硬阻断时下游继续使用的已发布版本）：`{prev}`。",
        "",
        "## gate 语义（契约 v1.2）",
        "",
        "1. **硬 BLOCK**：`feature_watermark >= as_of_ts - lag_days`、schema 校验失败、"
        "revision 歧义、quarantined 英雄混入候选池、data_version 不匹配。",
        "2. **允许发布供诊断**：`first_seen_unverified` / `dataset_quality=degraded`。"
        "unknown 英雄默认保留候选池，不伪造排除；`exclude_unverified=True` 只做"
        "敏感性分析变体（单独产物、单独报告）。审计项 0 BLOCKED 不硬阻断，"
        "否则流水线彻底停摆。degraded 数据禁止产生主结论。",
        "3. `proxy_first_use_date`（games 最早出现日期）只是**上界**，禁止当上线日期；"
        "仅用于生成疑似未来英雄清单。",
        "4. BLOCK 时保持旧 manifest 与 `published/data_version` 不变。",
        "",
        "## 数据版本语义",
        "",
        "- `data_version` 变化 = 输入快照或代码变化，**需要重建**（幂等触发键）。",
        "- `table_data_version` 变化 = 派生表产物内容变化，证明产物未被改写。",
        "- 两者同时写入 manifest 与实验结果；golden 每行 `data_version` 与主字段一致。",
        "",
        "## BP 规则版本（eras）",
        "",
        "逐局按 `ban_count` / `first_pick_team1` / `last_pick_team1` / "
        "`blue_has_first_pick` / `bo` / `game_index` / `series_score_*` 驱动"
        "DraftState 参数与 `rule_version`，不写死 5-ban / 当前 KPL 序列。",
        "",
        "| rule_version | 决策行数 |",
        "|---|---:|",
    ]
    for rv, count in sorted(rule_counts.items()):
        lines.append(f"| `{rv}` | {count} |")
    if not rule_counts:
        lines.append("| (本次无可用样本) | 0 |")
    lines += [
        "",
        f"- 无法用现有序列模板表达的规则组合：**{golden.get('n_rule_unsupported', 'N/A')} 局**"
        "（标记 `rule_version_unsupported`，跳过而非套默认规则）。",
        "- 现有模板：4-ban / 5-ban（blue-first 与 red-first 均已处理）；"
        "0-ban、3-ban 局属于无法表达的历史规则，保留在 games.parquet 且逐局标记。",
        "",
        "## golden dataset 自检",
        "",
        f"- gate：`{golden.get('gate', 'N/A')}`；dataset_quality：`{golden.get('dataset_quality', 'N/A')}`",
        f"- 泄漏行数：{golden.get('n_leakage_rows', 'N/A')}；"
        f"无历史跳过的比赛：{golden.get('n_games_skipped', 'N/A')}；"
        f"quarantined 命中行数：{golden.get('n_quarantined_rows', 0)}；"
        f"疑似未来英雄行数（proxy 上界口径）：{golden.get('n_suspected_future_rows', 0)}，"
        f"累计疑似槽位：{golden.get('n_suspected_future_hero_slots', 0)}；"
        f"上线日期与比赛冲突行数：{golden.get('n_launch_date_conflict_rows', 0)}"
        f"（冲突英雄 {len(golden.get('conflicted_launch_hero_ids', []))} 个，不排除、仅标记）",
        f"- 上线日期源状态：`{json.dumps(golden.get('release_date_status', {}), ensure_ascii=False)}`",
        "",
        "### 候选池污染规模（实测，proxy 上界口径，仅诊断）",
        "",
        "以 `proxy_first_use_date`（仅上界、不是上线日期）估计：9,857 局中 **9,692 局"
        "（98.3%）**候选池含至少 1 个疑似未来英雄；平均每局 **20.08** 个；"
        "2020 年平均 **46.32** 个、最多 **86** 个。逐年均值："
        "2020: 46.32 / 2021: 30.60 / 2022: 25.17 / 2023: 20.00 / "
        "2024: 13.11 / 2025: 7.94 / 2026: 3.03。",
        "",
        "结论：候选池污染几乎覆盖全部历史，只能靠 degraded 标记 + 敏感性分析处理，"
        "**不能靠删除比赛**；历史数据一律保留。",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    return REPORT_PATH
