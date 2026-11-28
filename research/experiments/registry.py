"""Registration of the six V1 experiment configurations.

The registry is deliberately dumb: it loads YAML, checks that the schema keys
exist, normalises types and resolves aliases.  Scientific validation belongs in
:mod:`research.experiments.preflight`, so a deliberately broken config can still
be loaded and then rejected by preflight (with an ``invalid`` verdict recorded)
instead of crashing at import time.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Iterator, Mapping

import yaml

#: Keys every experiment config must declare.  The runner validates them again.
REQUIRED_KEYS: tuple[str, ...] = (
    "experiment_id",
    "task",
    "algorithm",
    "dataset_version",
    "split_version",
    "ruleset",
    "validity",
    "candidate_policy",
    "seed",
    "primary_metric",
    "baseline",
    "max_train_tasks",
    "hyperparams",
)

CONFIG_DIR: Path = Path(__file__).resolve().parent / "configs"

#: Short experiment key -> (experiment id, algorithm slug).
EXPERIMENTS: dict[str, tuple[str, str]] = {
    "A01": ("BP-A-REC-001", "frequency"),
    "A02": ("BP-A-REC-002", "lightgbm"),
    "A03": ("BP-A-REC-003", "hero_embedding_linear"),
    "A04": ("BP-A-REC-004", "two_tower"),
    "A05": ("BP-A-REC-005", "transformer"),
    "A06": ("BP-A-REC-006", "v29np"),
}

ALGORITHM_TO_KEY: dict[str, str] = {algo: key for key, (_eid, algo) in EXPERIMENTS.items()}
ID_TO_KEY: dict[str, str] = {eid: key for key, (eid, _algo) in EXPERIMENTS.items()}


def normalize_config(data: Mapping[str, Any], *, source: str = "<memory>") -> dict[str, Any]:
    """Return a resolved config copy; raise ``ValueError`` on a missing key.

    ``experiment_key`` (A01..A06) is derived metadata, not a required schema key.
    Keeping it inside the resolved config means archived ``config.yaml`` files are
    self-describing and the runner never has to guess which arm it is executing.
    """
    if not isinstance(data, Mapping):
        raise ValueError(f"{source}: experiment config must be a mapping")
    missing = [key for key in REQUIRED_KEYS if key not in data]
    if missing:
        raise ValueError(f"{source}: missing required config keys: {', '.join(missing)}")

    cfg: dict[str, Any] = {key: deepcopy(data[key]) for key in REQUIRED_KEYS}
    try:
        cfg["seed"] = int(cfg["seed"])
        cfg["max_train_tasks"] = int(cfg["max_train_tasks"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source}: seed and max_train_tasks must be integers: {exc}") from exc
    if not isinstance(cfg["hyperparams"], dict):
        raise ValueError(f"{source}: hyperparams must be a mapping")

    key = ID_TO_KEY.get(str(cfg["experiment_id"]))
    if key is None:
        stem = Path(source).stem
        key = stem.split("_", 1)[0].upper() if stem else ""
    cfg["experiment_key"] = key if key in EXPERIMENTS else ""
    cfg["config_source"] = source
    return cfg


def short_key(value: str) -> str:
    """Normalise A01 / BP-A-REC-001 / A01_frequency / 'frequency' to a short key."""
    text = str(value).strip()
    upper = text.upper()
    if upper in EXPERIMENTS:
        return upper
    if upper in ID_TO_KEY:
        return ID_TO_KEY[upper]
    stem = upper.split("_", 1)[0]
    if stem in EXPERIMENTS:
        return stem
    return ALGORITHM_TO_KEY.get(text.strip().lower(), "")


class ExperimentRegistry:
    """Loads and resolves all experiment configs under ``configs/``."""

    def __init__(self, config_dir: str | Path | None = None) -> None:
        self.config_dir = Path(config_dir) if config_dir is not None else CONFIG_DIR
        self._configs: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.config_dir.is_dir():
            raise FileNotFoundError(f"experiment config directory not found: {self.config_dir}")
        for path in sorted(self.config_dir.glob("*.yaml")):
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            cfg = normalize_config(data, source=str(path))
            key = cfg["experiment_key"] or path.stem.split("_", 1)[0].upper()
            if key in self._configs:
                raise ValueError(f"duplicate experiment key {key}: {path}")
            self._configs[key] = cfg

    def get(self, key: str) -> dict[str, Any]:
        """Return a resolved config copy.  Accepts short id, record id or filename."""
        resolved = short_key(key)
        if resolved not in self._configs:
            raise KeyError(f"unknown experiment {key!r}; known: {', '.join(self.ids())}")
        return deepcopy(self._configs[resolved])

    def all(self) -> list[dict[str, Any]]:
        """All resolved configs, ordered by experiment id."""
        return [deepcopy(self._configs[k]) for k in sorted(self._configs)]

    def ids(self) -> list[str]:
        return sorted(self._configs)

    def __len__(self) -> int:
        return len(self._configs)

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._configs))

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and short_key(key) in self._configs
