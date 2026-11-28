"""Unified benchmark harness for KPL Ban/Pick research.

The harness is deliberately read-only with respect to the rest of the project:
it consumes the existing environments / assets and writes only to
``reports/bench/``.  Sub-modules:

* ``tasks``      - time-split task construction, as-of / leakage discipline;
* ``algorithms`` - extensible registry of legal-action scorers;
* ``metrics``    - agreement, likelihood, calibration, latency metrics;
* ``stats``      - clustered bootstrap / sign test / Wilson intervals;
* ``runner``     - CLI entry point used by ``scripts/bench_smoke.py``.

Everything here is a *measuring instrument*, not a scientific claim.  In
particular the smoke test only proves that the pipeline runs on CPU.
"""

from __future__ import annotations

PROTOCOL_VERSION = "kplbp-bench/0.1.0"

__all__ = ["PROTOCOL_VERSION"]
