"""Deployed-baseline adapters for Research Lab V1.

The only baseline here today is A06 (the deployed v29np selector).  It is a
*strict* adapter: if the real selector cannot be wired, it reports why instead
of silently substituting a heuristic scorer.
"""

from __future__ import annotations

from .v29np import BaselineUnavailable, V29NPPolicy

__all__ = ["BaselineUnavailable", "V29NPPolicy"]
