"""Helpers for loading packaged JSON resources."""

from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from thesisev.paths import config_dir

#: Bound the number of distinct config roots kept in memory.  Switching
#: ``THESEISEV_HOME``/cwd repeatedly used to create an unbounded ``@cache``
#: entry per full path.
RESOURCE_CACHE_MAXSIZE = 16


@lru_cache(maxsize=RESOURCE_CACHE_MAXSIZE)
def _load_json_at_path(resource_path: Path) -> Any:
    """Parse and cache a JSON file, keyed by the full path passed in.

    The key is the active config directory joined with the filename. Because
    ``config_dir()`` resolves the project root at call time, a change to the
    active root yields a different key and re-reads the correct file rather than
    serving stale content from the cache.
    """

    with resource_path.open(encoding="utf-8") as file:
        return json.load(file)


def load_json_resource(filename: str) -> Any:
    """Load a JSON resource from the package config directory.

    The config directory is resolved lazily (not frozen at import) so the
    lookup follows the active project root at call time rather than the
    working directory captured during import.

    The parsed payload is cached to avoid re-reading the same bundled config on
    every evaluation, but a deep copy is returned each time: some consumers
    (e.g. ``normalize_format_spec_payload`` hands a dict payload back by
    reference) may mutate it, and those edits must never leak into the cache.
    """

    return copy.deepcopy(_load_json_at_path(config_dir() / filename))


def clear_resource_caches() -> None:
    """Drop cached JSON payloads and invalidate derived analyzer lexicons.

    Call this after changing ``THESEISEV_HOME`` or editing a bundled config so
    subsequent loads re-read from disk.  The analyzer import is local to avoid
    a circular dependency (``analyzers`` imports this module at import time).
    """

    _load_json_at_path.cache_clear()
    from thesisev import analyzers

    analyzers.refresh_lexicons()
