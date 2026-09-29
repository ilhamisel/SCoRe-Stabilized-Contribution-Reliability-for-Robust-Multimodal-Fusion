"""Configuration loading and the frozen-configuration digest.

A configuration is a plain YAML file.  Its digest is a SHA-256 over a canonical
serialisation -- keys sorted, floats in repr form -- so that a configuration can
be quoted in a paper and checked later.  ``frozen_sha256`` inside the file is
excluded from its own digest.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Mapping

import yaml

#: Keys that describe the record rather than the computation, and so are not
#: part of the digest.
NON_FUNCTIONAL = ("frozen_sha256", "name", "note", "conventions", "components")


def load(path: str | Path) -> Dict[str, Any]:
    """Load a configuration, applying ``base.yaml`` defaults underneath it."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = cfg.pop("inherits", None)
    if parent:
        base = load(path.parent / parent)
        cfg = deep_merge(base, cfg)
    return cfg


def deep_merge(base: Mapping[str, Any], over: Mapping[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def canonical(cfg: Mapping[str, Any]) -> str:
    """Canonical serialisation used for the digest."""
    stripped = {k: v for k, v in cfg.items() if k not in NON_FUNCTIONAL}
    return json.dumps(stripped, sort_keys=True, separators=(",", ":"),
                      default=repr)


def digest(cfg: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical(cfg).encode("utf-8")).hexdigest()


def verify(path: str | Path) -> bool:
    """Check a configuration against the digest recorded inside it."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    recorded = raw.get("frozen_sha256")
    actual = digest(raw)
    if recorded is None:
        print(f"{Path(path).name}: no frozen_sha256 recorded")
        print(f"  digest is {actual}")
        return True
    ok = recorded == actual
    print(f"{Path(path).name}: {'MATCH' if ok else 'MISMATCH'}")
    print(f"  recorded {recorded}")
    print(f"  actual   {actual}")
    return ok
