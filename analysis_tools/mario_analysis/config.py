"""Configuration loading: packaged defaults <- user YAML <- programmatic overrides."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).with_name("default_config.yaml")


def _merge(base: dict, over: dict | None) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    cfg = yaml.safe_load(DEFAULT_PATH.read_text())
    if path:
        cfg = _merge(cfg, yaml.safe_load(Path(path).read_text()))
    return _merge(cfg, overrides)
