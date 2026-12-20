"""YAML configuration loading.

Configs may inherit from another config with a top-level ``extends: <path>`` key
(path relative to the child file). Child values are deep-merged over the parent.
Command-line overrides use dotted keys, e.g. ``--set inference.num_steps=20``.
"""
from __future__ import annotations

import argparse
import copy
import os
from typing import Any, Dict, Iterable, Optional

import yaml


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str, overrides: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    path = os.path.abspath(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("extends", None)
    if parent:
        parent_path = os.path.join(os.path.dirname(path), parent)
        cfg = deep_merge(load_config(parent_path), cfg)
    for item in overrides or []:
        key, _, raw = item.partition("=")
        if not _:
            raise ValueError(f"override must look like a.b=value, got {item!r}")
        set_dotted(cfg, key.strip(), yaml.safe_load(raw))
    cfg.setdefault("_config_path", path)
    return cfg


def set_dotted(cfg: Dict[str, Any], key: str, value: Any) -> None:
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def get_dotted(cfg: Dict[str, Any], key: str, default: Any = None) -> Any:
    node: Any = cfg
    for p in key.split("."):
        if not isinstance(node, dict) or p not in node:
            return default
        node = node[p]
    return node


def resolve_path(cfg: Dict[str, Any], rel: str) -> str:
    """Resolve a path from the config relative to the repository root."""
    if os.path.isabs(rel):
        return rel
    root = cfg.get("project_root") or os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..")
    )
    return os.path.join(root, rel)


def base_arg_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", required=True, help="YAML config file")
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config value with a dotted key (repeatable)",
    )
    return p
