"""YAML config loading with `inherit:` chains and `--set a.b=c` CLI overrides."""
import argparse
import copy
import os

import yaml


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_yaml(path):
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        cfg = _merge(load_yaml(os.path.join(os.path.dirname(path), parent)), cfg)
    return cfg


def apply_overrides(cfg, overrides):
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


def add_config_args(p: argparse.ArgumentParser, default=None):
    p.add_argument("--config", default=default, required=default is None)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VAL", help="override config, e.g. train.total_steps=1000")
    return p


def load_config(args):
    return apply_overrides(load_yaml(args.config), args.set)
