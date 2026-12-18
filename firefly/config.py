"""Configuration: config.yaml -> nested namespace, plus the output paths of every stage."""
import argparse
import os
from types import SimpleNamespace

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _merge(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def _ns(d):
    return SimpleNamespace(**{k: _ns(v) if isinstance(v, dict) else v for k, v in d.items()})


def load(path=None, quick=False):
    """Read the configuration. With quick=True the `quick:` overrides apply and outputs go to <output_dir>/quick."""
    path = path or os.path.join(ROOT, "config.yaml")
    with open(path) as f:
        raw = yaml.safe_load(f)
    over = raw.pop("quick", {}) or {}
    if quick:
        _merge(raw, over)
    cfg = _ns(raw)
    out = cfg.output_dir if os.path.isabs(cfg.output_dir) else os.path.join(ROOT, cfg.output_dir)
    cfg.out = os.path.join(out, "quick") if quick else out
    cfg.quick = quick
    # One directory per stage
    cfg.dir = SimpleNamespace(**{s: os.path.join(cfg.out, s) for s in ("data", "teacher", "student", "hls", "benchmark")})
    for d in vars(cfg.dir).values():
        os.makedirs(d, exist_ok=True)
    return cfg


def from_args(description=""):
    """Common command line of the stage scripts: --config FILE, --quick."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=None, help="configuration file (default: config.yaml in the repository root)")
    p.add_argument("--quick", action="store_true", help="smoke test: tiny samples, few epochs, outputs in <output_dir>/quick")
    a = p.parse_args()
    return load(a.config, a.quick)
