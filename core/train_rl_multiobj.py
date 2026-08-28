#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility wrapper for the shared GRU multi-objective RL trainer."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


def _load_shared_module():
    shared = Path(__file__).resolve().parent.parent / "transformer_ppo" / "train_rl_multiobj.py"
    spec = spec_from_file_location("shared_train_rl_multiobj", shared)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load shared trainer from {shared}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_shared = _load_shared_module()

for _name in dir(_shared):
    if _name.startswith("__"):
        continue
    globals()[_name] = getattr(_shared, _name)


if __name__ == "__main__":
    main()
