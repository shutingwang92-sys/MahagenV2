"""Compatibility hooks for running REINVENT4 with the local Chemprop model.

This directory is added to PYTHONPATH only by the REINVENT4 OPV submit scripts.
It supplies pkg_resources for Chemprop/Hyperopt and restores the pre-PyTorch-2.6
torch.load default needed by the trusted local Chemprop checkpoints.
"""

from __future__ import annotations

try:
    import argparse

    import numpy as np
    import torch

    try:
        torch.serialization.add_safe_globals(
            [argparse.Namespace, np.core.multiarray._reconstruct, np.ndarray]
        )
    except Exception:
        pass

    _original_torch_load = torch.load

    def _torch_load_weights_false(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _original_torch_load(*args, **kwargs)

    torch.load = _torch_load_weights_false
except Exception:
    pass

