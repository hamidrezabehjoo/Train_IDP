from __future__ import annotations

from pathlib import Path

import torch

from .config import resolve_device
from .data import sequence_to_indices
from .sample import load_ema_model


class VPScoreAdapter:
    """Direct learned-marginal score interface for subsequent SDE-based work.

    score_scaled(z,t) returns d/dz log q_t(z), where z=(x-COM(x))/scale.
    score_physical(x_nm,t) applies the chain rule and returns d/dx log q_t(x).

    This is the proposal's VP marginal score, not automatically an H-PID bridge
    score. A consumer must use the same beta(t), time orientation, and state law.
    """

    def __init__(self, checkpoint_path: str | Path, device: str = "auto"):
        self.device = resolve_device(device)
        self.checkpoint, self.model, self.sde = load_ema_model(checkpoint_path, self.device)
        aa = sequence_to_indices(self.checkpoint["sequence"], int(self.checkpoint["n_residues"]))
        self.aa_indices = torch.as_tensor(aa, dtype=torch.long, device=self.device)
        self.coordinate_scale = float(self.checkpoint["coordinate_scale"])

    def score_scaled(self, z: torch.Tensor, time: float | torch.Tensor) -> torch.Tensor:
        if z.ndim != 3 or z.shape[-1] != 3:
            raise ValueError("Expected scaled coordinates [batch,residues,3].")
        z = z.to(device=self.device, dtype=torch.float32)
        return self.sde.score(self.model, z, self.aa_indices, time)

    def score_physical(self, x_nm: torch.Tensor, time: float | torch.Tensor) -> torch.Tensor:
        x_nm = x_nm.to(device=self.device, dtype=torch.float32)
        centered = x_nm - x_nm.mean(dim=1, keepdim=True)
        return self.score_scaled(centered / self.coordinate_scale, time) / self.coordinate_scale
