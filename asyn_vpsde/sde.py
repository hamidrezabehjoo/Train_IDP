from __future__ import annotations

from typing import Literal

import numpy as np
import torch

from .model import EquivariantScoreNetwork


class VPSDE:
    """Variance-preserving SDE with linear beta(t) on continuous time [eps,T]."""

    def __init__(
        self,
        beta_min: float = 0.1,
        beta_max: float = 20.0,
        T: float = 1.0,
        eps: float = 1e-5,
        device: torch.device | str = "cpu",
    ):
        if not 0.0 < beta_min < beta_max:
            raise ValueError("Require 0 < beta_min < beta_max.")
        if not 0.0 < eps < T:
            raise ValueError("Require 0 < eps < T.")
        self.beta_min = float(beta_min)
        self.beta_max = float(beta_max)
        self.T = float(T)
        self.eps = float(eps)
        self.device = torch.device(device)

    def config(self) -> dict:
        return {"beta_min": self.beta_min, "beta_max": self.beta_max, "T": self.T, "eps": self.eps}

    def time_tensor(self, time: float | torch.Tensor, batch_size: int) -> torch.Tensor:
        if isinstance(time, torch.Tensor):
            result = time.to(device=self.device, dtype=torch.float32)
            if result.ndim == 0:
                result = result.expand(batch_size)
        else:
            result = torch.full((batch_size,), float(time), device=self.device, dtype=torch.float32)
        if result.shape != (batch_size,):
            raise ValueError(f"Time must be scalar or have shape [{batch_size}], received {tuple(result.shape)}.")
        return result

    def beta(self, time: torch.Tensor) -> torch.Tensor:
        return self.beta_min + time * (self.beta_max - self.beta_min)

    def integrated_beta(self, time: torch.Tensor) -> torch.Tensor:
        return self.beta_min * time + 0.5 * (self.beta_max - self.beta_min) * time**2

    def marginal_parameters(self, time: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return m(t), sigma(t): X_t = m(t) X_0 + sigma(t) epsilon."""
        log_mean = -0.5 * self.integrated_beta(time)
        mean = torch.exp(log_mean)
        sigma = torch.sqrt(torch.clamp(-torch.expm1(2.0 * log_mean), min=1e-12))
        return mean, sigma

    def score(self, model: EquivariantScoreNetwork, x: torch.Tensor, aa_indices: torch.Tensor, time: float | torch.Tensor) -> torch.Tensor:
        t = self.time_tensor(time, x.shape[0])
        _, sigma = self.marginal_parameters(t)
        return model(x, aa_indices, t, sigma)

    def tweedie_x0(self, x: torch.Tensor, score: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        mean, sigma = self.marginal_parameters(time)
        return (x + sigma[:, None, None] ** 2 * score) / mean[:, None, None]


def centered_noise(shape: tuple[int, int, int], device: torch.device, generator: torch.Generator | None = None) -> torch.Tensor:
    noise = torch.randn(shape, device=device, generator=generator)
    return noise - noise.mean(dim=1, keepdim=True)


def training_loss(model: EquivariantScoreNetwork, sde: VPSDE, x0: torch.Tensor, aa_indices: torch.Tensor) -> torch.Tensor:
    """Denoising score matching with lambda(t)=sigma(t)^2.

    Minimizes ||sigma(t) s_theta(X_t,t) + epsilon||^2, which is the
    continuous VP-SDE score objective and avoids singular score loss weighting.
    """
    batch_size = x0.shape[0]
    time = sde.eps + (sde.T - sde.eps) * torch.rand(batch_size, device=x0.device)
    mean, sigma = sde.marginal_parameters(time)
    noise = centered_noise(x0.shape, x0.device)
    xt = mean[:, None, None] * x0 + sigma[:, None, None] * noise
    score = model(xt, aa_indices, time, sigma)
    residual = sigma[:, None, None] * score + noise
    return torch.mean(residual**2)


def integration_time_grid(
    sde: VPSDE,
    steps: int,
    time_grid: Literal["uniform", "geometric"] = "geometric",
) -> np.ndarray:
    """Return descending integration times, including both endpoints.

    Geometric spacing resolves the small-noise endpoint without increasing the
    number of network evaluations. Uniform spacing is retained for reproduction
    of earlier runs, not as the production default.
    """
    if steps < 1:
        raise ValueError("The number of SDE integration steps must be positive.")
    if time_grid == "uniform":
        return np.linspace(sde.T, sde.eps, steps + 1, dtype=np.float64)
    if time_grid == "geometric":
        return np.geomspace(sde.T, sde.eps, steps + 1, dtype=np.float64)
    raise ValueError(f"Unknown time grid {time_grid!r}; choose 'uniform' or 'geometric'.")


@torch.no_grad()
def sample_scaled(
    model: EquivariantScoreNetwork,
    sde: VPSDE,
    aa_indices: torch.Tensor,
    count: int,
    batch_size: int,
    steps: int,
    sampler: Literal["reverse_sde", "probability_flow"] = "reverse_sde",
    seed: int = 1234,
    final_denoise: bool = True,
    time_grid: Literal["uniform", "geometric"] = "geometric",
) -> np.ndarray:
    """Integrate from T to eps with Euler-Maruyama or probability-flow Euler steps."""
    if count < 1:
        raise ValueError("Sample count must be positive.")
    if batch_size < 1:
        raise ValueError("Sampling batch size must be positive.")
    if sampler not in ("reverse_sde", "probability_flow"):
        raise ValueError(f"Unknown sampler {sampler!r}.")
    model.eval()
    device = sde.device
    n_residues = aa_indices.shape[0]
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    output = np.empty((count, n_residues, 3), dtype=np.float32)
    time_grid_values = integration_time_grid(sde, steps, time_grid)
    for start in range(0, count, batch_size):
        current_count = min(batch_size, count - start)
        x = centered_noise((current_count, n_residues, 3), device, generator)
        for grid_index in range(steps):
            time_value = float(time_grid_values[grid_index])
            dt = float(time_grid_values[grid_index + 1] - time_grid_values[grid_index])
            time = torch.full((current_count,), time_value, device=device, dtype=torch.float32)
            beta = sde.beta(time)[:, None, None]
            score = model(x, aa_indices, time, sde.marginal_parameters(time)[1])
            score_factor = 0.5 if sampler == "probability_flow" else 1.0
            drift = -0.5 * beta * x - score_factor * beta * score
            x = x + drift * dt
            if sampler == "reverse_sde":
                x = x + torch.sqrt(beta * (-dt)) * centered_noise(x.shape, device, generator)
            x = x - x.mean(dim=1, keepdim=True)
        if final_denoise:
            time = torch.full((current_count,), sde.eps, device=device, dtype=torch.float32)
            score = model(x, aa_indices, time, sde.marginal_parameters(time)[1])
            x = sde.tweedie_x0(x, score, time)
            x = x - x.mean(dim=1, keepdim=True)
        if not torch.isfinite(x).all():
            raise FloatingPointError(f"Non-finite state in sample batch starting at {start}.")
        output[start : start + current_count] = x.float().cpu().numpy()
    return output
