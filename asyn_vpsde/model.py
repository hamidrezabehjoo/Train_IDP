from __future__ import annotations

import math

import torch
from torch import nn


class TimeEmbedding(nn.Module):
    def __init__(self, hidden_dim: int, time_scale: float = 1000.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.time_scale = time_scale
        self.mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim * 2), nn.SiLU(), nn.Linear(hidden_dim * 2, hidden_dim))

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        half = self.hidden_dim // 2
        frequencies = torch.exp(-math.log(10000.0) * torch.arange(half, device=time.device, dtype=torch.float32) / max(half - 1, 1))
        angles = (self.time_scale * time.float())[:, None] * frequencies[None, :]
        features = torch.cat([angles.sin(), angles.cos()], dim=-1)
        if features.shape[-1] < self.hidden_dim:
            features = torch.nn.functional.pad(features, (0, self.hidden_dim - features.shape[-1]))
        return self.mlp(features)


def mlp(input_dim: int, hidden_dim: int, output_dim: int, layers: int = 3) -> nn.Sequential:
    modules: list[nn.Module] = []
    current = input_dim
    for _ in range(layers - 1):
        modules.extend([nn.Linear(current, hidden_dim), nn.SiLU()])
        current = hidden_dim
    modules.append(nn.Linear(current, output_dim))
    return nn.Sequential(*modules)


class EGNNLayer(nn.Module):
    def __init__(self, hidden_dim: int, rbf_dim: int, edge_dim: int = 2, update_nodes: bool = True):
        super().__init__()
        self.update_nodes = bool(update_nodes)
        edge_input = 2 * hidden_dim + rbf_dim + edge_dim
        self.edge_mlp = mlp(edge_input, hidden_dim, hidden_dim)
        self.coordinate_mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))
        self.node_mlp = mlp(2 * hidden_dim, hidden_dim, hidden_dim) if self.update_nodes else None

    def forward(self, h, x, source, target, edge_features, radial_features, degree):
        messages = self.edge_mlp(torch.cat([h[source], h[target], radial_features, edge_features], dim=-1))
        displacement = x[target] - x[source]
        coordinate_messages = displacement * self.coordinate_mlp(messages)
        # Autocast MLP outputs may be fp16/bf16 while coordinates and h remain
        # fp32. Match accumulator dtypes explicitly for in-place index_add_.
        coordinate_update = torch.zeros_like(x).index_add_(0, target, coordinate_messages.to(x.dtype)) / degree
        x = x + coordinate_update
        if self.update_nodes:
            aggregate = torch.zeros_like(h).index_add_(0, target, messages.to(h.dtype)) / degree
            h = h + self.node_mlp(torch.cat([h, aggregate], dim=-1))
        return h, x


class EquivariantScoreNetwork(nn.Module):
    """E(3)-equivariant VP-SDE score network for one fixed molecular sequence.

    The raw equivariant head is noise-normalized for stable optimization. The
    returned tensor is always the score d/dx log q_t(x), not epsilon and not a
    discrete DDPM prediction.
    """

    def __init__(self, max_residues=140, hidden_dim=256, layers=8, rbf_dim=32, rbf_max=6.0, aa_types=20):
        super().__init__()
        self.max_residues = max_residues
        self.hidden_dim = hidden_dim
        self.rbf_dim = rbf_dim
        self.rbf_max = rbf_max
        self.position_embedding = nn.Embedding(max_residues, hidden_dim)
        self.aa_embedding = nn.Embedding(aa_types, hidden_dim)
        self.time_embedding = TimeEmbedding(hidden_dim)
        self.layers = nn.ModuleList([
            EGNNLayer(
                hidden_dim,
                rbf_dim,
                update_nodes=index < layers - 1,
            )
            for index in range(layers)
        ])
        # Constant topology is reused across forward calls; cached tensors have no gradients.
        self._edge_cache = {}
        centers = torch.linspace(0.0, rbf_max, rbf_dim)
        self.register_buffer("rbf_centers", centers)
        spacing = float(centers[1] - centers[0]) if rbf_dim > 1 else rbf_max
        self.rbf_gamma = 1.0 / max(spacing * spacing, 1e-6)

    def edges(self, batch_size, n_residues, device):
        if n_residues > self.max_residues:
            raise ValueError(f"Model supports at most {self.max_residues} residues, received {n_residues}.")
        key = (batch_size, n_residues, device.type, device.index)
        cached = self._edge_cache.get(key)
        if cached is not None:
            return cached
        base_source = torch.arange(n_residues, device=device).repeat_interleave(n_residues - 1)
        base_target = torch.cat([torch.cat([torch.arange(0, i, device=device), torch.arange(i + 1, n_residues, device=device)]) for i in range(n_residues)])
        offsets = torch.arange(batch_size, device=device) * n_residues
        source = (base_source[None, :] + offsets[:, None]).reshape(-1)
        target = (base_target[None, :] + offsets[:, None]).reshape(-1)
        separation = (base_source - base_target).abs().float() / max(n_residues - 1, 1)
        bonded = ((base_source - base_target).abs() == 1).float()
        edge_features = torch.stack([separation, bonded], dim=-1).repeat(batch_size, 1)
        result = (source, target, edge_features, n_residues - 1)
        self._edge_cache[key] = result
        return result

    def forward(self, x: torch.Tensor, aa_indices: torch.Tensor, time: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != 3:
            raise ValueError(f"Expected coordinates [batch,residues,3], got {tuple(x.shape)}.")
        batch_size, n_residues, _ = x.shape
        if aa_indices.shape != (n_residues,):
            raise ValueError("aa_indices must have shape [residues].")
        if time.shape != (batch_size,) or sigma.shape != (batch_size,):
            raise ValueError("time and sigma must both have shape [batch].")
        if torch.any(sigma <= 0):
            raise ValueError("VP-SDE sigma must be strictly positive.")
        x = x - x.mean(dim=1, keepdim=True)
        x_input = x
        x = x.reshape(batch_size * n_residues, 3)
        positions = torch.arange(n_residues, device=x.device)
        h = self.position_embedding(positions) + self.aa_embedding(aa_indices)
        h = h[None, :, :].expand(batch_size, -1, -1).reshape(batch_size * n_residues, self.hidden_dim)
        h = h + self.time_embedding(time).repeat_interleave(n_residues, dim=0)
        source, target, edge_features, degree = self.edges(batch_size, n_residues, x.device)
        for layer in self.layers:
            squared_distance = torch.sum((x[target] - x[source]) ** 2, dim=-1, keepdim=True)
            distance = torch.sqrt(squared_distance + 1e-12)
            radial = torch.exp(-self.rbf_gamma * (distance - self.rbf_centers[None, :]) ** 2)
            h, x = layer(h, x, source, target, edge_features, radial, degree)
        raw = (x - x_input.reshape_as(x)).reshape(batch_size, n_residues, 3)
        raw = raw - raw.mean(dim=1, keepdim=True)
        score = -raw / sigma[:, None, None]
        return score - score.mean(dim=1, keepdim=True)
