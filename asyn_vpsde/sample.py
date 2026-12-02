from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .config import resolve_device
from .data import sequence_to_indices
from .model import EquivariantScoreNetwork
from .sde import VPSDE, sample_scaled


def load_ema_model(checkpoint_path: str | Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = EquivariantScoreNetwork(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    sde = VPSDE(**checkpoint["sde_config"], device=device)
    return checkpoint, model, sde


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate physical-unit configurations by reverse VP-SDE integration.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--sampler", choices=["reverse_sde", "probability_flow"])
    parser.add_argument("--time-grid", choices=["uniform", "geometric"])
    parser.add_argument("--no-final-denoise", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    checkpoint, model, sde = load_ema_model(args.checkpoint, device)
    stored = checkpoint.get("config", {})
    sampling = stored.get("sampling", {})
    steps = args.steps if args.steps is not None else int(sampling.get("steps", 1000))
    batch_size = args.batch_size if args.batch_size is not None else int(sampling.get("batch_size", 16))
    sampler = args.sampler or sampling.get("sampler", "reverse_sde")
    time_grid = args.time_grid or sampling.get("time_grid", "geometric")
    final_denoise = bool(sampling.get("final_denoise", True)) and not args.no_final_denoise
    aa_numpy = sequence_to_indices(checkpoint["sequence"], int(checkpoint["n_residues"]))
    aa_indices = torch.as_tensor(aa_numpy, dtype=torch.long, device=device)
    scaled = sample_scaled(
        model, sde, aa_indices, args.count, batch_size, steps,
        sampler, args.seed, final_denoise, time_grid,
    )
    coordinates = scaled * np.float32(checkpoint["coordinate_scale"])
    coordinates -= coordinates.mean(axis=1, keepdims=True)
    if not np.isfinite(coordinates).all():
        raise FloatingPointError("Sampler produced non-finite coordinates.")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        coords=coordinates.astype(np.float32),
        seed=np.int64(args.seed),
        coordinate_scale=np.float32(checkpoint["coordinate_scale"]),
        checkpoint=np.asarray(str(args.checkpoint)),
        sampler=np.asarray(sampler),
        integration_steps=np.int64(steps),
        time_grid=np.asarray(time_grid),
        final_denoise=np.bool_(final_denoise),
    )
    print(f"Wrote {coordinates.shape[0]} samples with shape {coordinates.shape} to {output}")


if __name__ == "__main__":
    main()
