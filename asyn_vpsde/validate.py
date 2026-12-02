from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import numpy as np
import torch

from .config import resolve_device, write_json
from .data import load_coordinates, sequence_to_indices
from .sde import sample_scaled
from .metrics import comparison_metrics, compute_observables, validation_score
from .sample import load_ema_model


def checkpoint_step(path: Path) -> int:
    match = re.search(r"(\d+)", path.stem)
    return int(match.group(1)) if match else -1


def main() -> None:
    parser = argparse.ArgumentParser(description="Select a checkpoint using generated validation ensembles.")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--reference", required=True, help="The validation replica, never the final test replica.")
    parser.add_argument("--samples", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int, default=71237)
    parser.add_argument("--time-grid", choices=["uniform", "geometric"])
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoints = sorted(checkpoint_dir.glob("step_*.pt"), key=checkpoint_step)
    if not checkpoints:
        checkpoints = [checkpoint_dir / "latest.pt"]
    device = resolve_device(args.device)
    reference_coordinates = load_coordinates(args.reference)
    records = []
    reference_observed = None
    sample_dir = checkpoint_dir / "validation_samples"
    sample_dir.mkdir(exist_ok=True)
    for checkpoint_path in checkpoints:
        checkpoint, model, sde = load_ema_model(checkpoint_path, device)
        stored = checkpoint.get("config", {})
        validation = stored.get("validation", {})
        evaluation = stored.get("evaluation", {})
        count = args.samples or int(validation.get("samples", 4096))
        steps = args.steps or int(validation.get("steps", 250))
        batch_size = args.batch_size or int(validation.get("batch_size", 16))
        final_denoise = bool(validation.get("final_denoise", True))
        time_grid = args.time_grid or validation.get("time_grid", "geometric")
        cutoff = float(evaluation.get("contact_cutoff_nm", 0.8))
        separation = int(evaluation.get("min_sequence_separation", 12))
        if reference_observed is None:
            reference_observed = compute_observables(reference_coordinates, cutoff, separation)
        aa = sequence_to_indices(checkpoint["sequence"], int(checkpoint["n_residues"]))
        aa_tensor = torch.as_tensor(aa, dtype=torch.long, device=device)
        scaled = sample_scaled(
            model, sde, aa_tensor, count, batch_size, steps,
            "reverse_sde", args.seed, final_denoise, time_grid,
        )
        generated = scaled * np.float32(checkpoint["coordinate_scale"])
        generated -= generated.mean(axis=1, keepdims=True)
        generated_observed = compute_observables(generated, cutoff, separation)
        comparison = comparison_metrics(generated_observed, reference_observed)
        score = validation_score(comparison)
        sample_path = sample_dir / f"{checkpoint_path.stem}.npz"
        np.savez(sample_path, coords=generated.astype(np.float32), seed=np.int64(args.seed))
        records.append({"checkpoint": str(checkpoint_path), "step": int(checkpoint["step"]), "score": score, "comparison": comparison, "samples": str(sample_path), "integration_steps": int(steps), "time_grid": time_grid, "final_denoise": bool(final_denoise)})
        print(records[-1])
    best = min(records, key=lambda record: record["score"])
    selected = checkpoint_dir / "selected.pt"
    shutil.copy2(best["checkpoint"], selected)
    write_json({"selection_rule": "minimize validation_score; see metrics.validation_score", "selected_checkpoint": str(selected), "records": records}, checkpoint_dir / "checkpoint_selection.json")
    print(f"Selected {best['checkpoint']} and copied it to {selected}")


if __name__ == "__main__":
    main()
