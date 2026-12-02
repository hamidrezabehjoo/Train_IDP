from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from .config import load_config, resolve_device, save_config, set_seed
from .data import ReplicaData, scaled_batch
from .sde import VPSDE, training_loss
from .model import EquivariantScoreNetwork


def save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def validate_resume_checkpoint(
    checkpoint: dict,
    model_config: dict,
    sde_config: dict,
    coordinate_scale: float,
    sequence: str,
    n_residues: int,
) -> None:
    """Reject a resume that would silently change the learned process."""
    if dict(checkpoint.get("model_config", {})) != dict(model_config):
        raise ValueError("Resume model configuration differs from the checkpoint.")
    if dict(checkpoint.get("sde_config", {})) != dict(sde_config):
        raise ValueError("Resume VP-SDE configuration differs from the checkpoint.")
    stored_scale = float(checkpoint.get("coordinate_scale", float("nan")))
    if not math.isclose(stored_scale, float(coordinate_scale), rel_tol=1e-12, abs_tol=0.0):
        raise ValueError(f"Resume coordinate scale differs: checkpoint={stored_scale}, current={coordinate_scale}.")
    if checkpoint.get("sequence") != sequence:
        raise ValueError("Resume amino-acid sequence differs from the checkpoint.")
    if int(checkpoint.get("n_residues", -1)) != int(n_residues):
        raise ValueError("Resume residue count differs from the checkpoint.")


def capture_rng_states(rng: np.random.Generator) -> dict:
    return {
        "python": random.getstate(),
        "numpy_generator": rng.bit_generator.state,
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_states(states: dict, rng: np.random.Generator) -> None:
    random.setstate(states["python"])
    rng.bit_generator.state = states["numpy_generator"]
    # torch.load(map_location="cuda") also maps serialized RNG states to CUDA,
    # but both CPU and CUDA generator setters require CPU byte tensors.
    torch.set_rng_state(states["torch_cpu"].detach().cpu())
    if torch.cuda.is_available() and states.get("torch_cuda"):
        torch.cuda.set_rng_state_all([
            state.detach().cpu() for state in states["torch_cuda"]
        ])


@torch.no_grad()
def validation_loss(model, sde, data, scale, batches, batch_size, device, seed=91827):
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    losses = []
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        for _ in range(batches):
            x0 = scaled_batch(data, batch_size, rng, scale, device)
            losses.append(float(training_loss(model, sde, x0, data.aa_tensor(device)).cpu()))
    model.train(was_training)
    return float(np.mean(losses))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a continuous VP-SDE score model with replica-balanced batches.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-dir")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", help="Path to a training checkpoint, normally latest.pt")
    args = parser.parse_args()

    config = load_config(args.config)
    seed = args.seed if args.seed is not None else int(config.get("seed", 1))
    output_dir = Path(args.output_dir or config["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    config["seed"] = seed
    config["training"]["output_dir"] = str(output_dir)
    set_seed(seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    device = resolve_device(args.device)

    train_data = ReplicaData(config["data"]["train_files"], config["data"]["sequence"])
    valid_data = ReplicaData(config["data"]["validation_files"], config["data"]["sequence"])
    if train_data.n_residues != valid_data.n_residues:
        raise ValueError("Training and validation residue counts differ.")
    scale = config["data"].get("coordinate_scale")
    if scale is None:
        scale = train_data.coordinate_scale(seed=seed)
    config["data"]["coordinate_scale"] = float(scale)

    model_config = dict(config["model"])
    sde_config = dict(config["vp_sde"])
    model = EquivariantScoreNetwork(**model_config).to(device)
    ema_model = copy.deepcopy(model).eval()
    for parameter in ema_model.parameters():
        parameter.requires_grad_(False)
    sde = VPSDE(**sde_config, device=device)

    training = config["training"]
    total_steps = args.steps if args.steps is not None else int(training["steps"])
    batch_size = args.batch_size if args.batch_size is not None else int(training["batch_size"])
    training["steps"] = total_steps
    training["batch_size"] = batch_size
    save_config(config, output_dir / "resolved_config.yaml")
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(training["learning_rate"]), weight_decay=float(training["weight_decay"]))
    use_amp = bool(training.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    start_step = 0
    resume_rng_states = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        validate_resume_checkpoint(
            checkpoint, model_config, sde_config, float(scale),
            config["data"]["sequence"], train_data.n_residues,
        )
        if int(checkpoint.get("seed", seed)) != seed:
            raise ValueError("Resume seed differs from the checkpoint seed.")
        stored_data = checkpoint.get("config", {}).get("data", {})
        for key in ("train_files", "validation_files"):
            if key in stored_data and stored_data[key] != config["data"][key]:
                raise ValueError(f"Resume {key} differs from the checkpoint.")
        model.load_state_dict(checkpoint["raw_model_state"])
        ema_model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        if use_amp:
            if "scaler_state" in checkpoint:
                scaler.load_state_dict(checkpoint["scaler_state"])
            else:
                warnings.warn("Resuming an older AMP checkpoint without scaler state; continuation is not exact.")
        resume_rng_states = checkpoint.get("rng_states")
        start_step = int(checkpoint["step"])
        if start_step >= total_steps:
            raise ValueError(f"Checkpoint step {start_step} is not below requested total steps {total_steps}.")

    ema_decay = float(training["ema_decay"])
    grad_clip = float(training["grad_clip"])
    log_every = int(training["log_every"])
    validate_every = int(training["validate_every"])
    validation_batches = int(training["validation_batches"])
    save_steps = set(int(step) for step in training["save_steps"])
    rng = np.random.default_rng(seed + 101)
    if args.resume:
        if resume_rng_states is None:
            warnings.warn("Resuming an older checkpoint without RNG states; continuation is not exact.")
        else:
            restore_rng_states(resume_rng_states, rng)
    aa_indices = train_data.aa_tensor(device)
    log_path = output_dir / "training_log.jsonl"
    recent_losses = []
    started = time.time()

    def payload(step: int) -> dict:
        return {
            "step": step,
            "seed": seed,
            "model_state": ema_model.state_dict(),
            "raw_model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(),
            "rng_states": capture_rng_states(rng),
            "model_config": model_config,
            "sde_config": sde_config,
            "sequence": config["data"]["sequence"],
            "coordinate_scale": float(scale),
            "n_residues": train_data.n_residues,
            "config": config,
        }

    print(f"device={device} train_frames_per_replica={train_data.n_frames} validation_frames_per_replica={valid_data.n_frames} scale={scale:.6g}")
    for step in range(start_step + 1, total_steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        x0 = scaled_batch(train_data, batch_size, rng, scale, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss = training_loss(model, sde, x0, aa_indices)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}: {loss.item()}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        with torch.no_grad():
            for ema_parameter, parameter in zip(ema_model.parameters(), model.parameters()):
                ema_parameter.lerp_(parameter, 1.0 - ema_decay)
            for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()):
                ema_buffer.copy_(buffer)
        recent_losses.append(float(loss.detach().cpu()))

        record = {"step": step}
        should_log = step % log_every == 0 or step == 1 or step == total_steps
        should_validate = step % validate_every == 0 or step == total_steps
        if should_log:
            record["train_loss"] = float(np.mean(recent_losses))
            record["elapsed_seconds"] = time.time() - started
            recent_losses = []
        if should_validate:
            record["validation_loss_raw"] = validation_loss(model, sde, valid_data, scale, validation_batches, batch_size, device)
            record["validation_loss_ema"] = validation_loss(ema_model, sde, valid_data, scale, validation_batches, batch_size, device)
            save_checkpoint(output_dir / "latest.pt", payload(step))
        if step in save_steps:
            save_checkpoint(output_dir / f"step_{step:07d}.pt", payload(step))
        if should_log or should_validate:
            with open(log_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
            print(json.dumps(record), flush=True)

    save_checkpoint(output_dir / "latest.pt", payload(total_steps))
    print(f"Completed training at step {total_steps}. Checkpoints: {output_dir}")


if __name__ == "__main__":
    main()
