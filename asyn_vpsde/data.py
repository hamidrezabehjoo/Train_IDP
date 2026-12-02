from __future__ import annotations

import glob
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

ASYN_SEQUENCE = (
    "MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTKEQVTNVGGAVVTGVTAVAQKTVEGAGSIAAATGFVKKDQLGKNEEGAPQEGILEDMPVDPDNEAYEMPSEEGYQDYEPEA"
)
AA_TO_INDEX = {aa: index for index, aa in enumerate("ACDEFGHIKLMNPQRSTVWY")}


def expand_paths(entries: Sequence[str]) -> list[str]:
    paths: list[str] = []
    for entry in entries:
        matches = sorted(glob.glob(entry))
        paths.extend(matches if matches else [entry])
    missing = [path for path in paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing trajectory arrays: {missing}")
    return paths


def load_coordinates(path: str | Path) -> np.ndarray:
    path = Path(path)
    if path.suffix == ".npy":
        coordinates = np.load(path, mmap_mode="r", allow_pickle=False)
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if "coords" not in archive:
                raise KeyError(f"{path} does not contain a 'coords' array.")
            coordinates = np.asarray(archive["coords"], dtype=np.float32)
    else:
        raise ValueError(f"Expected .npy or .npz coordinates, received {path}.")
    if coordinates.ndim != 3 or coordinates.shape[-1] != 3:
        raise ValueError(f"Coordinates must have shape [frames,residues,3], got {coordinates.shape} in {path}.")
    if coordinates.shape[0] == 0 or coordinates.shape[1] < 2:
        raise ValueError(f"Insufficient frames or residues in {path}: {coordinates.shape}.")
    if not np.isfinite(coordinates).all():
        raise ValueError(f"Non-finite coordinates detected in {path}.")
    return coordinates


def sequence_to_indices(sequence: str, n_residues: int) -> np.ndarray:
    sequence = sequence.strip().upper()
    if len(sequence) != n_residues:
        raise ValueError(f"Sequence length {len(sequence)} does not match coordinate residues {n_residues}.")
    unknown = sorted(set(sequence) - set(AA_TO_INDEX))
    if unknown:
        raise ValueError(f"Unsupported amino-acid symbols: {unknown}")
    return np.asarray([AA_TO_INDEX[aa] for aa in sequence], dtype=np.int64)


class ReplicaData:
    """A collection of complete trajectories; frames are never split across roles."""

    def __init__(self, files: Sequence[str], sequence: str = ASYN_SEQUENCE):
        self.files = expand_paths(files)
        if not self.files:
            raise ValueError("No replica files were supplied.")
        self.coordinates = [load_coordinates(path) for path in self.files]
        shapes = {tuple(array.shape[1:]) for array in self.coordinates}
        if len(shapes) != 1:
            raise ValueError(f"Replica coordinate shapes disagree: {shapes}")
        self.n_residues = self.coordinates[0].shape[1]
        self.aa_indices = sequence_to_indices(sequence, self.n_residues)
        self.n_frames = [array.shape[0] for array in self.coordinates]

    def centered_frame(self, replica: int, frame: int) -> np.ndarray:
        frame_xyz = np.asarray(self.coordinates[replica][frame], dtype=np.float32)
        return frame_xyz - frame_xyz.mean(axis=0, keepdims=True)

    def coordinate_scale(self, max_frames: int = 4096, seed: int = 123) -> float:
        """RMS radius in the input physical unit; computed from training data only."""
        rng = np.random.default_rng(seed)
        squared_radii: list[np.ndarray] = []
        per_replica = max(1, max_frames // len(self.coordinates))
        for replica in range(len(self.coordinates)):
            count = min(per_replica, self.n_frames[replica])
            frames = rng.choice(self.n_frames[replica], size=count, replace=False)
            for frame in frames:
                xyz = self.centered_frame(replica, int(frame))
                squared_radii.append(np.mean(np.sum(xyz * xyz, axis=-1)))
        scale = float(np.sqrt(np.mean(squared_radii)))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid coordinate scale {scale}.")
        return scale

    def batch(self, batch_size: int, rng: np.random.Generator) -> np.ndarray:
        replicas = rng.integers(0, len(self.coordinates), size=batch_size)
        xyz = np.empty((batch_size, self.n_residues, 3), dtype=np.float32)
        for index, replica in enumerate(replicas):
            frame = int(rng.integers(0, self.n_frames[int(replica)]))
            xyz[index] = self.centered_frame(int(replica), frame)
        return xyz

    def aa_tensor(self, device: torch.device) -> torch.Tensor:
        return torch.as_tensor(self.aa_indices, dtype=torch.long, device=device)


def scaled_batch(data: ReplicaData, batch_size: int, rng: np.random.Generator, scale: float, device: torch.device) -> torch.Tensor:
    xyz = data.batch(batch_size, rng) / np.float32(scale)
    return torch.as_tensor(xyz, dtype=torch.float32, device=device)
