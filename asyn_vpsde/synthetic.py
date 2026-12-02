from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .data import ASYN_SEQUENCE


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    matrix = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(matrix)
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def random_chain(rng: np.random.Generator, residues: int) -> np.ndarray:
    directions = rng.normal(size=(residues - 1, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    bond_lengths = 0.38 + rng.normal(0.0, 0.005, size=(residues - 1, 1))
    xyz = np.zeros((residues, 3), dtype=np.float32)
    xyz[1:] = np.cumsum(directions * bond_lengths, axis=0)
    return xyz


def main() -> None:
    parser = argparse.ArgumentParser(description="Create six synthetic replicas for mechanical pipeline testing only.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--residues", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.residues > len(ASYN_SEQUENCE):
        raise ValueError("Synthetic sequence is limited to the 140-residue alpha-synuclein sequence.")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    for replica in range(6):
        coordinates = np.empty((args.frames, args.residues, 3), dtype=np.float32)
        for frame in range(args.frames):
            xyz = random_chain(rng, args.residues)
            xyz = xyz @ random_rotation(rng).T
            xyz += rng.normal(0.0, 20.0, size=(1, 3))
            coordinates[frame] = xyz
        path = output / f"replica_{replica + 1}.npz"
        np.savez(path, coords=coordinates, time_ps=np.arange(args.frames, dtype=np.float64) * 100.0)
    print(f"Wrote six synthetic replicas with shape {(args.frames, args.residues, 3)} to {output}")


if __name__ == "__main__":
    main()
