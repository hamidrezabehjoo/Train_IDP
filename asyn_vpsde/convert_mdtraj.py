from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert DCD/XTC/TRR to canonical nm coordinates using MDTraj.")
    parser.add_argument("--topology", required=True)
    parser.add_argument("--trajectory", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--selection", default="all", help="MDTraj atom selection; use 'all' for one-bead-per-residue PDB files.")
    parser.add_argument("--one-per-residue", action="store_true", help="Select the first atom/bead of every residue instead of --selection.")
    parser.add_argument("--expected-residues", type=int, default=140)
    args = parser.parse_args()
    try:
        import mdtraj as md
    except ImportError as error:
        raise SystemExit("This converter requires the optional dependency: pip install mdtraj") from error
    trajectory = md.load(args.trajectory, top=args.topology)
    if args.one_per_residue:
        indices = [next(iter(residue.atoms)).index for residue in trajectory.topology.residues]
    else:
        indices = trajectory.topology.select(args.selection)
    if len(indices) != args.expected_residues:
        raise ValueError(f"Selection produced {len(indices)} beads, expected {args.expected_residues}. Adjust --selection.")
    trajectory = trajectory.atom_slice(np.asarray(indices, dtype=np.int64))
    coordinates = np.asarray(trajectory.xyz, dtype=np.float32)  # MDTraj's length unit is nm.
    if not np.isfinite(coordinates).all():
        raise ValueError("Non-finite coordinates detected after conversion.")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, coords=coordinates, time_ps=np.asarray(trajectory.time, dtype=np.float64), source=np.asarray(args.trajectory), selection=np.asarray("one-per-residue" if args.one_per_residue else args.selection))
    print(f"Wrote {coordinates.shape} coordinates in nm to {output}")


if __name__ == "__main__":
    main()
