from __future__ import annotations

import argparse

import numpy as np

from .config import write_json
from .data import expand_paths, load_coordinates
from .metrics import compute_observables


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze compact-tail thresholds using training/validation MD only.")
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--contact-cutoff-nm", type=float, default=0.8)
    parser.add_argument("--min-sequence-separation", type=int, default=12)
    args = parser.parse_args()
    contacts = []
    radii = []
    n_residues = None
    for path in expand_paths(args.inputs):
        coordinates = load_coordinates(path)
        if n_residues is None:
            n_residues = int(coordinates.shape[1])
        elif coordinates.shape[1] != n_residues:
            raise ValueError(f"Threshold input residue count differs for {path}.")
        observed = compute_observables(coordinates, args.contact_cutoff_nm, args.min_sequence_separation)
        contacts.append(observed["contacts"])
        radii.append(observed["rg"])
    contacts = np.concatenate(contacts)
    radii = np.concatenate(radii)
    payload = {
        "n_residues": n_residues,
        "definition": "C(x) counts pairs with |i-j|>=min_sequence_separation and distance<contact_cutoff_nm; upper tails are compact.",
        "contact_cutoff_nm": args.contact_cutoff_nm,
        "min_sequence_separation": args.min_sequence_separation,
        "source_files": expand_paths(args.inputs),
        "contact_upper_thresholds": {f"p{percentile}": float(np.percentile(contacts, percentile)) for percentile in [95, 97, 99]},
        "rg_lower_thresholds_nm": {f"p{percentile}": float(np.percentile(radii, percentile)) for percentile in [5, 2, 1]},
    }
    write_json(payload, args.output)
    print(payload)


if __name__ == "__main__":
    main()
