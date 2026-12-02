from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import write_json
from .data import expand_paths, load_coordinates
from .metrics import (
    block_bootstrap,
    comparison_metrics,
    compute_observables,
    integrated_autocorrelation_time,
    load_energy,
    normalized_w1,
    summarize_1d,
)


def resolve_contact_definition(
    thresholds: dict,
    requested_cutoff: float | None = None,
    requested_separation: int | None = None,
) -> tuple[float, int]:
    """Use frozen JSON definitions; optional CLI values are consistency assertions."""
    missing = [key for key in ("contact_cutoff_nm", "min_sequence_separation") if key not in thresholds]
    if missing:
        raise ValueError(f"Threshold file is missing contact definitions: {missing}")
    cutoff = float(thresholds["contact_cutoff_nm"])
    separation = int(thresholds["min_sequence_separation"])
    if cutoff <= 0 or separation < 1:
        raise ValueError("Frozen contact definitions are invalid.")
    if requested_cutoff is not None and abs(float(requested_cutoff) - cutoff) > 1e-12:
        raise ValueError(f"Contact cutoff mismatch: CLI={requested_cutoff}, thresholds={cutoff}.")
    if requested_separation is not None and int(requested_separation) != separation:
        raise ValueError(f"Sequence-separation mismatch: CLI={requested_separation}, thresholds={separation}.")
    return cutoff, separation


def require_reference_residue_count(coordinates: np.ndarray, n_residues: int, path: str) -> None:
    if coordinates.shape[1] != n_residues:
        raise ValueError(f"Residue-count mismatch for {path}: {coordinates.shape[1]} versus reference {n_residues}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare generated ensembles with an untouched MD replica.")
    parser.add_argument("--samples", nargs="+", required=True, help="One generated NPZ per training seed.")
    parser.add_argument("--reference", required=True)
    parser.add_argument("--thresholds", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--baseline-replicas", nargs="*", default=[])
    parser.add_argument("--generated-energy", nargs="*", default=[])
    parser.add_argument("--reference-energy")
    parser.add_argument("--contact-cutoff-nm", type=float, help="Optional assertion; the threshold JSON remains authoritative.")
    parser.add_argument("--min-sequence-separation", type=int, help="Optional assertion; the threshold JSON remains authoritative.")
    parser.add_argument("--block-length", type=int)
    parser.add_argument("--bootstrap", type=int, default=200)
    args = parser.parse_args()
    sample_paths = expand_paths(args.samples)
    if args.generated_energy and len(args.generated_energy) != len(sample_paths):
        raise ValueError("Provide either no generated energies or exactly one energy file per expanded sample file.")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with open(args.thresholds, "r", encoding="utf-8") as handle:
        thresholds = json.load(handle)
    contact_cutoff, min_separation = resolve_contact_definition(
        thresholds, args.contact_cutoff_nm, args.min_sequence_separation,
    )
    contact_thresholds = [float(value) for value in thresholds["contact_upper_thresholds"].values()]
    rg_thresholds = [float(value) for value in thresholds["rg_lower_thresholds_nm"].values()]

    reference_coordinates = load_coordinates(args.reference)
    n_residues = int(reference_coordinates.shape[1])
    if "n_residues" in thresholds and int(thresholds["n_residues"]) != n_residues:
        raise ValueError("Threshold and locked-reference residue counts differ.")
    reference = compute_observables(reference_coordinates, contact_cutoff, min_separation)
    tau = max(integrated_autocorrelation_time(reference["rg"]), integrated_autocorrelation_time(reference["contacts"]))
    block_length = args.block_length or int(np.ceil(2 * tau))
    reference_bootstrap = block_bootstrap(reference["contacts"], contact_thresholds, block_length, args.bootstrap)
    summary = {
        "contact_definition": {
            "contact_cutoff_nm": contact_cutoff,
            "min_sequence_separation": min_separation,
            "n_residues": n_residues,
            "source": str(args.thresholds),
        },
        "reference": {
            "path": args.reference,
            "frames": int(reference_coordinates.shape[0]),
            "rg": summarize_1d(reference["rg"]),
            "re": summarize_1d(reference["re"]),
            "contacts": summarize_1d(reference["contacts"]),
            "bond_mean": summarize_1d(reference["bond_mean"]),
            "iat_frames_rg": integrated_autocorrelation_time(reference["rg"]),
            "iat_frames_contacts": integrated_autocorrelation_time(reference["contacts"]),
            "contact_bootstrap": reference_bootstrap,
        },
        "thresholds": thresholds,
        "generated": [],
        "md_baseline_replicas": [],
    }

    generated_observables = []
    for index, path in enumerate(sample_paths):
        coordinates = load_coordinates(path)
        require_reference_residue_count(coordinates, n_residues, path)
        observed = compute_observables(coordinates, contact_cutoff, min_separation)
        generated_observables.append(observed)
        record = {
            "path": path,
            "frames": int(coordinates.shape[0]),
            "rg": summarize_1d(observed["rg"]),
            "re": summarize_1d(observed["re"]),
            "contacts": summarize_1d(observed["contacts"]),
            "bond_mean": summarize_1d(observed["bond_mean"]),
            "comparison": comparison_metrics(observed, reference),
            "contact_tail_probabilities": {str(threshold): float((observed["contacts"] > threshold).mean()) for threshold in contact_thresholds},
            "rg_lower_tail_probabilities": {str(threshold): float((observed["rg"] < threshold).mean()) for threshold in rg_thresholds},
        }
        if args.generated_energy:
            energy = load_energy(args.generated_energy[index])
            if len(energy) != len(coordinates):
                raise ValueError(f"Energy/sample length mismatch for {path}: {len(energy)} versus {len(coordinates)}.")
            record["energy_kj_mol"] = summarize_1d(energy)
            if args.reference_energy:
                record["energy_normalized_w1"] = normalized_w1(energy, load_energy(args.reference_energy))
        summary["generated"].append(record)
        np.savez(output / f"generated_{index + 1}_observables.npz", rg=observed["rg"], re=observed["re"], contacts=observed["contacts"], bond_mean=observed["bond_mean"])

    for path in expand_paths(args.baseline_replicas):
        coordinates = load_coordinates(path)
        require_reference_residue_count(coordinates, n_residues, path)
        observed = compute_observables(coordinates, contact_cutoff, min_separation)
        summary["md_baseline_replicas"].append({"path": path, "comparison": comparison_metrics(observed, reference)})
    if args.reference_energy:
        reference_energy = load_energy(args.reference_energy)
        summary["reference"]["energy_kj_mol"] = summarize_1d(reference_energy)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    labels = ["Rg (nm)", "End-to-end distance (nm)", "Long-range contacts"]
    keys = ["rg", "re", "contacts"]
    for column, (key, label) in enumerate(zip(keys, labels)):
        axes[0, column].hist(reference[key], bins=70, density=True, histtype="step", linewidth=2, label="held-out MD")
        for index, observed in enumerate(generated_observables):
            axes[0, column].hist(observed[key], bins=70, density=True, histtype="step", label=f"generated {index + 1}")
        axes[0, column].set(xlabel=label)
        axes[0, column].legend(fontsize=8)
    first = generated_observables[0]
    axes[1, 0].scatter(reference["contact_map"], first["contact_map"], s=5, alpha=0.35)
    axes[1, 0].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[1, 0].set(xlabel="MD contact probability", ylabel="Generated contact probability", title="Long-range contact map")
    axes[1, 1].scatter(reference["pair_distance_mean"], first["pair_distance_mean"], s=5, alpha=0.35)
    pair_min = float(reference["pair_distance_mean"].min())
    pair_max = float(reference["pair_distance_mean"].max())
    axes[1, 1].plot([pair_min, pair_max], [pair_min, pair_max], "k--", linewidth=1)
    axes[1, 1].set(xlabel="MD mean pair distance (nm)", ylabel="Generated mean pair distance (nm)")
    axes[1, 2].hist(reference["bond_mean"], bins=60, density=True, histtype="step", linewidth=2, label="held-out MD")
    for index, observed in enumerate(generated_observables):
        axes[1, 2].hist(observed["bond_mean"], bins=60, density=True, histtype="step", label=f"generated {index + 1}")
    axes[1, 2].set(xlabel="Per-frame mean bond length (nm)", title="Local geometry")
    fig.tight_layout()
    fig.savefig(output / "ensemble_comparison.png", dpi=180)
    plt.close(fig)
    write_json(summary, output / "evaluation_summary.json")
    print(f"Wrote evaluation for {len(sample_paths)} generated ensembles to {output}")


if __name__ == "__main__":
    main()
