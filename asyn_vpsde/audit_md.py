from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import write_json
from .data import expand_paths, load_coordinates
from .metrics import compute_observables, integrated_autocorrelation_time, summarize_1d


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit each MD replica without pooling away trajectory heterogeneity.")
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--contact-cutoff-nm", type=float, default=0.8)
    parser.add_argument("--min-sequence-separation", type=int, default=12)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    paths = expand_paths(args.inputs)
    summary = {"replicas": []}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for index, path in enumerate(paths):
        coordinates = load_coordinates(path)
        observed = compute_observables(coordinates, args.contact_cutoff_nm, args.min_sequence_separation)
        tau_rg = integrated_autocorrelation_time(observed["rg"])
        tau_contacts = integrated_autocorrelation_time(observed["contacts"])
        record = {
            "path": path,
            "frames": int(coordinates.shape[0]),
            "residues": int(coordinates.shape[1]),
            "rg": summarize_1d(observed["rg"]),
            "re": summarize_1d(observed["re"]),
            "contacts": summarize_1d(observed["contacts"]),
            "bond_mean": summarize_1d(observed["bond_mean"]),
            "iat_frames_rg": tau_rg,
            "iat_frames_contacts": tau_contacts,
            "suggested_block_length_frames": int(np.ceil(2 * max(tau_rg, tau_contacts))),
        }
        summary["replicas"].append(record)
        np.savez(output / f"replica_{index + 1}_observables.npz", rg=observed["rg"], re=observed["re"], contacts=observed["contacts"], bond_mean=observed["bond_mean"])
        stride = max(1, len(observed["rg"]) // 5000)
        axes[0, 0].plot(np.arange(0, len(observed["rg"]), stride), observed["rg"][::stride], linewidth=0.5, label=Path(path).stem)
        axes[0, 1].hist(observed["rg"], bins=60, density=True, histtype="step", label=Path(path).stem)
        axes[1, 0].hist(observed["contacts"], bins=60, density=True, histtype="step", label=Path(path).stem)
        axes[1, 1].hist(observed["bond_mean"], bins=60, density=True, histtype="step", label=Path(path).stem)
    axes[0, 0].set(xlabel="Stored frame", ylabel="Rg (nm)", title="Per-replica radius of gyration")
    axes[0, 1].set(xlabel="Rg (nm)", title="Rg distributions")
    axes[1, 0].set(xlabel="Long-range contacts", title="Compactness distributions")
    axes[1, 1].set(xlabel="Mean bond length (nm)", title="Local geometry")
    for axis in axes.flat:
        axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "md_audit.png", dpi=180)
    plt.close(fig)
    write_json(summary, output / "md_audit.json")
    print(f"Wrote {len(paths)} replica audits to {output}")


if __name__ == "__main__":
    main()
