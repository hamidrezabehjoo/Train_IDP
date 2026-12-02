from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .data import load_coordinates


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fixed-topology OpenMM potential energies for an NPZ/NPY ensemble.")
    parser.add_argument("--coordinates", required=True)
    parser.add_argument("--topology", required=True, help="PDB matching the Mpipi-GG system and force field.")
    parser.add_argument("--force-field", nargs="+", required=True, help="OpenMM force-field XML file(s).")
    parser.add_argument("--output", required=True)
    parser.add_argument("--platform", default="CPU")
    parser.add_argument("--nonbonded-method", choices=["nocutoff", "cutoffnonperiodic"], default="nocutoff")
    parser.add_argument("--cutoff-nm", type=float, default=1.0)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    if args.stride < 1:
        raise ValueError("--stride must be a positive integer.")
    try:
        from openmm import Context, VerletIntegrator, Platform, unit
        from openmm.app import ForceField, NoCutoff, CutoffNonPeriodic, PDBFile
    except ImportError as error:
        raise SystemExit("Energy evaluation requires the optional dependency: pip install openmm") from error
    coordinates = load_coordinates(args.coordinates)[:: args.stride]
    pdb = PDBFile(args.topology)
    force_field = ForceField(*args.force_field)
    method = NoCutoff if args.nonbonded_method == "nocutoff" else CutoffNonPeriodic
    kwargs = {"nonbondedMethod": method, "constraints": None, "removeCMMotion": False}
    if args.nonbonded_method != "nocutoff":
        kwargs["nonbondedCutoff"] = args.cutoff_nm * unit.nanometer
    system = force_field.createSystem(pdb.topology, **kwargs)
    integrator = VerletIntegrator(1.0 * unit.femtosecond)
    platform = Platform.getPlatformByName(args.platform)
    context = Context(system, integrator, platform)
    energies = np.empty(len(coordinates), dtype=np.float64)
    for index, xyz in enumerate(coordinates):
        context.setPositions(xyz * unit.nanometer)
        energies[index] = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        if (index + 1) % 100 == 0 or index + 1 == len(coordinates):
            print(f"Evaluated {index + 1}/{len(coordinates)}", flush=True)
    if not np.isfinite(energies).all():
        raise FloatingPointError("OpenMM returned non-finite energies; inspect the generated structures before continuing.")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, energy_kj_mol=energies, stride=np.int64(args.stride), source=np.asarray(args.coordinates))
    print(f"Wrote energies to {output}")


if __name__ == "__main__":
    main()
