from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.fft import next_fast_len
from scipy.stats import wasserstein_distance


def pair_indices(n_residues: int, min_separation: int = 1) -> tuple[np.ndarray, np.ndarray]:
    i, j = np.triu_indices(n_residues, k=1)
    keep = (j - i) >= min_separation
    return i[keep], j[keep]


def compute_observables(
    coordinates: np.ndarray,
    contact_cutoff_nm: float = 0.8,
    min_sequence_separation: int = 12,
    chunk_size: int = 128,
) -> dict[str, np.ndarray]:
    """Streaming geometry summaries; coordinates are in nm."""
    coordinates = np.asarray(coordinates, dtype=np.float32)
    if coordinates.ndim != 3 or coordinates.shape[-1] != 3:
        raise ValueError(f"Expected [frames,residues,3], received {coordinates.shape}.")
    n_frames, n_residues, _ = coordinates.shape
    if n_frames < 1 or n_residues < 3:
        raise ValueError("Observables require at least one frame and three residues.")
    all_i, all_j = pair_indices(n_residues, 1)
    separation = all_j - all_i
    long_mask = separation >= min_sequence_separation
    bond_mask = separation == 1
    long_i, long_j = all_i[long_mask], all_j[long_mask]
    if len(long_i) == 0:
        raise ValueError("No pairs satisfy the requested sequence separation.")
    per_frame = {name: np.empty(n_frames, dtype=np.float64) for name in ["rg", "re", "contacts", "bond_mean", "bond_min", "angle_cos_mean"]}
    pair_sum = np.zeros(len(all_i), dtype=np.float64)
    pair_square_sum = np.zeros(len(all_i), dtype=np.float64)
    contact_sum = np.zeros(len(long_i), dtype=np.float64)
    for start in range(0, n_frames, chunk_size):
        xyz = coordinates[start : start + chunk_size]
        count = xyz.shape[0]
        centered = xyz - xyz.mean(axis=1, keepdims=True)
        per_frame["rg"][start : start + count] = np.sqrt(np.mean(np.sum(centered**2, axis=-1), axis=1))
        per_frame["re"][start : start + count] = np.linalg.norm(xyz[:, -1] - xyz[:, 0], axis=-1)
        pair_displacement = xyz[:, all_i, :] - xyz[:, all_j, :]
        pair_distances = np.linalg.norm(pair_displacement, axis=-1)
        pair_sum += pair_distances.sum(axis=0)
        pair_square_sum += (pair_distances**2).sum(axis=0)
        contacts = pair_distances[:, long_mask] < contact_cutoff_nm
        per_frame["contacts"][start : start + count] = contacts.sum(axis=1)
        contact_sum += contacts.sum(axis=0)
        bond_lengths = pair_distances[:, bond_mask]
        per_frame["bond_mean"][start : start + count] = bond_lengths.mean(axis=1)
        per_frame["bond_min"][start : start + count] = bond_lengths.min(axis=1)
        first = xyz[:, 1:-1] - xyz[:, :-2]
        second = xyz[:, 2:] - xyz[:, 1:-1]
        cosine = np.sum(first * second, axis=-1) / np.maximum(np.linalg.norm(first, axis=-1) * np.linalg.norm(second, axis=-1), 1e-12)
        per_frame["angle_cos_mean"][start : start + count] = cosine.mean(axis=1)
    pair_mean = pair_sum / n_frames
    pair_std = np.sqrt(np.maximum(pair_square_sum / n_frames - pair_mean**2, 0.0))
    return {
        **per_frame,
        "pair_distance_mean": pair_mean,
        "pair_distance_std": pair_std,
        "contact_map": contact_sum / n_frames,
        "pair_i": all_i,
        "pair_j": all_j,
        "long_pair_i": long_i,
        "long_pair_j": long_j,
    }


def integrated_autocorrelation_time(values: np.ndarray, max_lag: int | None = None) -> float:
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    if n < 8 or np.std(values) <= 1e-12:
        return 1.0
    centered = values - values.mean()
    size = next_fast_len(2 * n)
    spectrum = np.fft.rfft(centered, size)
    acf = np.fft.irfft(spectrum * np.conjugate(spectrum), size)[:n].real
    acf /= acf[0]
    max_lag = min(max_lag or n // 2, n // 2)
    candidates = acf[1:max_lag]
    nonpositive = np.flatnonzero(candidates <= 0)
    stop = int(nonpositive[0]) if len(nonpositive) else len(candidates)
    tau = 1.0 + 2.0 * float(candidates[:stop].sum())
    # Do not silently cap correlation at n/10: that can underestimate the
    # bootstrap block length precisely for slowly relaxing trajectories.
    return float(max(tau, 1.0))


def block_bootstrap(values: np.ndarray, thresholds: list[float], block_length: int, replicates: int = 200, seed: int = 123) -> dict:
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    if block_length < 1:
        raise ValueError("Bootstrap block length must be positive.")
    if replicates < 1:
        raise ValueError("Bootstrap replicates must be positive.")
    blocks = [values[start : start + block_length] for start in range(0, n, block_length)]
    if len(blocks) < 4:
        raise ValueError("Block bootstrap requires at least four blocks; provide a longer series or reduce the estimated block length.")
    n_blocks = len(blocks)
    rng = np.random.default_rng(seed)
    means = np.empty(replicates)
    probabilities = np.empty((replicates, len(thresholds)))
    for replicate in range(replicates):
        selected = rng.integers(0, n_blocks, size=n_blocks)
        sample = np.concatenate([blocks[index] for index in selected])
        means[replicate] = sample.mean()
        probabilities[replicate] = [(sample > threshold).mean() for threshold in thresholds]
    return {
        "block_length": int(block_length),
        "mean": float(values.mean()),
        "mean_ci95": np.quantile(means, [0.025, 0.975]).tolist(),
        "tail_probability": {str(threshold): float((values > threshold).mean()) for threshold in thresholds},
        "tail_ci95": {str(threshold): np.quantile(probabilities[:, index], [0.025, 0.975]).tolist() for index, threshold in enumerate(thresholds)},
    }


def summarize_1d(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "q01_q50_q99": np.quantile(values, [0.01, 0.5, 0.99]).tolist(),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def normalized_w1(generated: np.ndarray, reference: np.ndarray, max_points: int = 20000, seed: int = 913) -> float:
    rng = np.random.default_rng(seed)
    generated = np.asarray(generated)
    reference = np.asarray(reference)
    if len(generated) > max_points:
        generated = rng.choice(generated, max_points, replace=False)
    if len(reference) > max_points:
        reference = rng.choice(reference, max_points, replace=False)
    scale = max(float(np.std(reference)), 1e-8)
    return float(wasserstein_distance(generated, reference) / scale)


def comparison_metrics(generated: dict, reference: dict) -> dict:
    pair_scale = max(float(np.mean(reference["pair_distance_mean"])), 1e-8)
    bond_difference = abs(float(generated["bond_mean"].mean() - reference["bond_mean"].mean()))
    bond_scale = max(abs(float(reference["bond_mean"].mean())), 1e-8)
    return {
        "rg_normalized_w1": normalized_w1(generated["rg"], reference["rg"]),
        "re_normalized_w1": normalized_w1(generated["re"], reference["re"]),
        "contacts_normalized_w1": normalized_w1(generated["contacts"], reference["contacts"]),
        "pair_distance_mean_rmse_relative": float(np.sqrt(np.mean((generated["pair_distance_mean"] - reference["pair_distance_mean"]) ** 2)) / pair_scale),
        "contact_map_rmse": float(np.sqrt(np.mean((generated["contact_map"] - reference["contact_map"]) ** 2))),
        "bond_mean_absolute_difference_nm": bond_difference,
        "bond_mean_difference_relative": bond_difference / bond_scale,
    }


def validation_score(comparison: dict) -> float:
    """Predeclared checkpoint-selection score; final model claims use held-out evaluation instead."""
    return float(
        comparison["rg_normalized_w1"]
        + comparison["re_normalized_w1"]
        + comparison["contacts_normalized_w1"]
        + comparison["pair_distance_mean_rmse_relative"]
        + comparison["contact_map_rmse"]
        + comparison["bond_mean_difference_relative"]
    )


def load_energy(path: str | Path) -> np.ndarray:
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False)
    with np.load(path, allow_pickle=False) as archive:
        for key in ["energy_kj_mol", "energies", "energy"]:
            if key in archive:
                return np.asarray(archive[key], dtype=np.float64)
    raise KeyError(f"No energy array found in {path}.")
