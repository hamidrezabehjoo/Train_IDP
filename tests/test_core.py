from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from asyn_vpsde.data import ASYN_SEQUENCE, sequence_to_indices
from asyn_vpsde.evaluate import main as evaluate_main, resolve_contact_definition
from asyn_vpsde.metrics import compute_observables, integrated_autocorrelation_time
from asyn_vpsde.model import EquivariantScoreNetwork
from asyn_vpsde.openmm_energy import main as energy_main
from asyn_vpsde.sde import VPSDE, integration_time_grid, sample_scaled, training_loss
from asyn_vpsde.train import restore_rng_states, validate_resume_checkpoint


class DeltaTargetScore(torch.nn.Module):
    """Exact score of N(0,sigma(t)^2 I), obtained by VP-noising a point mass."""

    def forward(self, x, aa_indices, time, sigma):
        return -x / sigma[:, None, None] ** 2


class ZeroCOMMixtureScore(torch.nn.Module):
    """Exact score for equal modes at +/-a along a zero-COM residue pattern."""

    def __init__(self, sde, n_residues, amplitude=2.0):
        super().__init__()
        self.sde = sde
        self.amplitude = float(amplitude)
        pattern = torch.where(
            torch.arange(n_residues) % 2 == 0,
            -torch.ones(n_residues), torch.ones(n_residues),
        )
        self.register_buffer("pattern", pattern[None, :, None])

    def forward(self, x, aa_indices, time, sigma):
        mean, _ = self.sde.marginal_parameters(time)
        coordinate = torch.mean(x * self.pattern, dim=(1, 2), keepdim=True)
        coupling = torch.clamp(
            mean[:, None, None] * self.amplitude * coordinate / sigma[:, None, None] ** 2,
            -50.0, 50.0,
        )
        return (
            -x / sigma[:, None, None] ** 2
            + mean[:, None, None] * self.amplitude * torch.tanh(coupling)
            / sigma[:, None, None] ** 2 * self.pattern
        )


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.device = torch.device("cpu")
        self.n = 8
        self.model = EquivariantScoreNetwork(max_residues=16, hidden_dim=24, layers=2, rbf_dim=8)
        self.sde = VPSDE(device=self.device)
        self.aa = torch.arange(self.n) % 20
        self.x = torch.randn(2, self.n, 3)
        self.x -= self.x.mean(dim=1, keepdim=True)

    def test_sequence(self):
        self.assertEqual(len(ASYN_SEQUENCE), 140)
        self.assertEqual(sequence_to_indices(ASYN_SEQUENCE, 140).shape, (140,))

    def test_vp_marginal(self):
        time = torch.tensor([0.0, 0.5, 1.0])
        mean, sigma = self.sde.marginal_parameters(time)
        integrated = self.sde.beta_min * time + 0.5 * (self.sde.beta_max - self.sde.beta_min) * time**2
        self.assertTrue(torch.allclose(mean, torch.exp(-0.5 * integrated), atol=1e-6))
        self.assertTrue(torch.allclose(mean**2 + sigma**2, torch.ones_like(time), atol=2e-6))
        self.assertLess(float(mean[-1]), 7e-3)
        self.assertAlmostEqual(float(sigma[-1]), 1.0, delta=5e-5)

    def test_equivariance_and_com(self):
        matrix = torch.randn(3, 3)
        rotation, _ = torch.linalg.qr(matrix)
        time = torch.tensor([0.2, 0.7])
        sigma = self.sde.marginal_parameters(time)[1]
        with torch.no_grad():
            original = self.model(self.x, self.aa, time, sigma)
            rotated = self.model(self.x @ rotation.T + 7.0, self.aa, time, sigma)
        self.assertTrue(torch.allclose(rotated, original @ rotation.T, atol=3e-5, rtol=3e-5))
        self.assertLess(float(rotated.mean(dim=1).abs().max()), 1e-6)

    def test_loss_and_sampling(self):
        loss = training_loss(self.model, self.sde, self.x, self.aa)
        self.assertTrue(torch.isfinite(loss))
        samples = sample_scaled(self.model, self.sde, self.aa, count=3, batch_size=2, steps=20, sampler="reverse_sde", seed=7, time_grid="uniform")
        self.assertEqual(samples.shape, (3, self.n, 3))
        self.assertTrue(np.isfinite(samples).all())
        np.testing.assert_allclose(samples.mean(axis=1), 0.0, atol=2e-5)
        flow_samples = sample_scaled(self.model, self.sde, self.aa, count=2, batch_size=2, steps=20, sampler="probability_flow", seed=8, time_grid="uniform")
        self.assertEqual(flow_samples.shape, (2, self.n, 3))
        self.assertTrue(np.isfinite(flow_samples).all())

    def test_geometric_reverse_sde_matches_delta_endpoint(self):
        time = torch.tensor([self.sde.eps])
        exact_sigma = float(self.sde.marginal_parameters(time)[1].item())
        for steps in (250, 1000):
            samples = sample_scaled(
                DeltaTargetScore(), self.sde, self.aa, count=256, batch_size=64, steps=steps,
                sampler="reverse_sde", seed=192, final_denoise=False, time_grid="geometric",
            )
            rms = float(np.sqrt(np.mean(samples**2)))
            self.assertLess(
                abs(rms - exact_sigma), 2e-4,
                f"Geometric reverse VP-SDE endpoint error at {steps} steps: RMS={rms}, exact={exact_sigma}",
            )

    def test_geometric_reverse_sde_preserves_zero_com_mixture(self):
        amplitude = 2.0
        score = ZeroCOMMixtureScore(self.sde, self.n, amplitude)
        samples = sample_scaled(
            score, self.sde, self.aa, count=512, batch_size=64, steps=250,
            sampler="reverse_sde", seed=7123, final_denoise=False, time_grid="geometric",
        )
        pattern = score.pattern.cpu().numpy()
        coordinate = np.mean(samples * pattern, axis=(1, 2))
        residual = samples - coordinate[:, None, None] * pattern
        mode_rms = float(np.sqrt(np.mean(coordinate**2)))
        residual_rms = float(np.sqrt(np.mean(residual**2)))
        positive_fraction = float(np.mean(coordinate > 0))
        self.assertAlmostEqual(mode_rms, amplitude, delta=0.02)
        self.assertLess(residual_rms, 0.002)
        self.assertAlmostEqual(positive_fraction, 0.5, delta=0.05)

    def test_autocast_score_matching_forward_and_backward(self):
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            loss = training_loss(self.model, self.sde, self.x, self.aa)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for parameter in self.model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_observables(self):
        observed = compute_observables(self.x.numpy(), contact_cutoff_nm=0.8, min_sequence_separation=3, chunk_size=1)
        self.assertEqual(observed["rg"].shape, (2,))
        self.assertEqual(observed["contacts"].shape, (2,))
        self.assertTrue(np.isfinite(observed["pair_distance_mean"]).all())
        with self.assertRaisesRegex(ValueError, "three residues"):
            compute_observables(np.zeros((2, 2, 3), dtype=np.float32), min_sequence_separation=1)

    def test_time_grids_and_edge_cache(self):
        geometric = integration_time_grid(self.sde, 250, "geometric")
        uniform = integration_time_grid(self.sde, 250, "uniform")
        for grid in (geometric, uniform):
            self.assertEqual(grid.shape, (251,))
            self.assertAlmostEqual(grid[0], self.sde.T)
            self.assertAlmostEqual(grid[-1], self.sde.eps)
            self.assertTrue(np.all(np.diff(grid) < 0))
        self.assertLess(geometric[-2] - geometric[-1], uniform[-2] - uniform[-1])
        first = self.model.edges(2, self.n, self.device)
        second = self.model.edges(2, self.n, self.device)
        self.assertIs(first[0], second[0])
        self.assertIs(first[2], second[2])

    def test_threshold_definition_is_authoritative(self):
        thresholds = {"contact_cutoff_nm": 0.7, "min_sequence_separation": 8}
        self.assertEqual(resolve_contact_definition(thresholds), (0.7, 8))
        with self.assertRaisesRegex(ValueError, "cutoff mismatch"):
            resolve_contact_definition(thresholds, requested_cutoff=0.8)
        with self.assertRaisesRegex(ValueError, "separation mismatch"):
            resolve_contact_definition(thresholds, requested_separation=12)
        with self.assertRaisesRegex(ValueError, "missing contact definitions"):
            resolve_contact_definition({"contact_cutoff_nm": 0.8})

    def test_evaluate_rejects_mismatched_threshold_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            coords = np.random.default_rng(4).normal(size=(4, 4, 3)).astype(np.float32)
            for name in ("sample.npz", "reference.npz"):
                np.savez(root / name, coords=coords)
            thresholds = {
                "contact_cutoff_nm": 0.8,
                "min_sequence_separation": 3,
                "n_residues": 4,
                "contact_upper_thresholds": {"p95": 1.0},
                "rg_lower_thresholds_nm": {"p5": 0.1},
            }
            threshold_path = root / "thresholds.json"
            threshold_path.write_text(json.dumps(thresholds), encoding="utf-8")
            argv = [
                "evaluate", "--samples", str(root / "sample.npz"),
                "--reference", str(root / "reference.npz"),
                "--thresholds", str(threshold_path), "--output", str(root / "out"),
                "--min-sequence-separation", "12",
            ]
            with patch.object(sys, "argv", argv), self.assertRaisesRegex(ValueError, "separation mismatch"):
                evaluate_main()

    def test_energy_count_checked_after_sample_glob(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample_dir = root / "samples"
            sample_dir.mkdir()
            coords = np.zeros((4, 4, 3), dtype=np.float32)
            for name in ("a.npz", "b.npz"):
                np.savez(sample_dir / name, coords=coords)
            argv = [
                "evaluate", "--samples", str(sample_dir / "*.npz"),
                "--reference", "unused.npz", "--thresholds", "unused.json",
                "--output", str(root / "out"), "--generated-energy", "one_energy.npz",
            ]
            with patch.object(sys, "argv", argv), self.assertRaisesRegex(ValueError, "expanded sample"):
                evaluate_main()

    def test_resume_configuration_validation(self):
        checkpoint = {
            "model_config": {"hidden_dim": 24, "layers": 2},
            "sde_config": {"beta_min": 0.1, "beta_max": 20.0, "T": 1.0, "eps": 1e-5},
            "coordinate_scale": 1.25,
            "sequence": "ACDEFGHI",
            "n_residues": 8,
        }
        arguments = (checkpoint["model_config"], checkpoint["sde_config"], 1.25, "ACDEFGHI", 8)
        validate_resume_checkpoint(checkpoint, *arguments)
        bad_sde = dict(checkpoint)
        bad_sde["sde_config"] = {**checkpoint["sde_config"], "beta_max": 19.0}
        with self.assertRaisesRegex(ValueError, "VP-SDE"):
            validate_resume_checkpoint(bad_sde, *arguments)
        with self.assertRaisesRegex(ValueError, "coordinate scale"):
            validate_resume_checkpoint({**checkpoint, "coordinate_scale": 1.5}, *arguments)

    def test_resume_rng_states_are_restored_on_cpu(self):
        class MappedState:
            """Stand-in for a byte tensor remapped to a non-CPU device."""

            def __init__(self, value):
                self.value = value
                self.cpu_calls = 0

            def detach(self):
                return self

            def cpu(self):
                self.cpu_calls += 1
                return self.value.clone()

        rng = np.random.default_rng(991)
        mapped_cpu = MappedState(torch.get_rng_state())
        mapped_cuda = MappedState(torch.get_rng_state())
        states = {
            "python": random.getstate(),
            "numpy_generator": rng.bit_generator.state,
            "torch_cpu": mapped_cpu,
            "torch_cuda": [mapped_cuda],
        }
        with (
            patch("asyn_vpsde.train.torch.set_rng_state") as set_cpu,
            patch("asyn_vpsde.train.torch.cuda.is_available", return_value=True),
            patch("asyn_vpsde.train.torch.cuda.set_rng_state_all") as set_cuda,
        ):
            restore_rng_states(states, rng)

        restored_cpu = set_cpu.call_args.args[0]
        restored_cuda = set_cuda.call_args.args[0][0]
        for restored in (restored_cpu, restored_cuda):
            self.assertIsInstance(restored, torch.Tensor)
            self.assertEqual(restored.device.type, "cpu")
            self.assertEqual(restored.dtype, torch.uint8)
        torch.testing.assert_close(restored_cpu, mapped_cpu.value)
        torch.testing.assert_close(restored_cuda, mapped_cuda.value)
        self.assertEqual(mapped_cpu.cpu_calls, 1)
        self.assertEqual(mapped_cuda.cpu_calls, 1)

    def test_autocorrelation_is_not_capped_at_n_over_ten(self):
        values = np.arange(1000, dtype=float)
        self.assertGreater(integrated_autocorrelation_time(values), 100.0)

    def test_energy_stride_must_be_positive(self):
        argv = [
            "energy", "--coordinates", "x.npz", "--topology", "x.pdb",
            "--force-field", "ff.xml", "--output", "out.npz", "--stride", "0",
        ]
        with patch.object(sys, "argv", argv), self.assertRaisesRegex(ValueError, "positive"):
            energy_main()


if __name__ == "__main__":
    unittest.main()
