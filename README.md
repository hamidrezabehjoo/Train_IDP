# α-Synuclein continuous VP-SDE pipeline

Runnable score-based generative model for six coarse-grained MD replicas. This version removes the discrete DDPM/DDIM implementation and uses a continuous variance-preserving SDE throughout training, sampling, checkpointing, and the external score interface.

## Implemented pipeline

1. DCD/XTC/TRR conversion to NumPy coordinates using optional MDTraj.
2. Replica-disjoint splitting: replicas 1–4 train, replica 5 validation, replica 6 locked test.
3. Full-graph E(3)-equivariant score network in zero-centre-of-mass coordinates.
4. Continuous VP-SDE denoising score matching with a linear beta schedule.
5. Reverse-time Euler–Maruyama SDE sampling on a validated geometric time grid; optional probability-flow ODE sampling and reproducible uniform spacing.
6. EMA checkpoints, configuration-checked state/RNG-exact resume, validation-based checkpoint selection, and three-seed workflows.
7. Compact-tail, contact-map, pair-distance, autocorrelation, and block-bootstrap evaluation.
8. Optional Mpipi-GG energy evaluation using your OpenMM topology and XML files.
9. A direct `VPScoreAdapter` exposing scaled and physical-coordinate scores.

The package does not implement H-PID or provide a normalized proposal density.

## 1. VP-SDE definition

In scaled, zero-COM coordinates \(z\), the forward process is

\[
dz_t=-\frac12\beta(t)z_t\,dt+\sqrt{\beta(t)}\,dW_t,
\qquad 0<t\leq T=1,
\]

with

\[
\beta(t)=\beta_{\min}+t(\beta_{\max}-\beta_{\min}),
\qquad \beta_{\min}=0.1,\quad \beta_{\max}=20.
\]

Define

\[
B(t)=\beta_{\min}t+\frac12(\beta_{\max}-\beta_{\min})t^2,
\qquad m(t)=e^{-B(t)/2},
\qquad \sigma(t)=\sqrt{1-e^{-B(t)}}.
\]

The perturbation kernel is

\[
z_t=m(t)z_0+\sigma(t)\epsilon,
\qquad \epsilon\sim\mathcal N(0,I),
\]

projected onto the zero-COM subspace. The network returns the continuous-time marginal score

\[
s_\theta(z_t,t)\approx\nabla_{z_t}\log q_t(z_t).
\]

Training samples \(t\) uniformly from `[eps,T]` and minimizes denoising score matching with \(\lambda(t)=\sigma(t)^2\):

\[
\mathcal L=
\mathbb E\left[\left\|\sigma(t)s_\theta(z_t,t)+\epsilon\right\|^2\right].
\]

The raw equivariant head is noise-normalized for numerical stability, but the model's returned tensor is always the score, not a discrete noise prediction.

## 2. Installation

Run commands from the project root. A CUDA-capable PyTorch build is recommended for the 140-residue model.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[trajectory,energy]'
```

The optional extras install MDTraj and OpenMM. The core requires NumPy, SciPy, Matplotlib, PyYAML, and **PyTorch 2.3 or newer**.

## 3. Mechanical and mathematical smoke test

```bash
bash scripts/run_smoke_test.sh
```

The test covers:

- E(3) equivariance and translation invariance;
- analytical VP marginal identities;
- finite score-matching loss;
- autocast score-matching forward/backward with finite gradients for every active model parameter;
- reverse-SDE and probability-flow integration;
- quantitative endpoint accuracy at 250 and 1000 steps with the exact score of a VP-noised point mass;
- mode preservation and endpoint noise for an analytic zero-COM two-mode target;
- fresh training and state/RNG-exact resume, with bitwise weight comparison on CPU;
- rejection of mismatched threshold definitions and wildcard/energy-count errors;
- scaled/physical score-interface consistency.

The synthetic four-step training run tests mechanics only, not molecular sample quality.

## 4. Convert MD replicas

Canonical NPZ files contain `coords` with shape `[frames,140,3]`, in nm. Use one file per complete replica.

For a one-bead-per-residue Mpipi-GG topology:

```bash
mkdir -p data
for r in 1 2 3 4 5 6; do
  python -m asyn_vpsde.convert_mdtraj \
    --topology topology.pdb \
    --trajectory "replica_${r}.dcd" \
    --output "data/replica_${r}.npz" \
    --selection all \
    --expected-residues 140
done
```

For atomistic Cα coordinates, replace `--selection all` with `--selection 'name CA'`.

Direct NumPy conversion is also sufficient:

```python
import numpy as np
# xyz: [frames, 140, 3], in nm
np.savez('data/replica_1.npz', coords=xyz)
```

## 5. Audit MD and freeze tail thresholds

During development, use replicas 1–5 only:

```bash
python -m asyn_vpsde.audit_md \
  --inputs data/replica_1.npz data/replica_2.npz data/replica_3.npz \
           data/replica_4.npz data/replica_5.npz \
  --output results/md_audit \
  --contact-cutoff-nm 0.8 \
  --min-sequence-separation 12

python -m asyn_vpsde.make_thresholds \
  --inputs data/replica_1.npz data/replica_2.npz data/replica_3.npz \
           data/replica_4.npz data/replica_5.npz \
  --output results/tail_thresholds.json \
  --contact-cutoff-nm 0.8 \
  --min-sequence-separation 12
```

The compactness statistic is the number of residue pairs satisfying `|i-j|>=12` and `distance<0.8 nm`. Thresholds are frozen from training/validation MD before examining replica 6. The JSON records the contact cutoff, sequence separation, residue count, and source files. Final evaluation takes these definitions from the JSON; optional CLI values are checked for agreement rather than silently substituted.

Training uses all stored frames with replica-balanced batches. Temporal correlation is handled through autocorrelation and block-bootstrap evaluation, not by observable-dependent reweighting of the MD distribution. The autocorrelation estimate has no silent `n/10` upper cap, and the bootstrap refuses fewer than four blocks instead of reporting a spuriously narrow interval.

## 6. Train and validate three seeds

The default `configs/asyn.yaml` specifies:

- 8 EGNN layers, hidden width 256;
- continuous VP-SDE with `beta_min=0.1`, `beta_max=20`, `T=1`, `eps=1e-5`;
- AdamW with learning rate `2e-4`, EMA decay `0.999`;
- 200k optimization steps and checkpoints at 50k, 100k, and 200k;
- reverse-SDE sampling with 1000 geometrically spaced integration steps; checkpoint selection uses 250 steps on the same grid.

The full-graph architecture has \(O(BN^2)\) edge activations per layer. GPU memory depends on the PyTorch build, autocast, and allocator; no unmeasured fixed memory budget is claimed. Reduce `--batch-size` if the target GPU cannot hold the chosen configuration.

```bash
for seed in 1 2 3; do
  python -m asyn_vpsde.train \
    --config configs/asyn.yaml \
    --seed "${seed}" \
    --output-dir "runs/asyn_vpsde_seed${seed}" \
    --device auto

  python -m asyn_vpsde.validate \
    --checkpoint-dir "runs/asyn_vpsde_seed${seed}" \
    --reference data/replica_5.npz \
    --samples 4096 \
    --steps 250 \
    --batch-size 16 \
    --device auto
done
```

Each run writes its complete resolved configuration and continuous SDE parameters into its checkpoints.

Checkpoint selection minimizes a fixed validation-ensemble score combining normalized Wasserstein discrepancies for Rg, end-to-end distance, and contacts; pair-distance and contact-map errors; and local bond-geometry error. The selected EMA checkpoint is copied to `selected.pt`.

### Resume

```bash
python -m asyn_vpsde.train \
  --config configs/asyn.yaml \
  --seed 1 \
  --output-dir runs/asyn_vpsde_seed1 \
  --steps 200000 \
  --resume runs/asyn_vpsde_seed1/latest.pt \
  --device auto
```

Resume enforces identical model, VP-SDE schedule, coordinate scale, sequence, residue count, data-file lists, and seed. New checkpoints store optimizer, AMP-scaler, Python, PyTorch/CUDA, and NumPy data-generator states so continuation does not replay the initial frames. Serialized RNG states are converted back to CPU byte tensors before restoration, including when the checkpoint was loaded with a CUDA map location. Older checkpoints lacking RNG or scaler state can be loaded only with an explicit warning and are not exact continuations. The smoke test verifies bitwise equality on CPU; bitwise equality on CUDA additionally requires deterministic kernels and is not claimed here.

## 7. Reverse-time SDE sampling

For reverse time \(dt<0\), the implemented reverse drift is

\[
\left[-\frac12\beta(t)z-\beta(t)s_\theta(z,t)\right]dt,
\]

with noise \(\sqrt{\beta(t)(-dt)}\,\epsilon\) for each backward step. The sampler integrates from `T` to `eps`, with an optional final Tweedie denoising step.

The production default is geometric spacing,
\[
t_j=T\left(\frac{\mathrm{eps}}{T}\right)^{j/N},\qquad j=0,\ldots,N,
\]
which resolves the small-noise endpoint without additional score evaluations. This choice is tested at both 250 and 1000 steps against exact analytic point-mass and zero-COM two-mode targets. Use `--time-grid uniform` only to reproduce the earlier integrator; the grid, step count, sampler, and denoising flag are recorded with generated samples and validation records.

```bash
mkdir -p results/generated
for seed in 1 2 3; do
  python -m asyn_vpsde.sample \
    --checkpoint "runs/asyn_vpsde_seed${seed}/selected.pt" \
    --count 8192 \
    --steps 1000 \
    --batch-size 16 \
    --sampler reverse_sde \
    --seed "$((9000 + seed))" \
    --output "results/generated/generated_seed${seed}.npz" \
    --device auto
done
```

For the deterministic probability-flow ODE:

```bash
python -m asyn_vpsde.sample \
  --checkpoint runs/asyn_vpsde_seed1/selected.pt \
  --count 8192 --steps 1000 --batch-size 16 \
  --sampler probability_flow \
  --output results/generated/generated_flow_seed1.npz
```

Use `--no-final-denoise` to return the state at `eps` without the final posterior-mean step.

## 8. Direct score interface

```python
import torch
from asyn_vpsde.score_interface import VPScoreAdapter

adapter = VPScoreAdapter('runs/asyn_vpsde_seed1/selected.pt', device='auto')

# Scaled zero-COM model coordinates z: [batch,140,3]
z = torch.randn(8, 140, 3, device=adapter.device)
z = z - z.mean(dim=1, keepdim=True)
score_z = adapter.score_scaled(z, time=0.3)

# Physical nm coordinates; includes the 1/coordinate_scale chain rule.
x_nm = z * adapter.coordinate_scale
score_x_nm = adapter.score_physical(x_nm, time=0.3)

beta = adapter.sde.beta(torch.tensor([0.3], device=adapter.device))
```

`score_scaled(z,t)` returns \(\nabla_z\log q_t(z)\). `score_physical(x,t)` returns \(\nabla_x\log q_t(x)\) in nm\(^{-1}\).

**Compatibility boundary:** this is the learned proposal's VP marginal score. It can be used directly only where a consumer requires this same \(q_t\), beta schedule, time orientation, and coordinate law. It is not automatically the H-PID bridge-marginal or weighted-state score.

## 9. Optional Mpipi-GG energies

Use the PDB and force-field XML that exactly define your system:

```bash
python -m asyn_vpsde.openmm_energy \
  --coordinates results/generated/generated_seed1.npz \
  --topology topology.pdb \
  --force-field mpipi_gg.xml \
  --output results/energies/generated_seed1.npz \
  --nonbonded-method nocutoff \
  --platform CPU
```

Run the same evaluator on held-out MD coordinates, optionally with `--stride`, before comparing energy distributions.

## 10. Final locked-replica evaluation

After model, schedule, checkpoint, sampler, and thresholds are frozen:

```bash
python -m asyn_vpsde.evaluate \
  --samples results/generated/generated_seed1.npz \
            results/generated/generated_seed2.npz \
            results/generated/generated_seed3.npz \
  --reference data/replica_6.npz \
  --thresholds results/tail_thresholds.json \
  --baseline-replicas data/replica_1.npz data/replica_2.npz data/replica_3.npz \
                      data/replica_4.npz data/replica_5.npz \
  --output results/final_evaluation \
  --contact-cutoff-nm 0.8 \
  --min-sequence-separation 12 \
  --bootstrap 200
```

The command writes `evaluation_summary.json`, `ensemble_comparison.png`, and per-seed observables. Contact definitions may be omitted from this command because the frozen threshold JSON is authoritative; if supplied, conflicting values raise an error. If OpenMM energies are available, pass one `--generated-energy` file per **expanded** sample ensemble and `--reference-energy` for the MD reference. Wildcard sample expansion occurs before this count is checked.

## Admission to later correction work

Before introducing H-PID, require:

1. valid local geometry and no systematic high-energy or steric collapse across three seeds;
2. reproducible global and microscopic ensemble structure relative to MD-replica variability;
3. nonzero, repeatable generated coverage of every predeclared compact-tail region;
4. no changes based on the locked test replica.

A decreasing score-matching loss alone is not ensemble validation. No real α-synuclein training result is included in this package.
