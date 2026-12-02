#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python -m unittest discover -s tests -t . -v
python -m asyn_vpsde.synthetic --output smoke_data --frames 32 --residues 16
python -m asyn_vpsde.train --config configs/smoke.yaml --device cpu --output-dir smoke_run
python -m asyn_vpsde.train --config configs/smoke.yaml --device cpu --output-dir smoke_run --steps 6 --resume smoke_run/latest.pt
python -m asyn_vpsde.train --config configs/smoke.yaml --device cpu --output-dir smoke_full_run --steps 6
python -m asyn_vpsde.validate --checkpoint-dir smoke_run --reference smoke_data/replica_5.npz --samples 8 --steps 20 --batch-size 2 --device cpu
python -m asyn_vpsde.make_thresholds --inputs smoke_data/replica_1.npz smoke_data/replica_2.npz smoke_data/replica_3.npz smoke_data/replica_4.npz smoke_data/replica_5.npz --output smoke_results/tail_thresholds.json --min-sequence-separation 4
python -m asyn_vpsde.sample --checkpoint smoke_run/selected.pt --count 8 --steps 20 --batch-size 2 --output smoke_results/generated_seed1.npz --device cpu
python -m asyn_vpsde.evaluate --samples smoke_results/generated_seed1.npz --reference smoke_data/replica_6.npz --thresholds smoke_results/tail_thresholds.json --output smoke_results/final_eval --min-sequence-separation 4 --bootstrap 10
python -m asyn_vpsde.audit_md --inputs 'smoke_data/replica_*.npz' --output smoke_results/md_audit --min-sequence-separation 4
python - <<'PY'
from pathlib import Path
import torch
from asyn_vpsde.score_interface import VPScoreAdapter

adapter = VPScoreAdapter('smoke_run/selected.pt', device='cpu')
z = torch.randn(2, 16, 3)
z -= z.mean(dim=1, keepdim=True)
scaled_score = adapter.score_scaled(z, 0.4)
physical_score = adapter.score_physical(z * adapter.coordinate_scale, 0.4)
torch.testing.assert_close(physical_score, scaled_score / adapter.coordinate_scale, atol=2e-5, rtol=2e-5)

import json
import numpy as np
records = [json.loads(line) for line in Path('smoke_run/training_log.jsonl').read_text().splitlines()]
assert any('validation_loss_raw' in record and 'validation_loss_ema' in record for record in records)
with np.load('smoke_results/generated_seed1.npz') as generated:
    assert str(generated['time_grid']) == 'uniform'
summary = json.loads(Path('smoke_results/final_eval/evaluation_summary.json').read_text())
assert summary['contact_definition']['min_sequence_separation'] == 4
assert summary['contact_definition']['n_residues'] == 16

full = torch.load('smoke_full_run/latest.pt', map_location='cpu', weights_only=True)
resumed = torch.load('smoke_run/latest.pt', map_location='cpu', weights_only=True)
for key in ('model_state', 'raw_model_state'):
    for name in full[key]:
        torch.testing.assert_close(resumed[key][name], full[key][name], rtol=0.0, atol=0.0)
assert resumed['rng_states']['numpy_generator'] == full['rng_states']['numpy_generator']
torch.testing.assert_close(resumed['rng_states']['torch_cpu'], full['rng_states']['torch_cpu'], rtol=0.0, atol=0.0)
for index, state in full['optimizer_state']['state'].items():
    other = resumed['optimizer_state']['state'][index]
    for key, value in state.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(other[key], value, rtol=0.0, atol=0.0)
        else:
            assert other[key] == value

required = [
    Path('smoke_run/selected.pt'),
    Path('smoke_results/generated_seed1.npz'),
    Path('smoke_results/final_eval/evaluation_summary.json'),
    Path('smoke_results/final_eval/ensemble_comparison.png'),
    Path('smoke_results/md_audit/md_audit.json'),
]
missing = [str(path) for path in required if not path.is_file()]
if missing:
    raise SystemExit(f'Missing smoke-test outputs: {missing}')
print('SMOKE TEST PASSED: VP-SDE training, selection, SDE sampling, score interface, evaluation, and MD audit completed.')
PY
