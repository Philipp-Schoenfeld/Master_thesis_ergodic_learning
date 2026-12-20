"""Tests for the W8 candidate registry, training CLI, leakage helper and architecture rules."""
from __future__ import annotations

import json
import pathlib
import re
import sys

import pytest
import torch

ARCH = pathlib.Path(__file__).resolve().parents[2]
if str(ARCH) not in sys.path:
    sys.path.insert(0, str(ARCH))

from research_2026_12.w8 import candidates as cands  # noqa: E402
from research_2026_12.w8 import data as w8data  # noqa: E402
from research_2026_12.w8 import train_w8  # noqa: E402

W8_DIR = ARCH / 'research_2026_12' / 'w8'
HAS_DB = w8data.DEFAULT_DB.exists()


@pytest.mark.parametrize('name', sorted(cands.CANDIDATES))
def test_param_count_matches_plan_and_init_is_deterministic(name):
    a = cands.build_model(name, 'cpu', seed=42)
    b = cands.build_model(name, 'cpu', seed=42)
    n = cands.count_params(a)
    assert abs(n - cands.CANDIDATES[name]['params_plan']) / cands.CANDIDATES[name]['params_plan'] < 0.03
    sa, sb = a.state_dict(), b.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    c = cands.build_model(name, 'cpu', seed=43).state_dict()
    assert not all(torch.equal(sa[k], c[k]) for k in sa)
    # The RFF matrix is redrawn from RFF_SEED, independent of the run seed (P1/P2 convention).
    key = 'particle_tokenizer.pos_enc.W'
    assert torch.equal(sa[key], c[key])


@pytest.mark.parametrize('name', ['BB0', 'BB2', 'BB3'])
def test_adaln_zero_output_is_zero_at_init(name):
    """adaLN-Zero / zero-initialized heads: the fresh network predicts a zero velocity."""
    m = cands.build_model(name, 'cpu', seed=0).eval()
    g = torch.Generator().manual_seed(0)
    x = torch.randn(3, 25, 2, generator=g)
    parts = torch.rand(3, 64, 3, generator=g)
    with torch.no_grad():
        v, _ = m(x, torch.rand(3, generator=g), parts, start=x[:, 0])
    assert v.abs().max().item() == 0.0


def test_no_global_average_pooling_in_w8_models():
    """Project rule: no token mean pooling (GAP) in W8 model code; only allowlisted means."""
    allowed = {('data.py', 'centroids = x.mean(dim=1, keepdim=True)')}
    pattern = re.compile(r'\.mean\(\s*(dim\s*=\s*)?(1|-2|\(1)')
    hits = []
    for path in sorted(W8_DIR.glob('*.py')):
        for line in path.read_text(encoding='utf-8').splitlines():
            if pattern.search(line) and (path.name, line.strip()) not in allowed:
                hits.append(f'{path.name}: {line.strip()}')
    assert not hits, hits


def test_leakage_helper_detects_identical_and_separates_distinct():
    from research_2026_12 import confirm_shapes as cs
    from research_2026_12.w8 import leakage
    defs = [(n, p) for n, _, _, p in cs.definitions()][:3]
    rows = leakage.nearest_train([defs[0]], defs[1:] + [('copy', defs[0][1])])
    assert rows[0][1] == 'copy' and rows[0][2] < leakage.LEAK_THRESHOLD
    rows = leakage.nearest_train([defs[0]], defs[1:])
    assert rows[0][2] > 0.1


def _ckpt_weights(run_dir):
    ck = torch.load(run_dir / 'checkpoint_last.pt', map_location='cpu', weights_only=True)
    return ck['cursor']['step'], ck['model_state_dict'], ck['ema_state_dicts']


@pytest.mark.skipif(not HAS_DB, reason='LM database not available')
def test_cli_resume_equals_uninterrupted_and_refuses_changed_config(tmp_path):
    common = ['--candidate', 'BB2', '--smoke', '--device', 'cpu', '--limit_rows', '8',
              '--out_root', str(tmp_path)]
    assert train_w8.main(common + ['--run_name', 'full', '--max_updates', '4']) == 0
    assert train_w8.main(common + ['--run_name', 'split', '--max_updates', '2']) == 0
    assert train_w8.main(common + ['--run_name', 'split', '--max_updates', '4', '--resume']) == 0
    sf, wf, ef = _ckpt_weights(tmp_path / 'full')
    ss, ws, es = _ckpt_weights(tmp_path / 'split')
    assert sf == ss == 4
    assert all(torch.equal(wf[k], ws[k]) for k in wf)
    assert all(torch.equal(ef[d][k], es[d][k]) for d in ef for k in ef[d])
    summary = json.loads((tmp_path / 'full' / 'summaries.jsonl').read_text().splitlines()[-1])
    for key in ('params', 's_update_median', 's_update_p90', 'infer_ms_median', 'clipped_fraction'):
        assert key in summary
    # A different recipe (seed) must not resume into the same directory.
    from fingerprint import IncompatibleResumeError
    with pytest.raises(IncompatibleResumeError):
        train_w8.main(common + ['--run_name', 'split', '--max_updates', '6', '--resume',
                                '--seed', '7'])
    # A fresh start into an existing run directory is refused.
    from fingerprint import RunDirExistsError
    with pytest.raises(RunDirExistsError):
        train_w8.main(common + ['--run_name', 'full', '--max_updates', '4'])
