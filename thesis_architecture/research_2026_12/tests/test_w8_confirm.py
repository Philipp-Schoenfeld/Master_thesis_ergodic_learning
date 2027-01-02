import csv
import datetime as dt
import hashlib
import json

import numpy as np
import pytest

from research_2026_12 import w8_confirm as c


def test_amended_design_waits_for_a_final_clock_decision(tmp_path, monkeypatch):
    sel = c.full.load_selection(c.full.DEFAULT_SELECTION)
    jobs = c.full.jobs(sel, tmp_path)
    limit = dt.datetime.fromisoformat(sel['cutoff']['BB2'])
    after = limit + dt.timedelta(seconds=1)
    times = {(j['candidate'], j['seed']): limit for j in jobs}
    monkeypatch.setattr(c.full, 'trained_at', lambda j: times[j['candidate'], j['seed']])
    assert c.confirmation_jobs(sel, jobs, now=limit) == (jobs, [])
    times['BB2', 44] = None
    with pytest.raises(ValueError, match='still pending'):
        c.confirmation_jobs(sel, jobs, now=limit)
    for finish in (None, after):
        times['BB2', 44] = finish
        eligible, late = c.confirmation_jobs(sel, jobs, now=after)
        assert late == ['BB2'] and eligible == jobs[:6]
    with pytest.raises(ValueError, match='both comparisons'):
        c.confirmation_jobs(sel, jobs[:6], now=after)
    times['CE4', 42] = None
    with pytest.raises(ValueError, match='VAL only'):
        c.confirmation_jobs(sel, jobs, now=after)


def test_paired():
    shapes = list(map(str, range(25)))
    names = ['BB0', 'BB1', 'BB2', 'BB3']
    panels = {(name, s): [dict(shape=t, **dict.fromkeys(c.METRICS, (1+int(t))*(s-41)*scale))
                         for t in (shapes if s == 43 else reversed(shapes))]
              for name, scale in zip(names, (1, .5, 1, 2)) for s in c.full.SEEDS}
    units = c.unit_means(panels, names, shapes)
    np.testing.assert_array_equal(units['BB0'][:, 0], np.arange(1, 26)*2)
    refs = dict.fromkeys(c.FROZEN, units['BB0'])
    out = c.comparisons(units, refs, n_boot=50)
    family = [r for r in out if r['p_holm'] != '']
    assert len(family) == 3 and family[0]['p_holm'] == 3 * family[0]['p']
    assert family[1]['p_holm'] == 1 and family[0]['wins'] == 25
    assert family[0]['lo'] == family[0]['hi'] == .5
    assert [r['candidate'] for r in out if r['downstream']] == ['BB1']
    late = c.comparisons({n: units[n] for n in ('BB0', 'BB1')}, n_boot=50, incomplete=['BB2'])
    family = {r['candidate']: r for r in late if r['p_holm'] != ''}
    assert set(family) == {'BB1', 'BB2'}
    assert family['BB1']['p_holm'] == min(1, 2 * family['BB1']['p']) > family['BB1']['p']
    assert family['BB2']['p_holm'] == 1 and family['BB2']['status'] == 'incomplete_at_cutoff'
    assert all(set(r) == set(late[0]) for r in late)
    with pytest.raises(ValueError, match='both'):
        c.comparisons(units, n_boot=50, incomplete=['BB2'])
    panels['BB0', 42][0] = panels['BB0', 42][1]
    with pytest.raises(ValueError, match='duplicate'):
        c.unit_means(panels, names, shapes)
    panels.pop(('BB1', 42))
    with pytest.raises(ValueError, match='incomplete'):
        c.unit_means(panels, names, shapes)


def test_panel(tmp_path):
    root = tmp_path / 'BB0-s42'
    folder = root / 'eval' / f'CONF25_full_{c.WEIGHT}'
    folder.mkdir(parents=True)
    (root / 'snapshots').mkdir()
    snap = root / 'snapshots' / 'u119880.pt'
    snap.write_bytes(b'weights')
    grids = {str(i): str(i) for i in range(25)}
    job = dict(run_dir=str(root), run_name=root.name, candidate='BB0', seed=42, reference=None)
    train = dict(candidate='BB0', recipe=dict(seed=42))
    cfg = dict(candidate='BB0', run=root.name, grids=grids, train_fingerprint='abc',
               n_shapes=25, protocol='full', shape_set='CONF25', weights=c.WEIGHT, n_cand=16,
               steps=16, cfg=2.0, pairing='stageA: starts seed 42, particles 100+i, x0 1000+i')
    for path, config in [(root, train), (folder, cfg)]:
        (path / 'manifest.json').write_text(json.dumps(dict(identity=dict(config=config), fingerprint='abc')))
    rows = [dict(shape=t, candidate='BB0', run=root.name, weights=c.WEIGHT, shape_set='CONF25',
                 sample_steps=16, early_iters=25, final_iters=200, snapshot=119880, **dict.fromkeys(c.METRICS, 1),
                 snapshot_sha16=hashlib.sha256(b'weights').hexdigest()[:16]) for t in grids]
    with (folder / 'rows.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    assert len(c.read_panel(job, grids)) == 25
    with pytest.raises(ValueError, match='training'):
        c.read_panel(dict(job, seed=43), grids)
    with pytest.raises(ValueError, match='incompatible'):
        c.read_panel(job, dict(grids, extra='wrong'))
    # Different length: file_sha256 caches per (path, size, mtime) and two writes can share a clock tick.
    snap.write_bytes(b'changed weights')
    with pytest.raises(ValueError, match='snapshot'):
        c.read_panel(job, grids)
