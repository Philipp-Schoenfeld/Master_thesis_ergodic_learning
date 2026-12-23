"""Reviewer probes for #115: silent acceptance tests that the author's suite does not contain."""
import copy, csv, json, pathlib, sys
sys.path.insert(0, 'thesis_architecture')
from research_2026_12 import w8_full_budget as fb
from research_2026_12.w8 import eval_w8 as ev
sel = dict(frozen=True, seeds=[42,43,44], candidates=[dict(candidate='BB0'), dict(candidate='BB2'),
      dict(candidate='BB7', lr=3e-5), dict(candidate='CE1', reference='BB2')])
ref = dict(frozen=True, reference='BB2', rescue_replaced=['BB7'])
summ = dict(reference='BB2', status='complete', missing=[], rescue_missing=[], locked_missing=['TR1'], rescue_replaced=[])
def rejected(f, *a, **k):
    try: f(*a, **k)
    except Exception as e: return type(e).__name__ + ': ' + str(e)[:90]
    return '*** ACCEPTED ***'
print('valid selection:', rejected(fb.verify_screen, sel, ref, summ))
def mut(fn):
    s, r, m = copy.deepcopy((sel, ref, summ)); fn(s, r, m)
    def both(): fb.validate_selection(s); fb.verify_screen(s, r, m)
    return rejected(both)
print('winner without lr      ', mut(lambda s,r,m: s['candidates'][2].pop('lr')))
print('lr without rescue win  ', mut(lambda s,r,m: s['candidates'][1].update(lr=3e-5)))
print('axis variant other R   ', mut(lambda s,r,m: s['candidates'][3].update(reference='BB6')))
print('other lr value         ', mut(lambda s,r,m: s['candidates'][2].update(lr=5e-5)))
print('pending rescue         ', mut(lambda s,r,m: m.update(rescue_missing=['CE1'])))
print('R frozen differently   ', mut(lambda s,r,m: m.update(reference='BB6')))
print('SYS1 needed, not listed', mut(lambda s,r,m: m.update(sys1_needed=True, sys1_components=['CE1','GF1'])))
for j in fb.jobs(sel, resolve=True):
    if j['candidate'] in ('BB2','BB7'):
        print(j['run_name'], j['lr'], j['mode'], j['train_args'][1], pathlib.Path(j['run_dir']).parent.name)
        for a in j['eval_args']: assert pathlib.Path(ev.parse_args(a[2:]).run_dir) == pathlib.Path(j['run_dir'])
# every real panel of every finished screening run must pass the checker unchanged, and mutations must fail
expected = {n for n, _ in ev.load_shapes('VAL', 25)}
ok = 0
for root in [*sorted((fb.KONTEXT/'runs/w8').glob('BB*-s42')), fb.KONTEXT/'runs/w8_rescue/BB7-s42-lr3e-5']:
    job = dict(candidate=root.name[:3], run_name=root.name, reference=None)
    for proto, red, steps in (('full', False, ev.LATE_SNAPSHOTS), ('reduced', True, (1998,3996,6660,*ev.LATE_SNAPSHOTS))):
        p = root/f'eval/VAL_{proto}_raw/rows.csv'
        if not p.is_file(): continue
        rows = list(csv.DictReader(open(p, encoding='utf-8', newline='')))
        for s in steps:
            fb.validate_panel([r for r in rows if int(r['snapshot']) == s], job, 'raw', expected, step=s, reduced=red); ok += 1
print('real panels accepted:', ok)
panel = [r for r in rows if int(r['snapshot']) == 13320]
chk = lambda pn, **k: rejected(fb.validate_panel, pn, job, k.pop('w','raw'), expected, step=13320, reduced=k.pop('red',True))
print('missing shape  ', chk(panel[:-1])); print('duplicate shape', chk(panel[:-1]+panel[:1]))
print('wrong weights  ', chk(panel, w='ema0.9999')); print('reduced as full', chk(panel, red=False))
print('standard run as rescue', chk([dict(r, run='BB7-s42') for r in panel]))
print('4 steps        ', chk([dict(panel[0], sample_steps='4')]+panel[1:])); print('nan            ', chk([dict(panel[0], q_e_arc_it25='nan')]+panel[1:]))
