import json

from research_2026_12 import archive_to_g as ag


def _tree(root):
    (root / 'proj' / 'res' / 'sub').mkdir(parents=True)
    (root / 'proj' / 'res' / 'a.bin').write_bytes(b'a' * 1000)
    (root / 'proj' / 'res' / 'sub' / 'b.bin').write_bytes(b'b' * 10)
    (root / 'proj' / 'z.zip').write_bytes(b'zip')
    (root / 'dest').mkdir()
    return root / 'proj', root / 'dest'


def test_move_dir_and_file_with_pointer(tmp_path):
    proj, dest = _tree(tmp_path)
    assert ag.main(['res', 'z.zip', '--root', str(proj), '--dest_root', str(dest), '--reserve_gb', '0']) == 0
    assert (dest / 'res' / 'a.bin').read_bytes() == b'a' * 1000
    assert (dest / 'res' / 'sub' / 'b.bin').read_bytes() == b'b' * 10
    assert (dest / 'z.zip').read_bytes() == b'zip'
    assert not (proj / 'res' / 'a.bin').exists() and not (proj / 'z.zip').exists()
    ptr = json.loads((proj / 'res' / ag.POINTER).read_text(encoding='utf-8'))
    assert {f['file'] for f in ptr['moved'][0]['files']} == {'res/a.bin', 'res/sub/b.bin'}
    assert (proj / ag.POINTER).exists()  # pointer for the single file sits in its parent


def test_conflict_never_overwrites_and_keeps_source(tmp_path):
    proj, dest = _tree(tmp_path)
    (dest / 'res').mkdir()
    (dest / 'res' / 'a.bin').write_bytes(b'other')
    assert ag.main(['res', '--root', str(proj), '--dest_root', str(dest), '--reserve_gb', '0']) == 1
    assert (dest / 'res' / 'a.bin').read_bytes() == b'other'
    assert (proj / 'res' / 'a.bin').exists() and (proj / 'res' / 'sub' / 'b.bin').exists()


def test_dry_run_and_reserve_touch_nothing(tmp_path):
    proj, dest = _tree(tmp_path)
    assert ag.main(['res', '--root', str(proj), '--dest_root', str(dest), '--dry_run']) == 0
    assert ag.main(['res', '--root', str(proj), '--dest_root', str(dest), '--reserve_gb', '1e9']) == 0
    assert (proj / 'res' / 'a.bin').exists() and not any(dest.iterdir())
