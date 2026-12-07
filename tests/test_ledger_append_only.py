"""Tests for the append-only ledger (V5 integrity requirement E).

These are the regression tests V4 never had: the manifest generator must not be able to delete evidence. Run with
`python tests/test_ledger_append_only.py` (no pytest dependency required) or under pytest.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEDGER_PATH = HERE.parents[1] / '.research' / 'neurobranch-v5' / 'tools' / 'ledger.py'


def _load():
    spec = importlib.util.spec_from_file_location('v5ledger', LEDGER_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['v5ledger'] = mod
    spec.loader.exec_module(mod)
    return mod


def _rec(eid, **kw):
    base = {'evidence_id': eid, 'kind': 'test', 'phase': '0', 'question': 'q', 'result_summary': 'r'}
    base.update(kw)
    return base


def test_append_never_rewrites():
    L = _load()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / 'ledger.jsonl'
        for i in range(3):
            L.append(_rec(f'E{i}'), p)
        before = p.read_bytes()
        L.append(_rec('E3'), p)
        after = p.read_bytes()
        assert after.startswith(before), 'append-only violated: earlier bytes changed'
        assert len(L.read(p)) == 4


def test_duplicate_id_is_refused():
    L = _load()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / 'ledger.jsonl'
        L.append(_rec('E1'), p)
        try:
            L.append(_rec('E1'), p)
        except ValueError:
            return
        raise AssertionError('duplicate evidence_id was accepted')


def test_verify_detects_deletion():
    L = _load()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / 'ledger.jsonl'
        for i in range(4):
            L.append(_rec(f'E{i}'), p)
        rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        p.write_text(''.join(json.dumps(r) + '\n' for r in rows[:2] + rows[3:]))
        v = L.verify(p)
        assert not v['ok'], 'verify accepted a ledger with a deleted record'


def test_manifest_writer_cannot_silently_truncate():
    """Reproduces the V4 failure: a writer that rewrites the ledger must be caught by check_unchanged."""
    L = _load()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / 'ledger.jsonl'
        for i in range(5):
            L.append(_rec(f'E{i}'), p)
        expected = L.sha256(p)

        def bad_manifest_writer():
            # exactly what write_manifest_v4.py did: rebuild from a static list
            p.write_text(json.dumps(_rec('E0')) + '\n')

        bad_manifest_writer()
        try:
            L.check_unchanged(p, expected)
        except RuntimeError:
            return
        raise AssertionError('check_unchanged did not detect the truncation')


def test_reconstructed_entries_are_labelled():
    L = _load()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / 'ledger.jsonl'
        r = L.append(_rec('R1', provenance='reconstructed'), p)
        assert r['provenance'] == 'reconstructed'
        v = L.verify(p)
        assert v['ok']


if __name__ == '__main__':
    fns = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for fn in fns:
        fn()
        print(f'PASS {fn.__name__}')
    print(f'{len(fns)} passed')
