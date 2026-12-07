import pathlib

p = pathlib.Path('tests/test_observation_pole_convention.py')
t = p.read_text(encoding='utf-8')
old = """    assert abs(abs(1.0 - z[0]) ** 2) < 1e-12
    assert np.max(np.abs(S[0])) > 1e6, np.max(np.abs(S[0]))"""
new = """    assert abs(abs(1.0 - z[0]) ** 2) < 1e-12
    # The division by zero gives a non-finite matrix at w = 0 (and the Hermitian symmetrisation turns inf into
    # nan). That is exactly why this configuration has no stationary initialisation and cannot be scored in the
    # time domain -- the property V3's F0 baseline did not advertise.
    assert not np.isfinite(S[0]).all(), S[0]"""
assert old in t, 'anchor not found'
p.write_text(t.replace(old, new), encoding='utf-8')
print('patched unit-root assertion')
