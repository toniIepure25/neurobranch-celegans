import pathlib

p = pathlib.Path('tests/test_observation_pole_convention.py')
t = p.read_text(encoding='utf-8')
old = """    ratio = Sdyn1 / Sdyn0
    want = 1.0 / (np.abs(1.0 - z) ** 2)
    for i in range(len(z)):
        assert np.allclose(ratio[i], want[i] * np.ones((N, N)), rtol=1e-10, atol=1e-12), (i, ratio[i], want[i])"""
new = """    want = 1.0 / (np.abs(1.0 - z) ** 2)
    # the model is diagonal here, so compare on the diagonal only (off-diagonal entries are 0/0)
    for i in range(len(z)):
        got = np.diag(Sdyn1[i]) / np.diag(Sdyn0[i])
        assert np.allclose(got, want[i] * np.ones(N), rtol=1e-10, atol=1e-12), (i, got, want[i])"""
assert old in t, 'anchor not found'
p.write_text(t.replace(old, new), encoding='utf-8')
print('patched integrator-factor assertion')
