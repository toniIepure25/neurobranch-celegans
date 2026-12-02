"""Add M16-M18 to complete the M00-M18 range.

* M16 per-neuron AR(2), no cross-neuron coupling.
* M17 latent switching linear dynamics (rSLDS-lite) in a PCA latent space.
* M18 kernel ridge (RBF) on the lagged window, direct multi-horizon heads.
"""

from __future__ import annotations

from pathlib import Path

EXTRA = Path("src/neurobranch/v2/models_extra.py")
MODELS = Path("src/neurobranch/v2/models.py")
BENCH = Path("src/neurobranch/v2/bench.py")

extra = EXTRA.read_text(encoding="utf-8")
extra = extra.replace('"""Additional V2 model family: M12-M15.', '"""Additional V2 model family: M12-M18.')
extra = extra.replace(
    "* M15 deep ensemble of the reduced HSD core (mixture-of-Gaussians predictive moments).\n",
    "* M15 deep ensemble of the reduced HSD core (mixture-of-Gaussians predictive moments).\n"
    "* M16 per-neuron AR(2) with no cross-neuron coupling.\n"
    "* M17 latent switching linear dynamics (rSLDS-lite) in a PCA latent space.\n"
    "* M18 kernel ridge regression with an RBF kernel, direct multi-horizon heads.\n",
)

appended = '''

# --------------------------------------------------------------------------------------
# M16: per-neuron AR(2), no cross-neuron coupling
# --------------------------------------------------------------------------------------


@dataclass
class PerNeuronAR2(Forecaster):
    """Independent AR(2) per neuron: the null hypothesis "coupling does not matter"."""

    name: str = "M16"
    family: str = "linear-univariate"
    task: str = "recursive"
    ridge: float = 1.0
    config: dict = field(default_factory=dict)

    def fit(self, sequences, horizons, seed=0):
        n = sequences[0].shape[1]
        self._n = n
        design, target = [], []
        for arr in sequences:
            arr = np.asarray(arr, dtype=np.float64)
            design.append(np.stack([arr[1:-1], arr[:-2]], axis=-1).reshape(-1, 2 * n))
            target.append(arr[2:])
        x = np.concatenate(design)
        y = np.concatenate(target)
        self._coef = np.zeros((n, 2))
        for j in range(n):
            cols = [2 * j, 2 * j + 1]
            a = x[:, cols]
            self._coef[j] = np.linalg.solve(a.T @ a + self.ridge * np.eye(2), a.T @ y[:, j])
        self._sigma = {}
        for h in horizons:
            resid = []
            for arr in sequences:
                arr = np.asarray(arr, dtype=np.float64)
                t = 3
                while t + int(h) < arr.shape[0]:
                    pred = self._rollout(arr[t - 2 : t], int(h))[:, -1]
                    resid.append(arr[t - 1 + int(h)] - pred[0])
                    t += max(int(h), 1) + 1
            r = np.concatenate(resid) if resid else np.zeros(n)
            self._sigma[h] = float(np.sqrt(np.mean(r**2)) + 1e-6)
        return self

    def _rollout(self, last2: np.ndarray, steps: int) -> np.ndarray:
        out = np.empty((last2.shape[0], steps, self._n), dtype=np.float64)
        x1 = np.array(last2[:, 1], dtype=np.float64)
        x2 = np.array(last2[:, 0], dtype=np.float64)
        for t in range(steps):
            nxt = x1 * self._coef[:, 0] + x2 * self._coef[:, 1]
            out[:, t] = nxt
            x2, x1 = x1, nxt
        return out

    def predict(self, past, horizon):
        mean = self._rollout(np.asarray(past[:, -2:, :], dtype=np.float64), int(horizon))[:, -1]
        return mean.astype(np.float32), np.full_like(mean, self._sigma[horizon], dtype=np.float32)

    def n_parameters(self) -> int:
        return int(2 * self._n)


# --------------------------------------------------------------------------------------
# M17: latent switching linear dynamics (rSLDS-lite)
# --------------------------------------------------------------------------------------


@dataclass
class LatentSwitching(Forecaster):
    """PCA latent + K Gaussian-gated VAR(1) modes fitted by soft EM, recursive decode."""

    name: str = "M17"
    family: str = "latent-switching"
    task: str = "recursive"
    latent_dim: int = 6
    n_modes: int = 2
    em_iters: int = 6
    ridge: float = 1.0
    config: dict = field(default_factory=dict)

    def fit(self, sequences, horizons, seed=0):
        n = sequences[0].shape[1]
        self._n = n
        stacked = np.concatenate([np.asarray(a, dtype=np.float64) for a in sequences])
        self._mean = stacked.mean(axis=0)
        centred = stacked - self._mean
        _, _, vt = np.linalg.svd(centred, full_matrices=False)
        d = min(int(self.latent_dim), vt.shape[0])
        self._basis = vt[:d].T  # [N, d]
        lat = [(np.asarray(a, dtype=np.float64) - self._mean) @ self._basis for a in sequences]

        x = np.concatenate([z[:-1] for z in lat])
        y = np.concatenate([z[1:] for z in lat])
        k = int(self.n_modes)
        rng = np.random.default_rng(seed)
        resp = rng.random((x.shape[0], k)) + 0.1
        resp /= resp.sum(axis=1, keepdims=True)
        aug = np.concatenate([x, np.ones((x.shape[0], 1))], axis=1)
        for _ in range(max(int(self.em_iters), 1)):
            experts, centres = [], []
            for j in range(k):
                w = np.sqrt(resp[:, j : j + 1])
                experts.append(_ridge(aug * w, y * w, self.ridge))
                centres.append((x * resp[:, j : j + 1]).sum(0) / max(resp[:, j].sum(), 1e-9))
            self._W = experts
            self._centres = np.stack(centres)
            d2 = ((x[:, None, :] - self._centres[None, :, :]) ** 2).sum(-1)
            sigma2 = max(float(np.median(d2)), 1e-6)
            logits = -d2 / (2.0 * sigma2)
            logits -= logits.max(axis=1, keepdims=True)
            resp = np.exp(logits)
            resp /= resp.sum(axis=1, keepdims=True)

        self._sigma = {}
        for h in horizons:
            resid = []
            for arr in sequences:
                arr = np.asarray(arr, dtype=np.float64)
                z = (arr - self._mean) @ self._basis
                t = 1
                while t + int(h) < z.shape[0]:
                    pred = self._rollout_latent(z[t - 1 : t], int(h))[:, -1]
                    resid.append(arr[t - 1 + int(h)] - (pred[0] @ self._basis.T + self._mean))
                    t += max(int(h), 1) + 1
            r = np.concatenate(resid) if resid else np.zeros(n)
            self._sigma[h] = float(np.sqrt(np.mean(r**2)) + 1e-6)
        return self

    def _gates(self, z: np.ndarray) -> np.ndarray:
        d2 = ((z[:, None, :] - self._centres[None, :, :]) ** 2).sum(-1)
        sigma2 = max(float(np.median(d2)), 1e-6)
        logits = -d2 / (2.0 * sigma2)
        logits -= logits.max(axis=1, keepdims=True)
        w = np.exp(logits)
        return w / w.sum(axis=1, keepdims=True)

    def _rollout_latent(self, last: np.ndarray, steps: int) -> np.ndarray:
        out = np.empty((last.shape[0], steps, self._basis.shape[1]), dtype=np.float64)
        z = np.array(last, dtype=np.float64, copy=True)
        for t in range(steps):
            w = self._gates(z)
            aug = np.concatenate([z, np.ones((z.shape[0], 1))], axis=1)
            preds = np.stack([aug @ Wj for Wj in self._W], axis=1)
            z = (w[..., None] * preds).sum(axis=1)
            out[:, t] = z
        return out

    def predict(self, past, horizon):
        last = (np.asarray(past[:, -1, :], dtype=np.float64) - self._mean) @ self._basis
        z = self._rollout_latent(last, int(horizon))[:, -1]
        mean = z @ self._basis.T + self._mean
        return mean.astype(np.float32), np.full_like(mean, self._sigma[horizon], dtype=np.float32)

    def n_parameters(self) -> int:
        if not hasattr(self, "_W"):
            return 0
        d = self._basis.shape[1]
        return int(self._n * d + len(self._W) * (d + 1) * d + np.size(self._centres))


# --------------------------------------------------------------------------------------
# M18: kernel ridge (RBF) on the lagged window, direct heads
# --------------------------------------------------------------------------------------


@dataclass
class KernelRidgeDirect(Forecaster):
    """Nonparametric nonlinear forecaster: RBF kernel ridge with one head per horizon."""

    name: str = "M18"
    family: str = "kernel"
    task: str = "direct"
    lookback: int = 16
    ridge: float = 1.0
    max_samples: int = 1800
    config: dict = field(default_factory=dict)

    def _design(self, seqs, horizon: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        L = int(self.lookback)
        for arr in seqs:
            arr = np.asarray(arr, dtype=np.float64)
            for t in range(L, arr.shape[0] - int(horizon) + 1, stride):
                xs.append(arr[t - L : t].reshape(-1))
                ys.append(arr[t - 1 + int(horizon)])
        return np.stack(xs), np.stack(ys)

    def fit(self, sequences, horizons, seed=0):
        n = sequences[0].shape[1]
        self._n = n
        L = int(self.lookback)
        stride = 4
        x, _ = self._design(sequences, max(horizons), stride)
        while x.shape[0] > self.max_samples and stride < 64:
            stride *= 2
            x, _ = self._design(sequences, max(horizons), stride)
        self._mu = x.mean(axis=0)
        self._sd = x.std(axis=0) + 1e-6
        xs = (x - self._mu) / self._sd
        self._x = xs
        d = xs.shape[1]
        sq = (xs**2).sum(1)
        d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * xs @ xs.T, 0.0)
        gamma = 1.0 / max(float(np.median(d2)), 1e-6)
        self._gamma = gamma
        kernel = np.exp(-gamma * d2) + self.ridge * np.eye(xs.shape[0])
        self._alpha, self._sigma = {}, {}
        for h in horizons:
            _, y = self._design(sequences, h, stride)
            if y.shape[0] != xs.shape[0]:
                y = y[: xs.shape[0]]
            self._alpha[h] = np.linalg.solve(kernel, y)
            resid = y - np.exp(-gamma * d2) @ self._alpha[h]
            self._sigma[h] = float(np.sqrt(np.mean(resid**2)) + 1e-6)
        return self

    def predict(self, past, horizon):
        L = int(self.lookback)
        x = np.asarray(past[:, -L:, :], dtype=np.float64).reshape(past.shape[0], -1)
        xs = (x - self._mu) / self._sd
        sq1 = (xs**2).sum(1)
        sq2 = (self._x**2).sum(1)
        d2 = np.maximum(sq1[:, None] + sq2[None, :] - 2 * xs @ self._x.T, 0.0)
        mean = np.exp(-self._gamma * d2) @ self._alpha[horizon]
        return mean.astype(np.float32), np.full_like(mean, self._sigma[horizon], dtype=np.float32)

    def n_parameters(self) -> int:
        if not hasattr(self, "_alpha"):
            return 0
        return int(sum(a.size for a in self._alpha.values()))
'''

extra = extra.rstrip() + "\n" + appended
EXTRA.write_text(extra, encoding="utf-8")

models = MODELS.read_text(encoding="utf-8")
models = models.replace(
    '    "M15",  # deep ensemble of the reduced HSD core\n)',
    '    "M15",  # deep ensemble of the reduced HSD core\n'
    '    "M16",  # per-neuron AR(2), no coupling\n'
    '    "M17",  # latent switching linear dynamics (rSLDS-lite)\n'
    '    "M18",  # kernel ridge (RBF), direct heads\n)',
)
models = models.replace(
    '    "M15": "deep ensemble (3 members) of the reduced HSD core, mixture predictive moments",\n}',
    '    "M15": "deep ensemble (3 members) of the reduced HSD core, mixture predictive moments",\n'
    '    "M16": "independent per-neuron AR(2): the no-coupling null",\n'
    '    "M17": "PCA latent with K Gaussian-gated VAR(1) modes (rSLDS-lite), recursive decode",\n'
    '    "M18": "RBF kernel ridge on the lagged window with direct multi-horizon heads",\n}',
)
models = models.replace(
    '    if model_id in {"M12", "M13", "M14", "M15"}:',
    '    if model_id in {"M12", "M13", "M14", "M15", "M16", "M17", "M18"}:',
)
models = models.replace(
    """        return models_extra.DeepEnsemble(
            model_id="M09", n_neurons=n_neurons, config={**config, "n_members": int(config.get("n_members", 3))}
        )""",
    """        if model_id == "M16":
            return models_extra.PerNeuronAR2()
        if model_id == "M17":
            return models_extra.LatentSwitching(
                latent_dim=int(config.get("latent_dim", 6)),
                n_modes=int(config.get("n_modes", 2)),
                em_iters=int(config.get("em_iters", 6)),
            )
        if model_id == "M18":
            return models_extra.KernelRidgeDirect(
                lookback=int(config.get("lookback", 16)),
                max_samples=int(config.get("max_samples", 1800)),
            )
        return models_extra.DeepEnsemble(
            model_id="M09", n_neurons=n_neurons, config={**config, "n_members": int(config.get("n_members", 3))}
        )""",
)
MODELS.write_text(models, encoding="utf-8")

bench = BENCH.read_text(encoding="utf-8")
import re

bench = re.sub(r'(DEFAULT_MODELS\s*=\s*\([^)]*"M15",)', r'\1\n    "M16",\n    "M17",\n    "M18",', bench, count=1)
BENCH.write_text(bench, encoding="utf-8")
print("M16-M18 added")
