"""Linear and compact predictors used for matched-capacity comparisons."""

from __future__ import annotations

import numpy as np


class Ridge:
    """Multi-output ridge regression with an unpenalised intercept."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.coef: np.ndarray | None = None
        self.intercept: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "Ridge":
        self.x_mean = x.mean(axis=0)
        self.y_mean = y.mean(axis=0)
        xc = x - self.x_mean
        yc = y - self.y_mean
        n, d = xc.shape
        # Solve in the smaller of the two spaces.
        if d <= n:
            a = xc.T @ xc + self.alpha * np.eye(d)
            self.coef = np.linalg.solve(a, xc.T @ yc)
        else:
            a = xc @ xc.T + self.alpha * np.eye(n)
            self.coef = xc.T @ np.linalg.solve(a, yc)
        self.intercept = self.y_mean - self.x_mean @ self.coef
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return x @ self.coef + self.intercept


class Persistence:
    """Predict the most recent observed band-power vector."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> "Persistence":
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return x


class LatentVAR:
    """PCA latent state with a one-step linear (VAR-1) dynamics model.

    This is a deliberately compact linear Gaussian state-space analogue: the
    encoder is PCA, dynamics are linear, and forecasting is recursive from the
    current latent state only.
    """

    def __init__(self, n_components: int = 16, ridge: float = 1e-2) -> None:
        self.k = n_components
        self.ridge = ridge

    def fit(self, x: np.ndarray, y: np.ndarray) -> "LatentVAR":
        from .features import PCATransform

        self.pca = PCATransform(self.k).fit(x)
        z = self.pca.transform(x)
        # Pair each row with the next latent state where available.
        self.a = np.linalg.solve(z[:-1].T @ z[:-1] + self.ridge * np.eye(self.k), z[:-1].T @ z[1:])
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        z = self.pca.transform(x)
        z_next = z @ self.a
        return z_next @ self.pca.basis.T + self.pca.mean


class FactorAnalysisRegressor:
    def __init__(self, n_components: int = 16) -> None:
        self.k = n_components

    def fit(self, x: np.ndarray, y: np.ndarray) -> "FactorAnalysisRegressor":
        from sklearn.decomposition import FactorAnalysis

        self.fa = FactorAnalysis(n_components=self.k, random_state=0).fit(x)
        z = self.fa.transform(x)
        self.head = Ridge(alpha=1.0).fit(z, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.head.predict(self.fa.transform(x))


def shrinkage_lda() -> object:
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")


def logistic(seed: int = 0) -> object:
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(max_iter=2000, C=1.0, random_state=seed)


def select_alpha(x: np.ndarray, y: np.ndarray, alphas=(0.1, 1.0, 10.0, 100.0, 1000.0)) -> float:
    """Pick ridge alpha by a contiguous 80/20 block split of the training rows."""
    n = len(x)
    cut = int(0.8 * n)
    best, best_score = alphas[0], np.inf
    for alpha in alphas:
        model = Ridge(alpha=alpha).fit(x[:cut], y[:cut])
        score = float(np.mean((model.predict(x[cut:]) - y[cut:]) ** 2))
        if score < best_score:
            best, best_score = alpha, score
    return best
