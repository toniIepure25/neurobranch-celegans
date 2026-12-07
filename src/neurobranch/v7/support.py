"""Support detection and selective risk for V7 resume step R6.

Two deployable detectors over a fixed-length history feature `phi_t = [y_{t-L+1:t}; u_{t-L+1:t}]`:

* Mahalanobis distance with a shrunk covariance, thresholded at a training quantile.
* A logistic density-ratio classifier between in-support and reference/background features, with the threshold
  calibrated on data not used to fit the classifier.

Both return a score where larger means more out-of-support. `selective_curve` turns scores plus per-window errors into a
risk-coverage curve, the area under it (AURC), and the risk at a requested coverage. The fit functions never see the
evaluation errors; calibration is on a held-out split of the training features.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ['history_features', 'SupportModel', 'selective_curve', 'aurc', 'risk_at_coverage', 'coverage_at_risk']


def history_features(Y: np.ndarray, U: np.ndarray, L: int = 8, include_u: bool = True,
                     stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Flatten the permitted L-frame history at each t. Returns (features, row_indices)."""
    Y = np.asarray(Y, float); U = np.asarray(U, float).reshape(-1, 1)
    rows = np.arange(L - 1, len(Y), stride, dtype=int)
    feats = []
    for t in rows:
        parts = [Y[t - L + 1:t + 1].reshape(-1)]
        if include_u:
            parts.append(U[t - L + 1:t + 1].reshape(-1))
        feats.append(np.concatenate(parts))
    return np.array(feats), rows


@dataclass
class SupportModel:
    method: str = 'mahalanobis'
    shrinkage: float = 0.1
    quantile: float = 0.95
    calibration_fraction: float = 0.3
    random_state: int = 0
    mean: np.ndarray | None = None
    cov: np.ndarray | None = None
    threshold: float = float('nan')
    mean_in: np.ndarray | None = None
    cov_in: np.ndarray | None = None
    mean_out: np.ndarray | None = None
    cov_out: np.ndarray | None = None
    scaler_mean: np.ndarray | None = None
    scaler_scale: np.ndarray | None = None
    clf: object | None = None
    meta: dict = field(default_factory=dict)

    def fit(self, X_in: np.ndarray, X_out: np.ndarray | None = None) -> 'SupportModel':
        X_in = np.asarray(X_in, float)
        if self.method == 'mahalanobis':
            self.mean = X_in.mean(0)
            S = np.cov(X_in.T) + 1e-8 * np.eye(X_in.shape[1])
            d = np.diag(np.diag(S))
            self.cov = (1 - self.shrinkage) * S + self.shrinkage * d
            scores = self._mahalanobis(X_in)
            self.threshold = float(np.quantile(scores, self.quantile))
            self.meta = {'n_fit': len(X_in), 'dim': X_in.shape[1], 'threshold': self.threshold}
            return self
        if self.method == 'density_ratio':
            if X_out is None:
                raise ValueError('density_ratio requires reference/background features X_out')
            X_out = np.asarray(X_out, float)
            rng = np.random.default_rng(self.random_state)
            idx = rng.permutation(len(X_in))
            n_cal = max(5, int(self.calibration_fraction * len(X_in)))
            cal, fit = idx[:n_cal], idx[n_cal:]
            # Gaussian ratio: quadratic in x, so a pure variance shift is detectable (a linear logistic ratio is not).
            self.mean_in = X_in[fit].mean(0)
            self.cov_in = self._shrunk_cov(X_in[fit])
            self.mean_out = X_out.mean(0)
            self.cov_out = self._shrunk_cov(X_out)
            cal_scores = self._gaussian_ratio(X_in[cal])
            self.threshold = float(np.quantile(cal_scores, self.quantile))
            self.meta = {'n_fit': int(len(fit)), 'n_cal': int(n_cal), 'n_out': int(len(X_out)),
                         'dim': X_in.shape[1], 'threshold': self.threshold}
            return self
        if self.method == 'density_ratio_logistic':
            if X_out is None:
                raise ValueError('density_ratio_logistic requires reference/background features X_out')
            X_out = np.asarray(X_out, float)
            rng = np.random.default_rng(self.random_state)
            idx = rng.permutation(len(X_in))
            n_cal = max(5, int(self.calibration_fraction * len(X_in)))
            cal, fit = idx[:n_cal], idx[n_cal:]
            self.scaler_mean = X_in[fit].mean(0)
            self.scaler_scale = X_in[fit].std(0) + 1e-12
            Z = np.vstack([self._scale(X_in[fit]), self._scale(X_out)])
            y = np.r_[np.zeros(len(fit)), np.ones(len(X_out))]
            from sklearn.linear_model import LogisticRegression
            self.clf = LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced', random_state=self.random_state)
            self.clf.fit(Z, y)
            cal_scores = self.score(X_in[cal])
            self.threshold = float(np.quantile(cal_scores, self.quantile))
            self.meta = {'n_fit': int(len(fit)), 'n_cal': int(n_cal), 'n_out': int(len(X_out)),
                         'dim': X_in.shape[1], 'threshold': self.threshold}
            return self
        raise ValueError(f'unknown support method {self.method!r}')

    def _shrunk_cov(self, X):
        S = np.cov(X.T) + 1e-8 * np.eye(X.shape[1])
        return (1 - self.shrinkage) * S + self.shrinkage * np.diag(np.diag(S))

    def _scale(self, X):
        return (np.asarray(X, float) - self.scaler_mean) / self.scaler_scale

    def _mahalanobis(self, X):
        d = np.asarray(X, float) - self.mean
        return np.sqrt(np.einsum('ij,jk,ik->i', d, np.linalg.inv(self.cov), d))

    def _gaussian_ratio(self, X):
        X = np.asarray(X, float)
        d_in = X - self.mean_in
        d_out = X - self.mean_out
        m_in = np.einsum('ij,jk,ik->i', d_in, np.linalg.inv(self.cov_in), d_in)
        m_out = np.einsum('ij,jk,ik->i', d_out, np.linalg.inv(self.cov_out), d_out)
        sign_in, logdet_in = np.linalg.slogdet(self.cov_in)
        sign_out, logdet_out = np.linalg.slogdet(self.cov_out)
        return 0.5 * (logdet_in - logdet_out + m_in - m_out)

    def score(self, X: np.ndarray) -> np.ndarray:
        """Larger = more out-of-support."""
        if self.method == 'mahalanobis':
            return self._mahalanobis(X)
        if self.method == 'density_ratio':
            return self._gaussian_ratio(X)
        if self.method == 'density_ratio_logistic':
            if self.clf is None:
                raise RuntimeError('SupportModel is not fitted')
            p = self.clf.predict_proba(self._scale(X))[:, 1]
            p = np.clip(p, 1e-9, 1 - 1e-9)
            return np.log(p / (1 - p))
        raise RuntimeError('SupportModel is not fitted')

    def flag(self, X: np.ndarray) -> np.ndarray:
        return self.score(X) > self.threshold


def selective_curve(scores: np.ndarray, errors: np.ndarray, coverages: np.ndarray | None = None) -> dict:
    """Risk-coverage curve. Low score = high confidence; errors are non-negative per-window losses."""
    scores = np.asarray(scores, float).reshape(-1)
    errors = np.asarray(errors, float).reshape(-1)
    if len(scores) != len(errors):
        raise ValueError('scores and errors must have the same length')
    order = np.argsort(scores, kind='mergesort')
    n = len(order)
    if coverages is None:
        coverages = np.linspace(0.05, 1.0, 20)
    risks, kept = [], []
    for c in coverages:
        k = max(1, int(round(c * n)))
        risks.append(float(errors[order[:k]].mean()))
        kept.append(k / n)
    return {'coverages': np.asarray(kept).tolist(), 'risk': risks, 'n': n}


def aurc(scores: np.ndarray, errors: np.ndarray) -> float:
    curve = selective_curve(scores, errors)
    return float(np.trapezoid(curve['risk'], curve['coverages']))


def risk_at_coverage(scores: np.ndarray, errors: np.ndarray, coverage: float = 0.9) -> float:
    curve = selective_curve(scores, errors, coverages=np.array([coverage]))
    return float(curve['risk'][0])


def coverage_at_risk(scores: np.ndarray, errors: np.ndarray, target_risk: float,
                     grid: np.ndarray | None = None) -> float:
    scores = np.asarray(scores, float).reshape(-1)
    errors = np.asarray(errors, float).reshape(-1)
    order = np.argsort(scores, kind='mergesort')
    if grid is None:
        grid = np.linspace(0.02, 1.0, 50)
    best = 0.0
    for c in grid:
        k = max(1, int(round(c * len(order))))
        if errors[order[:k]].mean() <= target_risk:
            best = k / len(order)
    return float(best)
