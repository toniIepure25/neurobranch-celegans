"""Coherent Gaussian laws and paired extensions to the v14-eval-1 trajectory scores."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import pdist
from scipy.special import logsumexp, ndtr

from neurobranch.evaluation_final import variogram_pairs


def _absolute_normal(mean, sd):
    standardized = mean / sd
    return sd * np.sqrt(2 / np.pi) * np.exp(-.5 * standardized**2) + mean * (2 * ndtr(standardized) - 1)


def correlation(values, shrink=.2):
    """Positive definite correlation from standardized residual second moments."""
    centered = values - values.mean(axis=0)
    cov = centered.T @ centered / len(values)
    scale = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    corr = cov / scale[:, None] / scale
    np.fill_diagonal(corr, 1)
    return (1 - shrink) * corr + shrink * np.eye(len(scale))


@dataclass(frozen=True)
class GaussianMixture:
    """Batched [origin, component, coordinate] means and full covariance matrices."""

    weights: np.ndarray
    means: np.ndarray
    covariances: np.ndarray

    @classmethod
    def normal(cls, means, scales, correlations):
        covariance = scales[:, :, None] * correlations * scales[:, None, :]
        return cls(np.ones((len(means), 1)), means[:, None], covariance[:, None])

    def __post_init__(self):
        n, k, d = self.means.shape
        if self.weights.shape != (n, k) or self.covariances.shape != (n, k, d, d):
            raise ValueError("mixture dimensions do not match")
        if np.any(self.weights <= 0) or not np.allclose(self.weights.sum(axis=1), 1):
            raise ValueError("mixture weights must be positive and sum to one per origin")

    def draw(self, uniform, normal, chol):
        indices = np.sum(uniform[:, :, None] > self.weights.cumsum(axis=1)[:, None, :], axis=2)
        i = np.arange(len(indices))[:, None]
        return self.means[i, indices] + np.einsum("nmij,nmj->nmi", chol[i, indices], normal)

    def score(self, target, horizon, units, seed, members=48):
        """Return point, exact log/CRPS, fair Energy and cross-sample variogram losses by origin."""
        if target.shape != (len(self.weights), horizon * units) or members < 2:
            raise ValueError("target or ensemble does not match the joint trajectory contract")
        chol = np.linalg.cholesky(self.covariances)
        scales = np.sqrt(np.diagonal(self.covariances, axis1=-2, axis2=-1))
        delta = target[:, None] - self.means
        whitened = np.linalg.solve(chol, delta[..., None])[..., 0]
        log_norm = -.5 * target.shape[-1] * np.log(2 * np.pi)
        joint = log_norm - np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum(axis=-1)
        joint -= .5 * (whitened**2).sum(axis=-1)
        log_weights = np.log(self.weights)
        marginal = -.5 * (delta / scales)**2 - np.log(scales) - .5 * np.log(2 * np.pi)
        mu = np.einsum("nk,nkd->nd", self.weights, self.means)
        crps = (self.weights[..., None] * _absolute_normal(delta, scales)).sum(axis=1)
        for i in range(self.weights.shape[1]):
            pair_weight = self.weights[:, i:i+1] * self.weights
            pair_scale = np.sqrt(scales[:, i:i+1]**2 + scales**2)
            pair_mean = self.means[:, i:i+1] - self.means
            crps -= .5 * (pair_weight[..., None] * _absolute_normal(pair_mean, pair_scale)).sum(axis=1)
        rng = np.random.default_rng(seed)
        size = (len(target), members)
        draws_1, draws_2 = [self.draw(rng.random(size), rng.standard_normal((*size, target.shape[-1])), chol)
                            for _ in range(2)]
        energy = np.linalg.norm(draws_1 - target[:, None], axis=-1).mean(axis=-1)
        energy -= .5 * np.asarray([pdist(draw).mean() for draw in draws_1])
        ans = {"squared_error": (mu - target)**2, "crps": crps,
               "joint_nll": -logsumexp(joint + log_weights, axis=1),
               "marginal_nll": -logsumexp(marginal + log_weights[:, :, None], axis=1),
               "fair_energy": energy}
        for kind in ("temporal", "spatial", "spatiotemporal"):
            pairs = variogram_pairs(horizon, units, kind, max_pairs=128, seed=278)
            left, right = pairs.left, pairs.right
            observed = np.sqrt(np.abs(target[:, left] - target[:, right]))
            ensemble_1 = np.sqrt(np.abs(draws_1[:, :, left] - draws_1[:, :, right])).mean(axis=1)
            ensemble_2 = np.sqrt(np.abs(draws_2[:, :, left] - draws_2[:, :, right])).mean(axis=1)
            ans[f"{kind}_variogram"] = ((observed - ensemble_1) * (observed - ensemble_2)).mean(axis=-1)
        return ans
