"""Bounded synthetic comparison of distribution families against exact APA oracles."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import gammaln, log_ndtr, logsumexp, ndtri_exp
from scipy.spatial.distance import pdist
from scipy.stats import kstest, norm, t
from sklearn.mixture import GaussianMixture

from apa_distributional_value import components, dataset
from neurobranch.apa.distribution import correlation
from neurobranch.evaluation_final import variogram_pairs

DIM = 4
DF = 5
MEMBERS = 48
CASES = ("mean", "variance", "spatial", "temporal", "coextremes", "null")


def gaussian_density(y, mu, chol):
    centered = np.linalg.solve(chol, (y - mu).T).T
    return -.5 * ((centered**2).sum(axis=-1) + y.shape[-1]*np.log(2*np.pi)) - np.log(np.diag(chol)).sum()


def gaussian_mixture(weights, means, covariance):
    chol = np.linalg.cholesky(covariance)
    sd = np.sqrt(np.diagonal(covariance, axis1=-2, axis2=-1))

    def density(y):
        return logsumexp([np.log(w) + gaussian_density(y, center, factor)
                          for w, center, factor in zip(weights, means, chol)], axis=0)

    def draw(rows, n, rng):
        idx = rng.choice(len(means), size=(rows, n), p=weights)
        white = rng.standard_normal((rows, n, DIM))
        return means[idx] + np.einsum("...ij,...j->...i", chol[idx], white)

    def marginal(y):
        standardized = (y[:, None] - means) / sd
        return np.sum(weights[None, :, None] * norm.cdf(standardized), axis=1)

    return density, draw, marginal


def student(mu, cov, df=DF):
    shape = cov * (df-2) / df
    chol = np.linalg.cholesky(shape)
    marginal_scale = np.sqrt(np.diag(shape))

    def density(y):
        w = np.linalg.solve(chol, (y-mu).T).T
        constant = gammaln((df + DIM)/2) - gammaln(df/2) - DIM/2*np.log(df*np.pi) - np.log(np.diag(chol)).sum()
        return constant - (df+DIM)/2*np.log1p((w**2).sum(axis=1)/df)

    def draw(rows, n, rng):
        return mu + (rng.standard_normal((rows, n, DIM)) @ chol.T) / np.sqrt(rng.chisquare(df, (rows, n, 1))/df)

    return density, draw, lambda y: t.cdf((y-mu)/marginal_scale, df)


def fit_diagonal(rows, seed):
    fit = GaussianMixture(2, covariance_type="diag", reg_covar=1e-5, n_init=5, random_state=seed).fit(rows)
    return fit.weights_, fit.means_, fit.covariances_


def copula(rows, seed):
    marginal_fit = [fit_diagonal(rows[:, k:k+1], seed+k) for k in range(DIM)]
    weights = np.array([a[0] for a in marginal_fit])
    means = np.array([a[1].ravel() for a in marginal_fit])
    sd = np.sqrt(np.array([a[2].ravel() for a in marginal_fit]))

    def marginal_logs(y):
        u = (y[..., None]-means)/sd
        logweight = np.log(weights)
        logcdf = logsumexp(logweight + log_ndtr(u), axis=-1)
        logsurvival = logsumexp(logweight + log_ndtr(-u), axis=-1)
        logdensity = logsumexp(logweight + norm.logpdf(u) - np.log(sd), axis=-1)
        latent = np.where(logcdf < -np.log(2), ndtri_exp(logcdf), -ndtri_exp(logsurvival))
        return logcdf, logdensity, latent

    corr = correlation(marginal_logs(rows)[2], .10)
    chol = np.linalg.cholesky(corr)

    def density(y):
        _, logmarg, z = marginal_logs(y)
        transformed = np.linalg.solve(chol, z.T).T
        gaussian_adjustment = .5 * (z**2-transformed**2).sum(axis=-1) - np.log(np.diag(chol)).sum()
        return logmarg.sum(axis=-1) + gaussian_adjustment

    def draw(n, m, rng):
        u = norm.cdf(rng.standard_normal((n,m,DIM)) @ chol.T)
        lo = np.broadcast_to(np.min(means-14*sd, axis=-1), u.shape).copy()
        hi = np.broadcast_to(np.max(means+14*sd, axis=-1), u.shape).copy()
        for _ in range(34):
            mid = (lo+hi)/2
            cdf = (weights*norm.cdf((mid[..., None]-means)/sd)).sum(axis=-1)
            lo, hi = np.where(cdf < u, mid, lo), np.where(cdf >= u, mid, hi)
        return (lo+hi)/2

    pars = {"weights":weights.tolist(), "means":means.tolist(), "sd":sd.tolist(), "correlation":corr.tolist()}
    return (density, draw, lambda y: np.exp(marginal_logs(y)[0])), pars


def score(laws, y, labels, seed):
    rng = np.random.default_rng(seed)
    fields = ("joint_nll", "fair_energy", "temporal_vs", "spatial_vs", "spatiotemporal_vs",
              "marginal90_coverage", "max_abs_randomized_rank")
    values = {k:np.empty(len(y)) for k in fields}
    for label, (density, draw, marginal) in enumerate(laws):
        index = labels == label
        obs = y[index]
        a = draw(len(obs), MEMBERS, rng)
        b = draw(len(obs), MEMBERS, rng)
        values["joint_nll"][index] = -density(obs)
        values["fair_energy"][index] = np.linalg.norm(a-obs[:, None], axis=-1).mean(axis=1) - .5*np.array([pdist(x).mean() for x in a])
        for kind in ("temporal", "spatial", "spatiotemporal"):
            pairs = variogram_pairs(2, 2, kind)
            i, j = pairs.left, pairs.right
            d = np.sqrt(np.abs(obs[:, i]-obs[:, j]))
            ha = np.sqrt(np.abs(a[:, :, i]-a[:, :, j])).mean(axis=1)
            hb = np.sqrt(np.abs(b[:, :, i]-b[:, :, j])).mean(axis=1)
            values[f"{kind}_vs"][index] = ((d-ha)*(d-hb)).mean(axis=1)
        pit = marginal(obs)
        values["marginal90_coverage"][index] = ((pit >= .05) & (pit <= .95)).mean(axis=1)
        rank = (np.max(np.abs(a), axis=2) < np.max(np.abs(obs), axis=1)[:, None]).sum(axis=1)
        values["max_abs_randomized_rank"][index] = (rank+rng.random(len(obs)))/(MEMBERS+1)
    return values


def reference(case, bit):
    assigned = np.asarray([bit]) if bit is not None else np.array([0, 1])
    means, cov = components(case, np.zeros(len(assigned), dtype=int), assigned)
    means = means.reshape(-1, DIM)
    return gaussian_mixture(np.repeat(1/len(means), len(means)), means, cov.reshape(-1, DIM, DIM))


def fit_pair(dev, bit, budget, seed):
    rows = [dev[bit == state][:budget] for state in (0, 1)]
    if any(len(x) != budget for x in rows):
        raise ValueError("insufficient development rows for a declared binary cell")
    mixtures = [fit_diagonal(r, seed+i) for i,r in enumerate([*rows, np.concatenate(rows)])]
    fitted_gm = [gaussian_mixture(w, mu, np.eye(DIM)[None]*var[:, None]) for w,mu,var in mixtures]
    gc = [copula(r, seed+19+state*DIM) for state,r in enumerate(rows)]
    centers = [x.mean(axis=0) for x in rows]
    covs = [np.cov(x, rowvar=False) + 1e-5*np.eye(DIM) for x in rows]
    normals = [gaussian_mixture(np.array([1.]), m[None], c[None]) for m,c in zip(centers,covs)]
    models = {"gaussian": normals, "student_t5": [student(m,c) for m,c in zip(centers,covs)],
              "pooled_diagonal_mixture": [fitted_gm[-1]]*2, "conditional_diagonal_mixture": fitted_gm[:2],
              "conditional_gaussian_copula": [item[0] for item in gc]}
    params = {"gaussian_centers": np.stack(centers).tolist(), "gaussian_covariances": np.stack(covs).tolist(),
              "diagonal_mixture_condition0_condition1_pooled": [[a.tolist() for a in p] for p in mixtures],
              "conditional_copula": [item[1] for item in gc]}
    return models, params


def run(out):
    started, cpu = time.monotonic(), time.process_time()
    report, artifacts = {}, {}
    bootstrap = np.random.default_rng(7461).integers(192, size=(5000, 192))
    for case in CASES:
        _, dev_bit, dev = dataset(case, 71201, 128)
        _, bit, y = dataset(case, 71202, 192)
        artifacts.update({f"{case}_{k}":a for k,a in (("dev_bit",dev_bit),("dev_target",dev),("bit",bit),("y",y))})
        full = score([reference(case,0),reference(case,1)], y, bit, 71211)
        local = score([reference(case,None)]*2, y, bit, 71211)
        tables = {}
        for budget in (32,128,512):
            models, params = fit_pair(dev, dev_bit, budget, 57000+budget)
            scores = {name:score(law, y, bit, 71211) for name,law in models.items()}
            scores.update({"oracle_local_mixture":local,"oracle_full":full})
            rows = {}
            for name, item in scores.items():
                clusters = {k:v.reshape(192,12).mean(axis=1) for k,v in item.items()}
                nll_gap = clusters["joint_nll"]-full["joint_nll"].reshape(192,12).mean(axis=1)
                rows[name] = {k:float(v.mean()) for k,v in clusters.items()}
                rows[name]["max_abs_pit_ks"] = float(kstest(item["max_abs_randomized_rank"],"uniform").statistic)
                rows[name]["paired_nll_gap_to_oracle_95"] = np.quantile(nll_gap[bootstrap].mean(axis=1), [.025,.975]).tolist()
                for k, v in clusters.items():
                    artifacts[f"{case}_{budget}_{name}_{k}"] = v
            tables[str(budget)] = {"score":rows,"fit":params}
        report[case] = tables
        print(case, {k:round(v["joint_nll"],4) for k,v in tables["512"]["score"].items()},flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/"non_gaussian_arrays.npz", **artifacts)
    doc = {"schema":"apa-bounded-nongaussian-01","members":MEMBERS,"df":DF,"cases":report,
           "seed":{"development":71201,"confirmation":71202,"scoring":71211,"paired_bootstrap":7461},
           "runtime":{"wall_seconds":time.monotonic()-started,"process_cpu_seconds":time.process_time()-cpu}}
    (out/"non_gaussian.json").write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    run(parser.parse_args().out)
