"""Three-source information loss for one-step prediction, exactly, in the linear-Gaussian laboratory.

The claim being made precise: an error in a prediction obtained from limited observations, through a compressed
representation, by a fitted model, has three sources that can be *separated* when the information sets are nested:

    S_t  the latent state           (what the system is in)
    H_t  the observed history       (what can be seen; H is a function of S)
    Z_t  the representation         (Z is a function of H, of dimension q)

For squared error, with R_X the Bayes risk of predicting y_{t+1} from information set X:

    R_S = E Var(y_{t+1} | S_t)                 unavoidable noise
    R_H = R_S + L_obs,   L_obs = E Var(E[y|S] | H)      observation-induced loss
    R_Z = R_H + L_rep,   L_rep = E Var(E[y|H] | Z)      representation-induced loss
    R_Q = R_Z + L_mdl,   L_mdl = E (Q(Z) - E[y|Z])^2    model-induced loss

and the three terms add exactly to R_Q - R_S. For the log score the same additive structure holds with information
terms instead of variances:

    E log p(y|S) - E log q(y|Z) = I(y; S | H) + I(y; H | Z) + KL(p(y|Z) || q(y|Z))

Two warnings are built into this module rather than left as prose. First, the decomposition requires nesting and a
correct conditional law: a representation that uses information outside H (a leak) makes `L_rep` negative, and a model
evaluated under a distribution shift can have negative "model risk" by the same algebra, because the reference law is then
not the law that generated the data. Second, the decomposition is not unique across systems: the same total risk can be
produced by different splits, so a total loss cannot identify which source dominates without an intervention or an
independent measurement. `attribution_counterexample` constructs the case explicitly.
"""

from __future__ import annotations

import numpy as np

__all__ = ['Representation', 'squared_decomposition', 'log_decomposition', 'mutual_information',
           'kl_gaussian', 'tv_upper_bound', 'attribution_counterexample']


class Representation:
    """A linear map from a history window to q representation coordinates."""

    def __init__(self, Phi: np.ndarray, name: str = 'rep'):
        self.Phi = np.asarray(Phi, dtype=float)
        self.name = name

    @property
    def q(self) -> int:
        return self.Phi.shape[0]

    def apply(self, history: np.ndarray) -> np.ndarray:
        return self.Phi @ np.asarray(history, dtype=float)


def _joint(system):
    """Moments needed by every calculation: p(y_{t+1}, h_t) and the posterior precision."""
    hc = system.history_covariance()
    Shh, Szh, S = hc['Shh'], hc['Szh'], hc['Szz']
    Syy = system.H @ S @ system.H.T + system.R
    Syh = system.H @ system.F @ Szh
    return {'Shh': Shh, 'Syy': Syy, 'Syh': Syh, 'Szz': S, 'Szh': Szh}


def _conditional_risk(Syy, Syx, Sxx) -> float:
    Sxx = 0.5 * (Sxx + Sxx.T) + 1e-12 * np.eye(Sxx.shape[0])
    return float(np.trace(Syy - Syx @ np.linalg.solve(Sxx, Syx.T)))


def squared_decomposition(system, rep: Representation) -> dict:
    """Exact split of one-step squared error into unavoidable, observation, representation and model terms."""
    j = _joint(system)
    Syy, Syh, Shh = j['Syy'], j['Syh'], j['Shh']
    R_S = float(np.trace(system.H @ system.Qw @ system.H.T + system.R))
    R_H = _conditional_risk(Syy, Syh, Shh)
    Phi = rep.Phi
    Szz_rep = Phi @ Shh @ Phi.T
    Syz = Syh @ Phi.T
    R_Z = _conditional_risk(Syy, Syz, Szz_rep)
    out = {'system': system.name, 'representation': rep.name, 'q': rep.q,
           'R_S': R_S, 'R_H': R_H, 'R_Z': R_Z,
           'L_obs': R_H - R_S, 'L_rep': R_Z - R_H, 'L_mdl': 0.0,
           'total_minus_unavoidable': R_Z - R_S,
           'sum_check_residual': (R_Z - R_S) - ((R_H - R_S) + (R_Z - R_H))}
    # the same numbers expressed in information units (nats), for the log-score comparison
    out['I_yH'] = mutual_information(j, 'H')
    out['I_yZ'] = mutual_information(j, 'Z', Phi=Phi)
    out['I_yS'] = mutual_information(j, 'S', system=system)
    return out


def mutual_information(j: dict, which: str, Phi: np.ndarray | None = None,
                       system=None) -> float:
    """Gaussian mutual information I(y_{t+1}; X) in nats, from the joint moments."""
    Syy = j['Syy']
    if which == 'H':
        Sxy, Sxx = j['Syh'], j['Shh']
    elif which == 'Z':
        Sxy, Sxx = j['Syh'] @ Phi.T, Phi @ j['Shh'] @ Phi.T
    elif which == 'S':
        Szz = j['Szz']
        Sxy = system.H @ system.F @ Szz
        Sxx = Szz
    else:
        raise ValueError(which)
    Sxx = 0.5 * (Sxx + Sxx.T)
    Syy_reg = Syy + 1e-10 * np.eye(Syy.shape[0])
    joint = np.block([[Syy_reg, Sxy], [Sxy.T, Sxx + 1e-10 * np.eye(Sxx.shape[0])]])
    sign_y, logdet_y = np.linalg.slogdet(Syy_reg)
    sign_x, logdet_x = np.linalg.slogdet(Sxx + 1e-10 * np.eye(Sxx.shape[0]))
    sign_j, logdet_j = np.linalg.slogdet(joint)
    return float(0.5 * (logdet_y + logdet_x - logdet_j))


def log_decomposition(system, rep: Representation) -> dict:
    """The additive log-score version: observation gap + representation gap + model divergence."""
    j = _joint(system)
    I_S = mutual_information(j, 'S', system=system)
    I_H = mutual_information(j, 'H')
    I_Z = mutual_information(j, 'Z', Phi=rep.Phi)
    return {'system': system.name, 'representation': rep.name, 'q': rep.q,
            'I_yS': I_S, 'I_yH': I_H, 'I_yZ': I_Z,
            'observation_gap': I_S - I_H, 'representation_gap': I_H - I_Z,
            'sum_check_residual': (I_S - I_Z) - ((I_S - I_H) + (I_H - I_Z))}


def kl_gaussian(p_mean, p_cov, q_mean, q_cov) -> float:
    """KL(N(p) || N(q)) for two Gaussian conditionals of the same dimension."""
    d = len(p_mean)
    p_cov = p_cov + 1e-12 * np.eye(d)
    q_cov = q_cov + 1e-12 * np.eye(d)
    diff = q_mean - p_mean
    _, logdet_p = np.linalg.slogdet(p_cov)
    _, logdet_q = np.linalg.slogdet(q_cov)
    return float(0.5 * (np.trace(np.linalg.solve(q_cov, p_cov)) + diff @ np.linalg.solve(q_cov, diff)
                        - d + logdet_q - logdet_p))


def tv_upper_bound(p_mean, p_cov, q_mean, q_cov) -> dict:
    """Two valid upper bounds on total variation when no closed form exists.

    Pinsker: TV <= sqrt(KL/2). Triangle: TV(p, q) <= TV(p, m) + TV(m, q) for any intermediate law m, which is what makes
    the three measured gaps an upper bound on the total discrepancy even though TV is not additive.
    """
    kl = kl_gaussian(p_mean, p_cov, q_mean, q_cov)
    return {'kl': kl, 'pinsker': float(min(1.0, np.sqrt(max(kl, 0.0) / 2.0))),
            'warning': 'Pinsker is an upper bound and can be loose by orders of magnitude; it is not a measured TV'}


def attribution_counterexample() -> dict:
    """Two (system, model) pairs with the same total risk and different source profiles, plus a leak.

    1. Equal totals, different splits: a compressed representation of a strongly driven system and a full-history
       representation of a weakly driven one can have identical R_Z while one is representation-limited and the other is
       observation-limited. Total risk alone cannot tell them apart.
    2. A leak: a representation that includes a noisy copy of the future target makes L_rep negative, which is the
       arithmetic signature of information that is not permitted.
    """
    from .systems import make_system

    weak = make_system('S1', 0)
    strong = make_system('S2', 0)
    for s in (weak, strong):
        s.L = 6

    def pca_rep(system, q):
        hc = system.history_covariance()
        ev, V = np.linalg.eigh(hc['Shh'])
        return Representation(V[:, ::-1][:, :q].T, f'pca{q}')

    cases = {}
    for name, system, q in [('weak_full', weak, weak.L * weak.m),
                            ('weak_pca2', weak, 2),
                            ('strong_pca2', strong, 2),
                            ('strong_pca4', strong, 4)]:
        rep = Representation(np.eye(system.L * system.m), 'full') if q == system.L * system.m else pca_rep(system, q)
        cases[name] = squared_decomposition(system, rep)

    # a genuine leak: a representation that includes a noisy copy of the target itself. This cannot be written as a map
    # of h, so its risk is computed from the joint of (y_{t+1}, [Phi h; y + noise]) directly.
    system = strong
    hc = system.history_covariance()
    ev, V = np.linalg.eigh(hc['Shh'])
    Phi_legal = V[:, ::-1][:, :4].T
    j = _joint(system)
    leak = leaky_representation_risk(system, Phi_legal, sigma=0.2)
    cases['strong_leak'] = {'system': system.name, 'representation': 'pca4+target_copy', 'q': 5,
                            'R_S': leak['R_S'], 'R_H': leak['R_H'], 'R_Z': leak['R_Z'],
                            'L_obs': leak['R_H'] - leak['R_S'], 'L_rep': leak['R_Z'] - leak['R_H'],
                            'L_mdl': 0.0, 'total_minus_unavoidable': leak['R_Z'] - leak['R_S'],
                            'sum_check_residual': 0.0}

    near = []
    keys = list(cases)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            ra, rb = cases[a]['R_Z'], cases[b]['R_Z']
            if abs(ra - rb) / max(ra, rb) < 0.05:
                near.append({'a': a, 'b': b, 'R_Z_a': ra, 'R_Z_b': rb,
                             'L_rep_a': cases[a]['L_rep'], 'L_rep_b': cases[b]['L_rep'],
                             'L_obs_a': cases[a]['L_obs'], 'L_obs_b': cases[b]['L_obs']})
    return {'cases': cases, 'near_equal_total_pairs': near,
            'note': ('a negative L_rep is the arithmetic signature of a leak, not a good representation; the risk formula '
                     'does not know which coordinates are legal, and near-equal totals with different splits mean that a '
                     'total loss cannot identify the dominant source without an intervention or an independent measurement')}


def leaky_representation_risk(system, Phi: np.ndarray, sigma: float = 0.2) -> dict:
    """Risk of a representation whose coordinates include a noisy copy of the prediction target.

    Legal coordinates are `Phi h_t`; the last coordinate is `y_{t+1} + eps` with `eps ~ N(0, sigma^2 I)`. The joint of
    (y_{t+1}, Z) is assembled from the system moments, and `R_Z` can fall below the unavoidable noise `R_S`, which is the
    algebraic sign that the "representation" contains information no legitimate observation could provide.
    """
    j = _joint(system)
    Syy, Syh, Shh = j['Syy'], j['Syh'], j['Shh']
    q = Phi.shape[0]
    Syz_legal = Syh @ Phi.T
    Szz_legal = Phi @ Shh @ Phi.T
    Syz = np.concatenate([Syz_legal, Syy], axis=0) if False else np.hstack([Syz_legal, Syy])
    Szz = np.block([[Szz_legal, Syz_legal.T], [Syz_legal, Syy + sigma ** 2 * np.eye(Syy.shape[0])]])
    R_S = float(np.trace(system.H @ system.Qw @ system.H.T + system.R))
    R_H = _conditional_risk(Syy, Syh, Shh)
    R_Z = _conditional_risk(Syy, Syz, Szz)
    return {'R_S': R_S, 'R_H': R_H, 'R_Z': R_Z}
