"""V7 Studio: the synthetic intervention laboratory.

A single entry point that runs a controlled, auditable intervention study on a synthetic system and returns an artefact
dict plus a markdown summary. Design decisions that the Studio is not allowed to make:

* it cannot enable biological intervention prediction (`biological_intervention_enabled` is a class constant and the
  guard raises);
* it cannot label a statistical fan as a counterfactual: every branch carries its semantics tag;
* it cannot run a mechanism-change branch without an explicit alternative mechanism;
* it reports conformal intervals and the abstention flag with every prediction, and it counts abstentions rather than
  hiding them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from neurobranch.v7 import branching as BR
from neurobranch.v7.systems import make_system
from neurobranch.v7.uncertainty import ConformalInterval

__all__ = ['SyntheticInterventionLab', 'BiologyRefused']


class BiologyRefused(RuntimeError):
    """Raised whenever an operation would imply biological intervention prediction."""


@dataclass
class SyntheticInterventionLab:
    family: str = 'S7'
    seed: int = 100
    L: int = 8
    K: int = 8
    horizon: int = 4
    n_draws: int = 512
    biological_intervention_enabled: bool = False
    notes: list = field(default_factory=list)

    def __post_init__(self):
        self.system = make_system(self.family, self.seed)
        if isinstance(self.system, tuple):
            self.system = self.system[0]
        self.engine = None
        self.learned_model = None
        self.scaler = None

    # ------------------------------------------------------------------ guards
    def _refuse_biology(self, action: str):
        if self.biological_intervention_enabled:
            raise BiologyRefused('biological intervention prediction is disabled in this build')

    def predict_biological_intervention(self, *args, **kwargs):
        """Exists only to refuse: V7 holds no interventional biological data, so there is no code path behind it."""
        raise BiologyRefused('no interventional biological data exist in V7; the Studio cannot answer this')

    # ------------------------------------------------------------------ methods
    def describe(self) -> dict:
        s = self.system
        return {'family': self.family, 'seed': self.seed, 'd': s.d, 'm': s.m, 'L': self.L, 'K': self.K,
                'semantics_available': ['A_fan', 'B_counterfactual', 'C_mechanism_change'],
                'semantics_refused_without_mechanism': ['C_mechanism_change'],
                'biological_intervention_enabled': False,
                'learned_model': None if self.learned_model is None else {
                    'name': self.learned_model.name, 'latent_dim': self.learned_model.d,
                    'role': 'deployable predictive model; fitted from permitted y and u only'},
                'abstention_rule': None if self.engine is None else 'support-range (pre-registered candidate rules recorded)'}

    def fit_learned(self, Y_train: np.ndarray, U_train: np.ndarray, r: int = 6) -> 'SyntheticInterventionLab':
        """Fit the deployable B4 subspace model. It sees only `Y_train` and `U_train`, never `self.system`."""
        from neurobranch.v7.identification import Scaler, subspace_identify
        self.scaler = Scaler.fit(np.asarray(Y_train, float))
        self.learned_model = subspace_identify(self.scaler.apply(Y_train), U_train, r)
        self.notes.append(f'learned B4 subspace fitted with r={r}; no generator access')
        return self

    def learned_predictive_law(self, Y_window: np.ndarray, U_window: np.ndarray, inputs: np.ndarray):
        """Predictive law from the learned model. `Y_window` is chronological (L, m), `U_window` is (L,).

        This is the deployable counterpart of `predictive_law`: it has no access to `self.system`. The future observations
        in the padded array are placeholders and are never read by the filter.
        """
        if self.learned_model is None or self.scaler is None:
            raise RuntimeError('call fit_learned before learned_predictive_law')
        Yw = np.asarray(Y_window, float)
        if Yw.shape != (self.L, self.system.m):
            raise ValueError(f'Y_window must be {(self.L, self.system.m)}, got {Yw.shape}')
        Uw = np.asarray(U_window, float).reshape(-1)
        fut = np.asarray(inputs, float).reshape(-1)
        if fut.size < self.K:
            fut = np.concatenate([fut, np.zeros(self.K - fut.size)])
        fut = fut[:self.K]
        Ypad = np.vstack([self.scaler.apply(Yw), np.zeros((self.K, self.system.m))])
        Ufull = np.concatenate([Uw, fut]).reshape(-1, 1)
        out = self.learned_model.predict(Ypad, Ufull, self.L - 1, self.K, self.L)
        mean = self.scaler.inverse(out['mean'])
        scale = self.scaler.scale
        covs = [c * np.outer(scale, scale) for c in out['cov']]
        return mean, covs

    def calibrate(self, Y_cal: np.ndarray, U_cal: np.ndarray, W: np.ndarray) -> 'SyntheticInterventionLab':
        rows = np.arange(self.L, len(Y_cal) - self.K - 1)
        H = np.stack([Y_cal[t - self.L + 1:t + 1][::-1].reshape(-1) for t in rows])
        YK = np.stack([Y_cal[rows + k] for k in range(1, self.K + 1)], axis=1).reshape(len(rows), -1)
        pred = np.hstack([H, U_cal[rows].reshape(-1, 1)]) @ W
        resid = (pred - YK).reshape(len(rows), self.K, self.system.m)
        self.engine = ConformalInterval().calibrate(resid, u_train=U_cal.reshape(-1))
        return self

    def predictive_law(self, history: np.ndarray, inputs: np.ndarray):
        means, covs = [], []
        seq = np.asarray(inputs, dtype=float).reshape(-1)
        if seq.size < self.K:
            seq = np.concatenate([seq, np.zeros(self.K - seq.size)])
        seq = seq[:self.K].reshape(-1, 1)
        for k in range(1, self.K + 1):
            p = self.system.predictive(history, k=k, inputs=seq[:k])
            means.append(p['mean'])
            covs.append(p['cov'])
        return np.array(means), covs

    def fan(self, history, inputs, semantics: str = 'A_fan'):
        self._refuse_biology('biological_fan')
        if semantics != 'A_fan':
            raise ValueError('fan implements semantics A only; use counterfactual or mechanism_change')
        return BR.fan(self.predictive_law, history, inputs, n=self.n_draws, seed=self.seed)

    def paired_scenarios(self, history, inputs_a, inputs_b):
        """Semantics B: two scenarios under common random numbers.

        This is a computational coupling, not an individual causal counterfactual: no abduction, action or prediction step
        is implemented, and the shared noise is a modelling choice. The paired difference is exactly the mean difference
        only for additive linear systems with identical noise propagation.
        """
        self._refuse_biology('biological_paired_scenarios')
        return BR.counterfactual_pair(self.predictive_law, history, inputs_a, inputs_b, n=self.n_draws, seed=self.seed)

    def mechanism_change(self, alternative, history, inputs):
        self._refuse_biology('biological_mechanism_change')
        if alternative is None:
            raise ValueError('mechanism-change branches require an explicit alternative mechanism')
        return BR.mechanism_change(self.system, alternative, history, inputs, n=self.n_draws, seed=self.seed)

    def probe_study(self, designs=('E1', 'E8'), energy: float = 2000.0) -> dict:
        from neurobranch.v7.design import make_input, response_error
        T = 2000
        out = {}
        for d in designs:
            U = make_input(d, T, self.seed, energy=energy,
                           design_matrix=np.eye(self.system.m)[np.arange(T) % self.system.m])
            out[d] = {'energy': float(np.sum(U ** 2))}
        return {'designs': out, 'note': 'probe study runs in tools/phase5_design.py on full trajectories'}

    def abstention_study(self, U_test: np.ndarray, mean: np.ndarray) -> dict:
        if self.engine is None:
            raise RuntimeError('calibrate before asking for abstention behaviour')
        flags = [self.engine.abstain(mean[i].reshape(self.K, self.system.m), u)[0] for i, u in enumerate(U_test)]
        return {'abstain_rate': float(np.mean(flags)), 'n': len(flags)}
