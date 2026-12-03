"""Studio integration prototype: the payload contract between the V5 world model and any UI.

The point of a contract rather than a page is that the four things a user can see must never be confusable:

    recorded      observed data, with a recording id and no model in the loop
    forecast      a conditional prediction from an observed prefix, with uncertainty and the model version
    generated     an unconditional sample from the fitted process, marked as synthetic
    hypothetical  a what-if that requires an intervention model -- and V5 has none, so this mode REFUSES

Every payload carries `mode`, `evidence` (provenance), `space` (`calcium`) and `uncertainty`. A UI that renders them
identically is making a scientific claim by styling. The refusal is part of the prototype: a what-if endpoint that
returns numbers would imply the interventional sufficiency that `THEORETICAL_FRAMEWORK.md` Proposition 1 denies.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neurobranch.v5.simulator import WorldModel, WorldModelConfig

SPACE = 'calcium'


@dataclass
class StudioSession:
    model: WorldModel
    recording_id: str | None = None

    def recorded(self, y: np.ndarray) -> dict:
        return {'mode': 'recorded', 'space': SPACE, 'recording_id': self.recording_id,
                't': np.arange(len(y)).tolist(), 'y': np.asarray(y).tolist(),
                'evidence': {'source': 'observed', 'model_in_loop': False},
                'uncertainty': None}

    def forecast(self, history: np.ndarray, horizon: int = 20, n_samples: int = 32, seed: int = 0) -> dict:
        s = self.model.forecast(history, h=horizon, n_samples=n_samples, seed=seed)
        return {'mode': 'forecast', 'space': SPACE, 'horizon': horizon,
                'origin': float(len(history)),
                'samples': s.tolist(),
                'median': np.median(s, axis=0).tolist(),
                'q05': np.quantile(s, 0.05, axis=0).tolist(),
                'q95': np.quantile(s, 0.95, axis=0).tolist(),
                'uncertainty': {'type': 'sample', 'n_samples': n_samples},
                'evidence': {'source': 'conditional sample', 'model': self.model.provenance()}}

    def generated(self, length: int = 200, seed: int = 0) -> dict:
        self.model.rng = np.random.default_rng(seed)
        out = self.model.sample(length)
        return {'mode': 'generated', 'space': SPACE, 'synthetic': True,
                't': np.arange(length).tolist(), 'y': out['y'].tolist(),
                'diagnostics': {'spectral_radius': out['rho']},
                'evidence': {'source': 'unconditional sample', 'model': self.model.provenance()},
                'uncertainty': {'type': 'distributional', 'note': 'one draw from the fitted process'}}

    def hypothetical(self, *args, **kwargs) -> dict:
        """Refused by design."""
        return {'mode': 'hypothetical', 'error': 'unsupported',
                'reason': ('V5 has no intervention model. Under Proposition 1 of THEORETICAL_FRAMEWORK.md, predictive '
                           'sufficiency does not imply interventional sufficiency, so a what-if rendered from this '
                           'model would be a fabricated effect. Supply an interventional dataset and a known '
                           'intervention mechanism before enabling this mode.'),
                'space': SPACE, 'evidence': {'source': 'none'}}


def demo_model(n_units: int = 8, seed: int = 0) -> WorldModel:
    return WorldModel(WorldModelConfig(n_units=n_units, lag=2, seed=seed))
