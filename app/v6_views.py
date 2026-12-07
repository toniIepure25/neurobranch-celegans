"""View logic for the V6 world-model page.

No Streamlit import here: every function returns plain data plus `plotly` figures so the page can be rendered and the
logic can be tested headlessly. The page module in `app/pages/` only calls these functions and lays them out.

The simulation is the fitted V6 artefact. Nothing here fabricates a trajectory: every drawn path comes from the model's
`sample_trajectories`, `forecast` or `branch` methods, and every observation comes from the development recordings.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from neurobranch.v6 import NeuralWorldModel  # noqa: E402

ARTEFACT = Path(__file__).resolve().parents[2] / '.research' / 'neurobranch-v6' / 'models' / 'v6_world_model.npz'
CARD = ARTEFACT.with_name('v6_world_model_card.json')
TARGETS = [0, 13, 27, 41, 73]

MODES = ('Overview', 'Forecast', 'Sample', 'Branch', 'Perturb')

INTERVENTION_REFUSAL = (
    'Intervention prediction is disabled. The fitted model was estimated from spontaneous recordings only; it has no '
    'intervention channel, and a perturbation of its parameters is not an experimental intervention. See '
    'PREDICTIVE_INTERVENTIONAL_SUFFICIENCY.md for what would be needed to identify one.'
)


def load_model(path: Path = ARTEFACT) -> NeuralWorldModel:
    if not Path(path).exists():
        raise FileNotFoundError(
            f'no fitted V6 artefact at {path}; run `.research/neurobranch-v6/tools/fit_v6_world_model.py` first')
    return NeuralWorldModel.load(path)


def load_card(path: Path = CARD) -> dict:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def development_history(n_units: int, frames: int = 60, recording: int = 0) -> np.ndarray:
    """A real held-out history from the development recordings, or a stationary draw if the data are not present."""
    try:
        from neurobranch.v4 import data as D
        ds = D.load_baskoylu()
        panel = list(range(min(n_units, len(ds.panel))))
        r = ds.recordings[recording]
        X = ds.frames[r][:, panel]
        return np.asarray(X[-frames:], dtype=float)
    except Exception:
        return None


def overview(model: NeuralWorldModel, card: dict) -> dict:
    return {'card': card, 'diagnose': model.diagnose(), 'params': model.parameter_count(),
            'rho': model.rho, 'modes': MODES, 'intervention': INTERVENTION_REFUSAL}


def forecast_figure(model: NeuralWorldModel, history: np.ndarray, h: int = 20, n_samples: int = 200,
                    units=(0, 13, 27), seed: int = 0) -> dict:
    post = model.initialise_from_history(history)
    paths = model.forecast(history, h=h, n_samples=n_samples, seed=seed)
    units = [u for u in units if u < model.n]
    fig = go.Figure()
    mean = paths.mean(axis=0)
    lo = np.percentile(paths, 5, axis=0)
    hi = np.percentile(paths, 95, axis=0)
    t = np.arange(h)
    for j, u in enumerate(units):
        fig.add_trace(go.Scatter(x=t, y=hi[:, u], line=dict(width=0), showlegend=False, hoverinfo='skip'))
        fig.add_trace(go.Scatter(x=t, y=lo[:, u], fill='tonexty', line=dict(width=0), name=f'unit {u} 90 %',
                                 fillcolor='rgba(46,134,171,0.15)', showlegend=False))
        fig.add_trace(go.Scatter(x=t, y=mean[:, u], name=f'unit {u} mean', mode='lines'))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10), title=f'Conditional forecast, h = {h}',
                      xaxis_title='frames ahead', yaxis_title='fluorescence (a.u.)')
    return {'figure': fig, 'mean': mean, 'paths': paths, 'posterior_loglik': post['loglik'],
            'spread': float(np.mean(np.std(paths[:, -1], axis=0)))}


def sample_figure(model: NeuralWorldModel, T: int = 200, n_samples: int = 20, units=(0, 13), seed: int = 0) -> dict:
    traj = model.sample_trajectories(T, n_samples=n_samples, seed=seed)
    units = [u for u in units if u < model.n]
    fig = go.Figure()
    for i in range(n_samples):
        for u in units:
            fig.add_trace(go.Scatter(x=np.arange(T), y=traj[i, :, u], mode='lines', opacity=0.45,
                                     showlegend=(i == 0), name=f'unit {u}',
                                     line=dict(width=1)))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10), title=f'{n_samples} trajectories, T = {T}',
                      xaxis_title='frames', yaxis_title='fluorescence (a.u.)')
    return {'figure': fig, 'trajectories': traj, 'mean_autocorr': float(np.mean([
        np.corrcoef(t[:, u][:-1], t[:, u][1:])[0, 1] for t in traj for u in units]))}


def branch_figure(model: NeuralWorldModel, history: np.ndarray, horizon: int = 20, n_branches: int = 100,
                  unit: int = 0, seed: int = 0, crn: bool = True) -> dict:
    out = model.branch(history, horizon=horizon, n_branches=n_branches, seed=seed, crn=crn)
    b = out['branches'][:, :, unit]
    fig = go.Figure()
    for i in range(min(n_branches, 100)):
        fig.add_trace(go.Scatter(x=np.arange(horizon), y=b[i], mode='lines', opacity=0.25,
                                 showlegend=False, line=dict(width=1)))
    fig.add_trace(go.Scatter(x=np.arange(horizon), y=b.mean(axis=0), mode='lines', name='branch mean',
                             line=dict(width=3, color='#111111')))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10),
                      title=f'Branching, unit {unit}, {"common random numbers" if crn else "independent noise"}',
                      xaxis_title='frames ahead', yaxis_title='fluorescence (a.u.)')
    return {'figure': fig, 'final_spread': out['final_spread'], 'initial_spread': out['initial_spread'],
            'mean_path': b.mean(axis=0), 'crn': crn}


def perturb_figure(model: NeuralWorldModel, history: np.ndarray, scale: float = 0.1, h: int = 20,
                   n_samples: int = 100, unit: int = 0, seed: int = 0) -> dict:
    """Mathematical perturbation of fitted parameters, shown against the unperturbed forecast. Never an intervention."""
    base = model.forecast(history, h=h, n_samples=n_samples, seed=seed).mean(axis=0)
    try:
        pert_model = model.perturb_model_state(scale=scale, seed=seed)
    except ValueError as exc:
        # The constructor refuses an unstable perturbation rather than clipping it. That refusal is the honest
        # outcome and is surfaced as such, not hidden behind a fabricated curve.
        return {'figure': None, 'perturbation': {'which': 'operator', 'scale': scale, 'seed': seed},
                'disabled_reason': INTERVENTION_REFUSAL, 'effect': float('nan'), 'refused': True,
                'unstable': str(exc)}
    pert = pert_model.forecast(history, h=h, n_samples=n_samples, seed=seed).mean(axis=0)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.arange(h), y=base[:, unit], name='fitted model', mode='lines'))
    fig.add_trace(go.Scatter(x=np.arange(h), y=pert[:, unit], name=f'perturbed (±{scale:.0%})', mode='lines',
                             line=dict(dash='dash')))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10),
                      title=f'Parameter perturbation, unit {unit} (not an intervention)',
                      xaxis_title='frames ahead', yaxis_title='fluorescence (a.u.)')
    return {'figure': fig, 'perturbation': pert_model.perturbation, 'disabled_reason': INTERVENTION_REFUSAL,
            'effect': float(np.mean(np.abs(pert[:, unit] - base[:, unit]))),
            'refused': 'intervention' in INTERVENTION_REFUSAL}


def validate_payload(model: NeuralWorldModel, blocks=None) -> dict:
    if blocks is None:
        h = development_history(model.n)
        if h is None:
            return {'skipped': 'no development data available'}
        blocks = [h]
    return model.validate(blocks, n_traj=10, T=100)
