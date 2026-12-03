"""V6 world-model page for NeuroBranch Studio.

Launch:  streamlit run "app/pages/V6_World_Model.py"
or from the main app's sidebar once Streamlit has discovered `app/pages/`.

All five modes render real fitted outputs from the V6 artefact:
  Overview  -- the model card, parameters, spectral radius, provenance
  Forecast  -- conditional forecast from a real held-out development history
  Sample    -- unconditional trajectories from the fitted stationary law
  Branch    -- branches from one posterior, with common random numbers
  Perturb   -- a *mathematical* parameter perturbation, with intervention prediction disabled

The intervention mode is disabled by construction: the model has no intervention channel and the page says so before
showing anything else.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import streamlit as st

APP = Path(__file__).resolve().parents[1]
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import v6_views as V  # noqa: E402

st.set_page_config(page_title='NeuroBranch V6 world model', page_icon='🧠', layout='wide')
st.title('V6 neural world model')
st.caption('Fitted on development calcium recordings. Every curve is a model output or an observation; none is an '
           'intervention, and no trajectory is fabricated.')
st.warning(V.INTERVENTION_REFUSAL, icon='🚫')


@st.cache_resource(show_spinner='Loading the fitted V6 artefact …')
def get_model():
    return V.load_model(), V.load_card()


try:
    model, card = get_model()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

with st.sidebar:
    st.header('Controls')
    mode = st.radio('Mode', V.MODES)
    seed = st.number_input('Seed', 0, 10_000, 0, step=1)
    unit = st.selectbox('Unit', [0, 13, 27, 41, 73, 1, 2, 3])
    horizon = st.slider('Horizon (frames)', 5, 60, 20)
    n_samples = st.slider('Samples / branches', 10, 400, 100, step=10)
    st.divider()
    st.caption(f'rho = {model.rho:.4f} · {model.parameter_count()["total"]:,} parameters')
    st.caption(card['config']['space_note'])

if mode == 'Overview':
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Spectral radius', f'{model.rho:.4f}')
    c2.metric('Parameters', f'{model.parameter_count()["total"]:,}')
    c3.metric('Units', model.n)
    c4.metric('Lag', model.L)
    st.subheader('Model card')
    st.json({k: card[k] for k in ('name', 'config', 'intended_use', 'limitations', 'identifiability', 'provenance')})
    st.subheader('Diagnostics')
    st.json(V.overview(model, card)['diagnose'])

elif mode == 'Forecast':
    st.subheader('Conditional forecast from a held-out history')
    history = V.development_history(model.n, frames=60)
    if history is None:
        history = model.sample_trajectories(60, 1, seed=int(seed), burn_in=0)[0]
        st.info('Development data not found; the history is a draw from the fitted stationary law, not an observation.')
    else:
        st.caption('History: the last 60 frames of a development recording (not used in fitting).')
    out = V.forecast_figure(model, history, h=horizon, n_samples=int(n_samples), units=[unit], seed=int(seed))
    st.plotly_chart(out['figure'], use_container_width=True)
    a, b = st.columns(2)
    a.metric('Posterior log-likelihood', f'{out["posterior_loglik"]:.1f}')
    b.metric('Final spread', f'{out["spread"]:.4f}')

elif mode == 'Sample':
    st.subheader('Unconditional trajectories from the fitted law')
    out = V.sample_figure(model, T=horizon * 10, n_samples=min(int(n_samples), 30), units=[unit], seed=int(seed))
    st.plotly_chart(out['figure'], use_container_width=True)
    st.metric('Mean lag-1 autocorrelation', f'{out["mean_autocorr"]:.4f}')

elif mode == 'Branch':
    st.subheader('Branches from one posterior')
    crn = st.toggle('Common random numbers', value=True)
    history = V.development_history(model.n, frames=60)
    if history is None:
        history = model.sample_trajectories(60, 1, seed=int(seed), burn_in=0)[0]
    out = V.branch_figure(model, history, horizon=horizon, n_branches=int(n_samples), unit=unit,
                          seed=int(seed), crn=crn)
    st.plotly_chart(out['figure'], use_container_width=True)
    a, b = st.columns(2)
    a.metric('Final spread', f'{out["final_spread"]:.4f}')
    b.metric('Initial spread', f'{out["initial_spread"]:.4f}')
    st.caption('With common random numbers the noise is shared, so differences between branches are attributable to '
               'the sampled initial condition.')

else:
    st.subheader('Mathematical parameter perturbation')
    st.error(V.INTERVENTION_REFUSAL, icon='🚫')
    scale = st.slider('Perturbation scale', 0.0, 0.5, 0.1, step=0.01)
    st.button('Predict intervention effect', disabled=True,
              help='Disabled: the model has no intervention channel and the data are observational.')
    history = V.development_history(model.n, frames=60)
    if history is None:
        history = model.sample_trajectories(60, 1, seed=int(seed), burn_in=0)[0]
    out = V.perturb_figure(model, history, scale=scale, h=horizon, n_samples=int(n_samples), unit=unit, seed=int(seed))
    st.plotly_chart(out['figure'], use_container_width=True)
    st.json(out['perturbation'])
    st.metric('Mean absolute effect on the mean path', f'{out["effect"]:.4f}')
