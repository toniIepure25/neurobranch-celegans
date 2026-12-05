"""V12 exploratory biological-dynamics page for NeuroBranch Studio.

This page is deliberately read-only.  It shows executed retrospective analyses
and diagnostics, never intervention predictions or a validated simulation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

APP = Path(__file__).resolve().parents[1]
if str(APP / "src") not in sys.path:
    sys.path.insert(0, str(APP / "src"))

from neurobranch.v12 import studio_api as api  # noqa: E402

st.set_page_config(page_title="NeuroBranch V12 dynamics", page_icon="🧠", layout="wide")
st.title("V12 — exploratory biological dynamics")
st.caption(
    "Retrospective, prior-used, within-recording analyses. Not independent confirmation, "
    "not a validated digital twin, and not a causal control result."
)
st.warning(
    "Every view below is exploratory. Stochastic rollouts and intervention prediction are disabled. "
    "Dunn has no verified animal map; Atanas animals were all prior-used.",
    icon="⚠️",
)


@st.cache_data(show_spinner=False)
def caps():
    return api.capabilities()


@st.cache_data(show_spinner=False)
def forecast_data():
    return api.forecast_payload()


@st.cache_data(show_spinner=False)
def population_data():
    return api.population_payload()


@st.cache_data(show_spinner=False)
def multiscale_data():
    return api.multiscale_payload()


@st.cache_data(show_spinner=False)
def behaviour_data():
    return api.behaviour_payload()


@st.cache_data(show_spinner=False)
def stochastic_data():
    return api.stochastic_diagnostics_payload()


def ratio_frame(payload, h_keys=("h1", "h5", "h10")):
    rows = []
    for h in h_keys:
        block = payload["models"].get(h, {})
        for name, d in block.items():
            rows.append(
                {
                    "horizon": h,
                    "model": name,
                    "ratio": d.get("geometric_ratio"),
                    "ci_low": d.get("ci_low_ratio"),
                    "ci_high": d.get("ci_high_ratio"),
                    "fraction_improved": d.get("fraction_improved"),
                }
            )
    return pd.DataFrame(rows)


def population_frame(payload, h):
    block = payload[h]
    rows = []
    for name, d in block.items():
        rows.append(
            {
                "model": name,
                "ratio": d.get("geometric_ratio"),
                "ci_low": d.get("ci_low_ratio"),
                "ci_high": d.get("ci_high_ratio"),
                "fraction_improved": d.get("fraction_improved"),
            }
        )
    return pd.DataFrame(rows)


tabs = st.tabs(
    [
        "Forecasting",
        "Population information",
        "Multiscale / spectral",
        "Neural–behaviour",
        "Stochastic diagnosis",
        "Contracts",
    ]
)

with tabs[0]:
    st.subheader("Retrospective fluorescence forecasting — Baskoylu 2026")
    p = forecast_data()
    st.caption(p["contract"])
    df = ratio_frame(p)
    show = df[df["horizon"] == "h1"].sort_values("ratio")
    fig = px.bar(
        show,
        x="ratio",
        y="model",
        orientation="h",
        error_x="ci_high",
        error_x_minus=show["ratio"] - show["ci_low"],
        color="ratio",
        color_continuous_scale="RdBu_r",
        range_color=(0.7, 2.0),
        labels={"ratio": "MSE ratio vs persistence (lower is better)"},
        height=380,
    )
    fig.add_vline(x=1.0, line_dash="dash", line_color="black")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(
        df.pivot(index="model", columns="horizon", values="ratio").round(4),
        use_container_width=True,
    )
    st.info(
        "The shifted-target control is part of the record: the local increment still gives "
        "0.963 on a target shifted by +97 frames, so most of its h1 gain is non-specific."
    )
    with st.expander("Per-recording scores and controls"):
        st.dataframe(pd.DataFrame(p["per_recording"]), use_container_width=True)
        st.json(p["models"].get("shifted_target_control", {}), expanded=False)

with tabs[1]:
    st.subheader("Does the population add information beyond own history?")
    p = population_data()
    st.caption(p["contract"])
    c1, c2 = st.columns(2)
    for col, h in ((c1, "h1"), (c2, "h5")):
        with col:
            st.markdown(f"**{h}**")
            st.dataframe(population_frame(p, h).round(4), use_container_width=True)
    st.error(
        "N1 is 0.990, but the shifted-other-neuron control is also 0.990. "
        "No credible incremental cross-neuron information survives the control."
    )

with tabs[2]:
    st.subheader("Multiscale and spectral diagnostics")
    p = multiscale_data()
    st.caption(p["contract"])
    rows = []
    for r in p["per_recording"]:
        ac = r.get("autocorrelation", {})
        sp = r.get("spectral", {})
        rows.append(
            {
                "recording": r.get("recording"),
                "n_frames": r.get("n_frames"),
                "n_units": r.get("n_units"),
                "dt_s": r.get("dt_s"),
                "ac1": ac.get("ac1"),
                "ac10": ac.get("ac10"),
                "ac20": ac.get("ac20"),
                "peak_hz": sp.get("peak_hz"),
                "concentration": sp.get("concentration"),
                "high_frequency_fraction": r.get("mean_high_frequency_fraction"),
            }
        )
    st.dataframe(pd.DataFrame(rows).round(4), use_container_width=True)
    st.markdown("**Local increment MSE ratio vs persistence by horizon**")
    hr = p["horizon_ratio"]
    hdf = pd.DataFrame(
        {
            "horizon": [int(k) for k in hr],
            "ratio": [v.get("local_increment_AR3") for v in hr.values()],
        }
    ).sort_values("horizon")
    st.plotly_chart(
        px.line(hdf, x="horizon", y="ratio", markers=True, height=300), use_container_width=True
    )
    st.warning(
        "Oscillator features are 2.48x worse than matched history (0/27 improved). "
        "The spectral peak is near one cycle per recording; this is not a stable oscillation."
    )
    st.json(p["oscillatory"], expanded=False)

with tabs[3]:
    st.subheader("Exploratory neural–behaviour reanalysis — Atanas 2023")
    p = behaviour_data()
    st.caption(p["contract"])
    cont = p["continuous"]
    rows = []
    for name in cont.get("h1", {}):
        rows.append(
            {
                "model": name,
                "h1_ratio": cont.get("h1", {}).get(name, {}).get("geometric_ratio"),
                "h1_low": cont.get("h1", {}).get(name, {}).get("ci_low_ratio"),
                "h1_high": cont.get("h1", {}).get(name, {}).get("ci_high_ratio"),
                "h5_ratio": cont.get("h5", {}).get(name, {}).get("geometric_ratio"),
                "h5_low": cont.get("h5", {}).get(name, {}).get("ci_low_ratio"),
                "h5_high": cont.get("h5", {}).get(name, {}).get("ci_high_ratio"),
            }
        )
    st.markdown("**Continuous velocity, ratio vs persistence**")
    st.dataframe(pd.DataFrame(rows).round(4), use_container_width=True)
    st.markdown("**Increment over behaviour history (B1)**")
    inc = pd.DataFrame(
        [
            {"contrast": k, **v}
            for k, v in p["incremental_vs_B1"].items()
        ]
    )
    st.dataframe(inc.round(4), use_container_width=True)
    st.markdown("**Binary reversal, proper scores**")
    cat = p["categorical"]
    cat_rows = []
    for h, block in cat.items():
        for name, d in block.items():
            cat_rows.append({"horizon": h, "model": name, **d})
    st.dataframe(pd.DataFrame(cat_rows).round(4), use_container_width=True)
    st.error(
        "Behaviour history dominates. B6's h1 gain is ~0.35% and the h5 interval includes 1. "
        "This is not causal neural control."
    )

with tabs[4]:
    st.subheader("Why the V11 stochastic rollout failed")
    p = stochastic_data()
    st.caption(p["contract"])
    d = p["diagnosis"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Companion spectral radius", f"{d.get('legacy_companion_spectral_radius', float('nan')):.6f}")
    c2.metric("Test/train variance", f"{d.get('test_window_to_train_variance_ratio', float('nan')):.3f}")
    c3.metric("Legacy Q trace", f"{d.get('legacy_Q_trace', float('nan')):.3f}")
    c4.metric("Analytic stationary ratio", f"{d.get('analytic_stationary_level_trace_ratio_legacy', float('nan')):.3f}")
    st.markdown(
        "The fitted covariance is roughly consistent with **training** stationarity, but the "
        "held-out windows have only 0.221x the training variance. Joint dependence is also "
        "under-modelled: h5 marginal coverage is 0.78 while joint 90% coverage is 0.28."
    )
    gate_rows = []
    for name, g in p["gate"].items():
        gate_rows.append({"correction": name, "passed": g["passed"], "failed": ", ".join(g.get("failed", []))})
    st.dataframe(pd.DataFrame(gate_rows), use_container_width=True)
    st.error(
        "No S0-S5 correction passes the frozen gate. S4 improves the variogram by only 1.7%. "
        "Stochastic rollouts are disabled; this is not a simulation or a digital twin."
    )

with tabs[5]:
    st.subheader("Capability and information contracts")
    cdf = pd.DataFrame(caps())
    st.dataframe(cdf, use_container_width=True)
    st.markdown(
        "**Enabled:** labelled exploratory forecasting, population diagnostic, multiscale/oscillator "
        "diagnostic, and neural-behaviour reanalysis.\n\n"
        "**Disabled:** stochastic rollout, covariance-consistent rollout, intervention prediction, "
        "and any digital-twin claim."
    )
    st.json(api.capabilities(), expanded=False)

st.divider()
st.caption(
    "No generated fluorescence is a validated digital twin. No intervention prediction is available. "
    "Dunn remains blocked on animal identity and preprocessing provenance."
)
