"""
SmartResQ Dashboard — An Intelligent Emergency Response Framework for Smart Cities
Streamlit visualization of the sensor-fusion stage:

  noisy IMU + GPS -> Kalman Fusion -> fused position / speed / heading

Run with (from the project root, e.g. helix_v2x_simulator/):
    streamlit run app.py

Data source (generate first via `python examples/run_full_pipeline.py`):
    examples/helix_pipeline_log.csv   -- per-tick fused state + errors
"""

import math
import os
import time

import re

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go
from plotly.subplots import make_subplots


st.set_page_config(page_title="SmartResQ Dashboard", layout="wide", page_icon="🚑")

def _stretch(fn):
    """Full-width kwargs that work on old and new Streamlit versions."""
    import inspect
    try:
        if "width" in inspect.signature(fn).parameters:
            return {"width": "stretch"}
    except (TypeError, ValueError):
        pass
    return {"use_container_width": True}


DATA_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(DATA_DIR, "examples", "helix_pipeline_log.csv")


@st.cache_data
def load_data(_mtime):
    return pd.read_csv(LOG_PATH)


LANDING_PATH = os.path.join(DATA_DIR, "landing.html")


def render_landing():
    """Home screen: the SmartResQ landing page, with a button into the dashboard."""
    st.button("Open the dashboard", type="primary",
              on_click=lambda: st.session_state.update(page=PAGE_DASH))
    if not os.path.exists(LANDING_PATH):
        st.info("landing.html not found. Put it in the same folder as app.py.")
        return
    html = open(LANDING_PATH, encoding="utf-8").read()
    # The page's own "See it run" link is only for the standalone file.
    html = re.sub(r"<section>\s*<h2>See it run</h2>.*?</section>", "", html, flags=re.S)
    components.html(html, height=2300, scrolling=True)


PAGE_HOME, PAGE_DASH, PAGE_ABOUT = "🏠 Home", "📊 Dashboard", "ℹ️ About"


def render_about():
    st.title("About SmartResQ")
    st.caption("An Intelligent Emergency Response Framework for Smart Cities")

    st.subheader("Overview")
    st.write(
        "SmartResQ is a smart-city project that helps an ambulance reach the hospital "
        "faster and more safely. The idea is to treat the trip as one connected system: "
        "the ambulance knows exactly where it is, warns only the drivers in its way, "
        "asks traffic signals to clear its path, and keeps the hospital informed."
    )

    st.subheader("The problem")
    st.write(
        "A siren tells people something is coming, but not from where or which way to "
        "move. Junctions stay red, drivers brake in the wrong place, and the hospital "
        "learns about the patient only at the door. In cities, GPS is also unreliable "
        "under flyovers and between tall buildings, so the vehicle can lose its position "
        "exactly when it needs it most."
    )

    st.subheader("Objectives")
    st.markdown(
        "- Keep the ambulance position accurate, even when GPS is lost.\n"
        "- Alert only the vehicles that are actually on the ambulance's path.\n"
        "- Clear junctions in proportion to how urgent the patient's condition is.\n"
        "- Send patient information ahead so the hospital is ready on arrival."
    )

    st.subheader("How it works")
    st.write(
        "The current stage focuses on position. A simulated ambulance drives a real "
        "road route in Pune (about 2.3 km). The simulation produces noisy GPS readings "
        "(5 per second) and noisy motion-sensor readings (100 per second), including a "
        "stretch where GPS is lost. A Kalman filter combines the two: it predicts movement "
        "from the motion sensor and corrects it whenever a GPS reading arrives. The "
        "Dashboard page shows the result next to the raw GPS so the improvement is visible."
    )

    st.subheader("Technologies")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Software**\n\n- Python, NumPy, pandas\n- Streamlit and Plotly\n- OpenStreetMap routing (OSRM)")
    with c2:
        st.markdown("**Planned hardware**\n\n- ESP32 board\n- MPU6050 motion sensor\n- NEO-6M GPS module")

    st.subheader("Where the project is now")
    st.write(
        "Stage 1 covers route and sensor simulation, Kalman-filter fusion and the live "
        "dashboard. Pickup and destination selection, geofencing, vehicle-to-infrastructure "
        "messaging and signal decisions come in the next stage."
    )


def blank_section(title, height=300):
    """A section that is not built yet: title + empty box, nothing inside."""
    st.subheader(title)
    st.markdown(
        f"<div style='height:{height}px;border:2px dashed rgba(128,128,128,0.4);"
        f"border-radius:10px;'></div>",
        unsafe_allow_html=True,
    )


def render_simulation_dashboard():
    """SmartResQ simulation dashboard."""
    if not os.path.exists(LOG_PATH):
        st.error(
            "No pipeline log found. Run `python examples/run_full_pipeline.py` from the "
            "project root first to generate the CSV logs."
        )
        return

    df = load_data(os.path.getmtime(LOG_PATH))

    # ---------- Sidebar ----------
    max_t = float(df["t"].max())
    playback_mode = st.sidebar.radio("Mode", ["Scrub timeline", "Auto-play"], index=0)

    if "sim_t" not in st.session_state:
        st.session_state.sim_t = max_t

    if playback_mode == "Auto-play":
        speed_mult = st.sidebar.slider("Playback speed (x realtime)", 1, 20, 8)
        play = st.sidebar.toggle("▶ Play", value=False)
    else:
        play = False

    if playback_mode == "Scrub timeline":
        sim_t = st.sidebar.slider("Time (s)", 0.0, max_t, st.session_state.sim_t, step=0.1)
        st.session_state.sim_t = sim_t
    else:
        sim_t = st.session_state.sim_t

    show_raw_gps = st.sidebar.checkbox("Show raw GPS trace", value=True)
    show_true = st.sidebar.checkbox("Show ground-truth trace", value=True)

    idx = (df["t"] - sim_t).abs().idxmin()
    current = df.loc[idx]

    # ---------- Header KPIs ----------
    st.title("SmartResQ: An Intelligent Emergency Response Framework for Smart Cities")
    st.caption("IMU + GPS Sensor Fusion (Kalman Filter)")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Speed", f"{current.fused_speed_mps*3.6:.1f} km/h")
    k2.metric("Heading", f"{current.fused_heading_deg:.0f}°")
    prev_row = df.loc[max(idx - 1, 0)]
    k3.metric("Position uncertainty (1σ)", f"{current.pos_uncertainty_m:.2f} m",
              delta=f"{current.pos_uncertainty_m - prev_row.pos_uncertainty_m:+.3f} m/tick",
              delta_color="inverse")
    k4.metric("Fused position error vs truth", f"{current.fused_error_m:.2f} m")
    gps_status = "🔴 DROPOUT" if current.in_dropout_zone else "🟢 LOCKED"
    k5.metric("GPS status", gps_status,
              delta=f"{current.gps_dropout_s:.1f}s since fix" if current.gps_dropout_s > 0.5 else None)

    blank_section("Pickup & Destination Selection", height=90)

    blank_section("Geofence Status", height=90)

    st.markdown("---")

    # ---------- Map + telemetry ----------
    map_col, telem_col = st.columns([2, 1])

    with map_col:
        st.subheader("Live Position — Raw GPS vs Kalman-Fused Track")
        fig_map = go.Figure()
        hist = df[df["t"] <= sim_t]

        # NOTE: go.Scattermapbox / layout.mapbox were removed in Plotly 6+ in favor
        # of the MapLibre-backed go.Scattermap / layout.map (same styles/keys,
        # no Mapbox account needed). Using the newer API here for forward compat.
        if show_true:
            fig_map.add_trace(go.Scattermap(
                lat=hist.true_lat, lon=hist.true_lon, mode="lines",
                line=dict(width=2, color="#9ca3af"), name="Ground truth", opacity=0.6,
            ))
        if show_raw_gps:
            gps_pts = hist.dropna(subset=["raw_gps_lat"])
            fig_map.add_trace(go.Scattermap(
                lat=gps_pts.raw_gps_lat, lon=gps_pts.raw_gps_lon, mode="markers",
                marker=dict(size=6, color="#f59e0b"), name="Raw GPS fixes",
            ))
        fig_map.add_trace(go.Scattermap(
            lat=hist.fused_lat, lon=hist.fused_lon, mode="lines",
            line=dict(width=4, color="#2563eb"), name="Kalman-fused track",
        ))
        fig_map.add_trace(go.Scattermap(
            lat=[current.fused_lat], lon=[current.fused_lon], mode="markers",
            marker=dict(size=16, color="#dc2626", symbol="circle"), name="Ambulance (now)",
        ))
        fig_map.update_layout(
            map=dict(style="open-street-map", zoom=15,
                     center=dict(lat=current.fused_lat, lon=current.fused_lon)),
            margin=dict(l=0, r=0, t=0, b=0), height=520,
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig_map, **_stretch(st.plotly_chart))

    with telem_col:
        st.subheader("Filter Confidence")
        hist_short = df[df["t"] <= sim_t].tail(300)
        fig_unc = go.Figure()
        fig_unc.add_trace(go.Scatter(x=hist_short.t, y=hist_short.pos_uncertainty_m,
                                      mode="lines", fill="tozeroy",
                                      line=dict(color="#2563eb"), name="1σ uncertainty (m)"))
        dropout_mask = hist_short.in_dropout_zone
        if dropout_mask.any():
            fig_unc.add_vrect(
                x0=hist_short[dropout_mask].t.min(), x1=hist_short[dropout_mask].t.max(),
                fillcolor="red", opacity=0.12, line_width=0, annotation_text="GPS dropout",
            )
        fig_unc.update_layout(height=230, margin=dict(l=10, r=10, t=10, b=10),
                               xaxis_title="t (s)", yaxis_title="meters")
        st.plotly_chart(fig_unc, **_stretch(st.plotly_chart))

        st.subheader("Speed & Heading")
        fig_th = make_subplots(specs=[[{"secondary_y": True}]])
        fig_th.add_trace(go.Scatter(x=hist_short.t, y=hist_short.fused_speed_mps * 3.6,
                                     name="Speed (km/h)", line=dict(color="#dc2626")), secondary_y=False)
        fig_th.add_trace(go.Scatter(x=hist_short.t, y=hist_short.fused_heading_deg,
                                     name="Heading (°)", line=dict(color="#7c3aed", dash="dot")), secondary_y=True)
        fig_th.update_layout(height=230, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_th, **_stretch(st.plotly_chart))

    st.markdown("---")

    # ---------- Filter accuracy comparison ----------
    st.subheader("Why Fusion Matters: Fused Error vs Raw GPS Error")
    c1, c2 = st.columns([2, 1])

    with c1:
        fig_err = go.Figure()
        fig_err.add_trace(go.Scatter(x=df.t, y=df.fused_error_m, name="Kalman-fused error (m)",
                                      line=dict(color="#2563eb")))
        valid_gps = df.dropna(subset=["raw_gps_error_m"])
        fig_err.add_trace(go.Scatter(x=valid_gps.t, y=valid_gps.raw_gps_error_m, name="Raw GPS fix error (m)",
                                      mode="markers", marker=dict(color="#f59e0b", size=5)))
        dropout_rows = df[df.in_dropout_zone]
        if len(dropout_rows):
            fig_err.add_vrect(x0=dropout_rows.t.min(), x1=dropout_rows.t.max(),
                               fillcolor="red", opacity=0.1, line_width=0,
                               annotation_text="GPS dropout zone (dead-reckoning only)")
        fig_err.add_vline(x=sim_t, line_dash="dash", line_color="gray")
        fig_err.update_layout(height=340, xaxis_title="t (s)", yaxis_title="Position error vs ground truth (m)",
                               margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig_err, **_stretch(st.plotly_chart))

    with c2:
        mean_fused = df.fused_error_m.mean()
        mean_gps = valid_gps.raw_gps_error_m.mean()
        improvement = (1 - mean_fused / mean_gps) * 100 if mean_gps > 0 else 0
        st.metric("Mean fused error", f"{mean_fused:.2f} m")
        st.metric("Mean raw GPS error", f"{mean_gps:.2f} m")
        st.metric("Net improvement", f"{improvement:.1f}%")
        dz_max = df[df.in_dropout_zone].pos_uncertainty_m.max() if df.in_dropout_zone.any() else 0
        st.metric("Peak uncertainty during dropout", f"{dz_max:.2f} m")
        st.caption(
            "During the simulated GPS dropout (underpass), the filter falls back to "
            "IMU dead-reckoning — position uncertainty grows smoothly instead of the "
            "track jumping or freezing, then snaps back tight the moment GPS reacquires."
        )

    st.markdown("---")

    st.markdown("---")

    # ---------- Run summary ----------
    st.subheader("Run Summary")
    R = 6371000.0
    lat_r = df.true_lat.map(math.radians)
    lon_r = df.true_lon.map(math.radians)
    dlat = lat_r.diff()
    dlon = (lon_r.diff()) * lat_r.map(math.cos)
    total_dist_m = float((R * (dlat**2 + dlon**2) ** 0.5).sum())
    duration_s = float(df.t.max() - df.t.min())
    dt = float(df.t.diff().median()) if len(df) > 1 else 0.0
    dropout_s = float(df.in_dropout_zone.sum() * dt)
    gps_valid = df.dropna(subset=["raw_gps_error_m"])
    summary = pd.DataFrame({
        "Metric": [
            "Route length (m)", "Duration (s)", "Max fused speed (km/h)",
            "GPS fixes received", "GPS dropout duration (s)",
            "Mean fused error (m)", "Max fused error (m)",
            "Mean raw GPS error (m)", "Max raw GPS error (m)",
        ],
        "Value": [
            f"{total_dist_m:.0f}", f"{duration_s:.1f}", f"{df.fused_speed_mps.max()*3.6:.1f}",
            f"{len(gps_valid)}", f"{dropout_s:.1f}",
            f"{df.fused_error_m.mean():.2f}", f"{df.fused_error_m.max():.2f}",
            f"{gps_valid.raw_gps_error_m.mean():.2f}", f"{gps_valid.raw_gps_error_m.max():.2f}",
        ],
    })
    st.dataframe(summary, hide_index=True, **_stretch(st.dataframe))

    st.markdown("---")

    # ---------- Raw sensor view ----------
    st.subheader("Raw Sensor Data vs Filtered Output")
    gp = df.dropna(subset=["raw_gps_lat"]).copy()
    gp_lat = gp.raw_gps_lat.map(math.radians)
    gp_lon = gp.raw_gps_lon.map(math.radians)
    step_m = R * (gp_lat.diff() ** 2 + (gp_lon.diff() * gp_lat.map(math.cos)) ** 2) ** 0.5
    gp["raw_speed_kmh"] = step_m / gp.t.diff() * 3.6
    gp = gp[gp.t <= sim_t]
    hist_all = df[df.t <= sim_t]

    r1, r2 = st.columns(2)
    with r1:
        fig_rs = go.Figure()
        fig_rs.add_trace(go.Scatter(x=gp.t, y=gp.raw_speed_kmh, mode="markers",
                                     marker=dict(color="#f59e0b", size=5),
                                     name="Speed from raw GPS fixes"))
        fig_rs.add_trace(go.Scatter(x=hist_all.t, y=hist_all.fused_speed_mps * 3.6,
                                     line=dict(color="#2563eb", width=3), name="Kalman-fused speed"))
        fig_rs.update_layout(height=320, xaxis_title="t (s)", yaxis_title="Speed (km/h)",
                              margin=dict(l=10, r=10, t=30, b=10),
                              legend=dict(orientation="h", yanchor="bottom", y=1.02))
        st.plotly_chart(fig_rs, **_stretch(st.plotly_chart))
        st.caption("Raw GPS speed jumps around from fix to fix; the filter output is smooth.")

    with r2:
        imu_cols = [c for c in df.columns
                    if any(k in c.lower() for k in ("accel", "gyro", "imu"))
                    and pd.api.types.is_numeric_dtype(df[c])]
        if imu_cols:
            fig_imu = go.Figure()
            for c in imu_cols[:4]:
                fig_imu.add_trace(go.Scatter(x=hist_all.t, y=hist_all[c], mode="lines", name=c,
                                              line=dict(width=1)))
            fig_imu.update_layout(height=320, xaxis_title="t (s)",
                                   margin=dict(l=10, r=10, t=30, b=10),
                                   legend=dict(orientation="h", yanchor="bottom", y=1.02))
            st.plotly_chart(fig_imu, **_stretch(st.plotly_chart))
            st.caption("Noisy IMU channels from the pipeline log.")
        else:
            fig_h = go.Figure()
            fig_h.add_trace(go.Scatter(x=hist_all.t, y=hist_all.pos_uncertainty_m, mode="lines",
                                        line=dict(color="#7c3aed"), name="1σ uncertainty (m)"))
            fig_h.update_layout(height=320, xaxis_title="t (s)", yaxis_title="meters",
                                 margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig_h, **_stretch(st.plotly_chart))
            st.caption("Raw IMU channels are not stored in the log, so filter uncertainty is shown instead.")

    # ---------- Not built yet ----------
    b1, b2 = st.columns(2)
    with b1:
        blank_section("V2X Message Log")
    with b2:
        blank_section("RSU Preemption Decisions")

    return {"playback_mode": playback_mode, "play": play, "sim_t": sim_t,
            "max_t": max_t, "speed_mult": speed_mult if playback_mode == "Auto-play" else 1}


# ---------- Page layout ----------
if "page" not in st.session_state:
    st.session_state.page = PAGE_HOME

st.sidebar.title("🚑 SmartResQ")
st.sidebar.markdown("**An Intelligent Emergency Response Framework for Smart Cities**")
st.sidebar.radio("Go to", [PAGE_HOME, PAGE_DASH, PAGE_ABOUT], key="page")
st.sidebar.markdown("---")

_state = None
if st.session_state.page == PAGE_HOME:
    render_landing()
elif st.session_state.page == PAGE_ABOUT:
    render_about()
else:
    _state = render_simulation_dashboard()

# ---------- Auto-play loop (original behaviour) ----------
if _state and _state["playback_mode"] == "Auto-play" and _state["play"]:
    next_t = _state["sim_t"] + 0.5 * _state["speed_mult"]
    if next_t > _state["max_t"]:
        next_t = 0.0
    st.session_state.sim_t = next_t
    time.sleep(0.3)
    st.rerun()
