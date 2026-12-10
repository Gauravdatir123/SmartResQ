"""
SmartResQ Dashboard — An Intelligent Emergency Response Framework for Smart Cities
Streamlit visualization of the sensor-fusion stage:

  noisy IMU + GPS -> Kalman Fusion -> fused position / speed / heading

OFFLINE VERSION: no map tiles, no external API needed.
  - Map is drawn as a local x/y plot (metres east / north)
  - "Ask AI" falls back to a local rule-based answer engine when there is
    no API key or no internet

Run with (from the project root, e.g. helix_v2x_simulator/):
    streamlit run app.py

Data source (generate first via `python examples/run_full_pipeline.py`):
    examples/helix_pipeline_log.csv   -- per-tick fused state + errors
"""

import math
import os
import re
import time

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go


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


def to_local_xy(lat, lon, lat0, lon0):
    """Convert lat/lon (degrees) to metres east/north of a reference point."""
    R = 6371000.0
    x = (pd.Series(lon, dtype=float) - lon0).map(math.radians) * R * math.cos(math.radians(lat0))
    y = (pd.Series(lat, dtype=float) - lat0).map(math.radians) * R
    return x, y


def route_cumdist(df):
    """Distance travelled along the true path (metres) at every row."""
    R = 6371000.0
    lat = df.true_lat.map(math.radians)
    lon = df.true_lon.map(math.radians)
    step = R * (lat.diff() ** 2 + (lon.diff() * lat.map(math.cos)) ** 2) ** 0.5
    return step.fillna(0).cumsum()


SEL_OPTIONS = {
    "Route start": 0,
    "Checkpoint 1 (25% of route)": 25,
    "Checkpoint 2 (50% of route)": 50,
    "Checkpoint 3 (75% of route)": 75,
    "Route end": 100,
}
CUSTOM = "Enter coordinates..."


def _snap(df, cd, choice, lat, lon):
    """Snap a chosen location to the nearest point of the simulated route.
    Returns (row index, distance in metres between the chosen spot and the route)."""
    if choice in SEL_OPTIONS:
        total = float(cd.iloc[-1])
        return (cd - total * SEL_OPTIONS[choice] / 100).abs().idxmin(), 0.0
    R = 6371000.0
    dlat = (df.true_lat - lat).map(math.radians)
    dlon = (df.true_lon - lon).map(math.radians) * math.cos(math.radians(lat))
    d = R * (dlat ** 2 + dlon ** 2) ** 0.5
    i = d.idxmin()
    return i, float(d.loc[i])


def route_selection(df):
    """Return (cumulative distance, pickup index, destination index, pickup offset m, destination offset m).
    Choices live in st.session_state (pick_choice / dest_choice and optional lat/lon boxes)."""
    cd = route_cumdist(df)
    ss = st.session_state
    pick_i, pick_off = _snap(df, cd, ss.get("pick_choice", "Route start"),
                             ss.get("pick_lat", float(df.true_lat.iloc[0])),
                             ss.get("pick_lon", float(df.true_lon.iloc[0])))
    dest_i, dest_off = _snap(df, cd, ss.get("dest_choice", "Route end"),
                             ss.get("dest_lat", float(df.true_lat.iloc[-1])),
                             ss.get("dest_lon", float(df.true_lon.iloc[-1])))
    return cd, pick_i, dest_i, pick_off, dest_off


@st.cache_data
def load_data(_mtime):
    return pd.read_csv(LOG_PATH)


LANDING_PATH = os.path.join(DATA_DIR, "landing.html")


@st.cache_resource(show_spinner="Generating the simulation data (first run only)...")
def _generate_log():
    """Run examples/run_full_pipeline.py once if the CSV log is missing (e.g. on Streamlit Cloud).
    Raises on failure, so a failed attempt is not cached and is retried on the next run."""
    import subprocess
    import sys
    script = os.path.join(DATA_DIR, "examples", "run_full_pipeline.py")
    if not os.path.exists(script):
        raise RuntimeError("examples/run_full_pipeline.py was not found in the deployed files.")
    env = dict(os.environ, PYTHONPATH=DATA_DIR + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, script], cwd=DATA_DIR, env=env,
                       capture_output=True, text=True, timeout=240)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout or "unknown error")[-800:])
    return True


def ensure_log():
    """Return (ok, error_text). Builds the CSV log automatically when it is missing."""
    if os.path.exists(LOG_PATH):
        return True, None
    try:
        _generate_log()
        err = None
    except Exception as exc:
        err = str(exc)
    return os.path.exists(LOG_PATH), err


def _go(page):
    st.session_state.page = page


def _strip_external(html):
    """Remove external font links so the landing animation does not wait on the internet."""
    html = re.sub(r"<link[^>]+(fonts\.googleapis|fonts\.gstatic)[^>]*>", "", html, flags=re.I)
    html = re.sub(r"@import\s+url\([^)]*(fonts\.googleapis|fonts\.gstatic)[^)]*\)\s*;?", "", html, flags=re.I)
    return html


def render_landing():
    """Home screen: hero, animated walkthrough, and project info cards."""
    st.markdown(_CSS, unsafe_allow_html=True)

    # ---------- Hero ----------
    with st.container(border=True):
        h1, h2 = st.columns([3, 1])
        with h1:
            st.title("SmartResQ")
            st.markdown("<div class='sr-tag'>An Intelligent Emergency Response Framework for Smart Cities</div>",
                        unsafe_allow_html=True)
            st.write("An ambulance rates its patient, warns only the cars it needs to move, clears the "
                     "junction in proportion to urgency, and tells the hospital what is coming.")
        with h2:
            st.write("")
            st.button("Open the dashboard", type="primary", use_container_width=True,
                      on_click=_go, args=(PAGE_DASH,))
            st.button("About the project", use_container_width=True,
                      on_click=_go, args=(PAGE_ABOUT,))

    # ---------- Animated walkthrough ----------
    if os.path.exists(LANDING_PATH):
        html = open(LANDING_PATH, encoding="utf-8").read()
        html = _strip_external(html)
        html = re.sub(r"<header>.*?</header>", "", html, count=1, flags=re.S)   # hero is native now
        html = re.sub(r"<section>.*</section>", "", html, flags=re.S)           # info cards are native now
        html = html.replace("</head>", "<style>body{background:transparent!important;padding-block:8px!important}</style></head>", 1)
        components.html(html, height=840, scrolling=True)
    else:
        st.info("landing.html not found. Put it in the same folder as app.py to show the animation.")

    # ---------- What it does ----------
    st.subheader("What SmartResQ does")
    cards = [
        ("Knows exactly where it is", "Every other step depends on a trustworthy position, even under flyovers where GPS drops out."),
        ("Warns only the cars that matter", "Drivers on the ambulance’s path get a clear message. Cars on other roads are left alone."),
        ("Clears junctions by urgency", "The more critical the patient, the harder the signals are pushed to clear the way."),
        ("Gets the hospital ready", "Vitals are sent ahead, so the right team and room are waiting on arrival."),
    ]
    for col, (title, text) in zip(st.columns(4), cards):
        with col.container(border=True, height=170):
            st.markdown(f"**{title}**")
            st.caption(text)

    # ---------- Stage 1 flow ----------
    st.subheader("Stage 1: keeping the position accurate")
    st.write("GPS (5 readings per second) and a motion sensor (100 per second) are combined with a Kalman filter. "
             "It predicts movement from the motion sensor and corrects it whenever GPS arrives. When GPS is lost, "
             "it keeps going on the motion sensor alone and reports how unsure it has become.")
    steps = [("GPS + motion sensor", "simulated route", True), ("Kalman filter", "fused position", True),
             ("Live dashboard", "map and metrics", True), ("Geofence", "approach and clear zones", False),
             ("V2X messages", "ambulance to signal", False), ("Signal decision", "grant or deny", False)]
    for col, (name, sub, done) in zip(st.columns(6), steps):
        col.markdown(f"<div class='{'sr-done' if done else 'sr-next'}'>{name}<small>{sub}</small></div>",
                     unsafe_allow_html=True)
    st.caption("Solid outline: built in Stage 1. Dashed outline: next stage.")

    # ---------- Built with ----------
    st.subheader("Built with")
    w1, w2, w3 = st.columns(3)
    with w1.container(border=True, height=150):
        st.markdown("**Software**")
        st.caption("Python, NumPy, pandas, Streamlit, Plotly, and OpenStreetMap routing (OSRM).")
    with w2.container(border=True, height=150):
        st.markdown("**Planned hardware**")
        st.caption("ESP32 board with an MPU6050 motion sensor and a NEO-6M GPS module.")
    with w3.container(border=True, height=150):
        st.markdown("**Test route**")
        st.caption("About 2.3 km of real road in Pune, including a simulated GPS-dropout zone.")


PAGE_HOME, PAGE_DASH, PAGE_AI, PAGE_ABOUT = "🏠 Home", "📊 Dashboard", "💬 Ask AI", "ℹ️ About"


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


def ask_ai(question, facts):
    """Send the run facts + question to Claude. Returns (answer, error_message)."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        try:
            key = st.secrets.get("ANTHROPIC_API_KEY")
        except Exception:
            key = None
    if not key:
        return None, ("No API key found. Set the ANTHROPIC_API_KEY environment variable "
                      "(or add it to .streamlit/secrets.toml), then restart the app.")
    try:
        import anthropic
    except ImportError:
        return None, "The `anthropic` package is not installed. Run `pip install anthropic`."
    try:
        # Short timeout and no retries so the app fails fast when offline
        client = anthropic.Anthropic(api_key=key, timeout=8.0, max_retries=0)
        reply = client.messages.create(
            model="claude-sonnet-5-5",
            max_tokens=600,
            system=(
                "You are the assistant inside SmartResQ, a student project that simulates an "
                "ambulance driving a road route in Pune. A Kalman filter combines noisy GPS "
                "(5 Hz) and motion-sensor (100 Hz) data. Explain results in simple words. "
                "Use ONLY the facts provided. If the facts do not answer the question, say so. "
                "All data is simulated; do not claim real-world measurements."
            ),
            messages=[{"role": "user", "content": f"Run facts:\n{facts}\n\nQuestion: {question}"}],
        )
        return "".join(b.text for b in reply.content if getattr(b, "type", "") == "text"), None
    except Exception as exc:  # network, auth, rate limit, etc.
        return None, f"The AI request failed: {exc}"


def offline_answer(question, df, t):
    """Rule-based answers computed locally from the data. No internet, no API key."""
    q = question.lower()
    gps = df.dropna(subset=["raw_gps_error_m"])
    dt = float(df.t.diff().median()) if len(df) > 1 else 0.0
    dropout_s = float(df.in_dropout_zone.sum() * dt)
    mean_f = df.fused_error_m.mean()
    mean_r = gps.raw_gps_error_m.mean() if len(gps) else 0.0
    improve = (1 - mean_f / mean_r) * 100 if mean_r > 0 else 0.0
    peak = df[df.in_dropout_zone].pos_uncertainty_m.max() if df.in_dropout_zone.any() else 0.0
    cur = df.loc[(df.t - t).abs().idxmin()]

    if any(k in q for k in ["summar", "trip", "overview", "run"]):
        return (f"The simulated ambulance drove for {df.t.max() - df.t.min():.1f} s with a top speed of "
                f"{df.fused_speed_mps.max()*3.6:.1f} km/h. GPS was lost for about {dropout_s:.1f} s. "
                f"The Kalman filter kept the mean position error at {mean_f:.2f} m, against "
                f"{mean_r:.2f} m for raw GPS.")
    if any(k in q for k in ["better", "raw", "compar", "improv", "accura", "error"]):
        return (f"Mean fused error is {mean_f:.2f} m (max {df.fused_error_m.max():.2f} m). "
                f"Mean raw GPS error is {mean_r:.2f} m (max {gps.raw_gps_error_m.max():.2f} m). "
                f"That is about {improve:.0f}% lower error on average, because the filter blends "
                f"the smooth motion-sensor prediction with each noisy GPS fix.")
    if any(k in q for k in ["uncertain", "dropout", "drop out", "gps lost", "why"]):
        return (f"During a GPS dropout the filter has no position fixes to correct it, so it relies on "
                f"the motion sensor alone. Small sensor errors add up over time (drift), so the "
                f"uncertainty keeps growing. It peaked at {peak:.2f} m here. When GPS returns, the "
                f"uncertainty shrinks again.")
    if any(k in q for k in ["now", "current", "speed", "heading", "this moment"]):
        return (f"At t = {t:.1f} s: speed {cur.fused_speed_mps*3.6:.1f} km/h, heading "
                f"{cur.fused_heading_deg:.0f}°, uncertainty {cur.pos_uncertainty_m:.2f} m, "
                f"fused error {cur.fused_error_m:.2f} m, GPS "
                f"{'in dropout' if cur.in_dropout_zone else 'locked'}.")
    return ("Offline mode can answer questions about the trip summary, fused vs raw GPS accuracy, "
            "the GPS dropout and uncertainty, and the current speed or heading. Try one of the "
            "example questions.")


def build_facts(df, t):
    """Plain-text summary of the run that is sent to the AI with the question."""
    R = 6371000.0
    lat = df.true_lat.map(math.radians)
    lon = df.true_lon.map(math.radians)
    dist = float((R * (lat.diff() ** 2 + (lon.diff() * lat.map(math.cos)) ** 2) ** 0.5).sum())
    dt = float(df.t.diff().median()) if len(df) > 1 else 0.0
    dropout_s = float(df.in_dropout_zone.sum() * dt)
    gps = df.dropna(subset=["raw_gps_error_m"])
    peak = df[df.in_dropout_zone].pos_uncertainty_m.max() if df.in_dropout_zone.any() else 0
    cur = df.loc[(df.t - t).abs().idxmin()]
    return (
        f"Route length: {dist:.0f} m. Duration: {df.t.max() - df.t.min():.1f} s. "
        f"Max fused speed: {df.fused_speed_mps.max()*3.6:.1f} km/h.\n"
        f"GPS fixes received: {len(gps)}. GPS dropout duration: {dropout_s:.1f} s. "
        f"Peak position uncertainty during dropout: {peak:.2f} m.\n"
        f"Mean fused error: {df.fused_error_m.mean():.2f} m (max {df.fused_error_m.max():.2f} m). "
        f"Mean raw GPS error: {gps.raw_gps_error_m.mean():.2f} m (max {gps.raw_gps_error_m.max():.2f} m).\n"
        f"Currently viewing t = {t:.1f} s: speed {cur.fused_speed_mps*3.6:.1f} km/h, "
        f"heading {cur.fused_heading_deg:.0f} deg, uncertainty {cur.pos_uncertainty_m:.2f} m, "
        f"fused error {cur.fused_error_m:.2f} m, GPS {'in dropout' if cur.in_dropout_zone else 'locked'}."
    )


def render_ai_page():
    st.title("💬 Ask SmartResQ")
    st.caption("Ask the assistant about the simulated ambulance run. Works offline too.")
    ok, err = ensure_log()
    if not ok:
        st.error("No pipeline log found and it could not be generated automatically. "
                 "Run `python examples/run_full_pipeline.py` and include "
                 "`examples/helix_pipeline_log.csv` in the deployed files.")
        if err:
            st.code(err)
        return
    df = load_data(os.path.getmtime(LOG_PATH))
    t = float(st.session_state.get("sim_t", df.t.max()))
    facts = build_facts(df, t)

    st.write("Try one of these, or type your own question:")
    examples = [
        "Summarise this trip in three sentences.",
        "How much better is the filter than raw GPS?",
        "Why does the uncertainty rise during the GPS dropout?",
    ]
    cols = st.columns(len(examples))
    for c, ex in zip(cols, examples):
        c.button(ex, on_click=lambda e=ex: st.session_state.update(ai_q=e), key="ex_" + ex)

    with st.form("ask_form"):
        question = st.text_input("Your question", key="ai_q")
        asked = st.form_submit_button("Ask", type="primary")
    if asked and question.strip():
        with st.spinner("Thinking..."):
            answer, err = ask_ai(question.strip(), facts)
        offline = False
        if err:   # no key / no internet -> answer locally
            answer = offline_answer(question.strip(), df, t)
            offline = True
        st.session_state.ai_answer = (question.strip(), answer, offline)
    if "ai_answer" in st.session_state:
        q, a, offline = st.session_state.ai_answer
        st.markdown(f"**You asked:** {q}")
        st.info(a)
        if offline:
            st.caption("Offline mode: answered locally from the run data.")
    with st.expander("What the assistant knows about the run"):
        st.text(facts)
    st.caption("Online, answers come from an AI model reading these numbers. Offline, they come from "
               "simple local rules. Either way it only knows this simulated run.")


_CSS = """
<style>
.block-container { padding-top: 2.2rem; max-width: 1400px; }
h1 { font-size: clamp(1.6rem, 2.6vw, 2.2rem) !important; line-height: 1.2 !important; }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 12px; }
[data-testid="stMetric"] {
  border: 1px solid rgba(128,128,128,0.30); border-radius: 12px;
  background: rgba(128,128,128,0.06); padding: 12px 16px;
}
[data-testid="stMetricValue"] { font-size: 1.55rem; }
[data-testid="stMetricLabel"] p { white-space: normal; font-size: 0.82rem; opacity: 0.8; }
.sr-title { font-weight: 600; font-size: 1.05rem; margin: 0 0 0.6rem 0; }
.sr-blank { border: 2px dashed rgba(128,128,128,0.40); border-radius: 10px; }
section[data-testid="stSidebar"] hr { margin: 0.8rem 0; }
.sr-tag { color: #0b9a93; font-weight: 600; font-size: 1.1rem; margin: -0.4rem 0 0.6rem 0; }
.sr-done, .sr-next { border-radius: 10px; padding: 12px 10px; text-align: center; font-weight: 600;
  font-size: 0.9rem; min-height: 78px; display: flex; flex-direction: column; justify-content: center; }
.sr-done { border: 1.5px solid #0b9a93; background: rgba(11,154,147,0.10); }
.sr-next { border: 1.5px dashed rgba(128,128,128,0.55); opacity: 0.75; }
.sr-done small, .sr-next small { display: block; font-weight: 400; opacity: 0.75; font-size: 0.76rem; }
</style>
"""


_SIDEBAR_CSS = """
<style>
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top: 1rem; }
.sb-brand { font-size: 1.5rem; font-weight: 700; line-height: 1.2; margin: 0; }
.sb-tag { font-size: 0.78rem; opacity: 0.65; line-height: 1.4; margin: 0.3rem 0 0.4rem 0; }
.sb-label { font-size: 0.72rem; font-weight: 600; opacity: 0.55; margin: 1rem 0 0.4rem 0; }
.sb-foot { font-size: 0.74rem; opacity: 0.55; line-height: 1.4; margin-top: 1.2rem; }
section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 0.15rem; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label {
  width: 100%; margin: 0; padding: 0.5rem 0.75rem; border-radius: 8px; cursor: pointer;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child { display: none; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover { background: rgba(128,128,128,0.15); }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
  background: rgba(255,75,75,0.16); font-weight: 600;
}
section[data-testid="stSidebar"] hr { margin: 0.9rem 0; }
</style>
"""


def card_title(text):
    st.markdown(f"<div class='sr-title'>{text}</div>", unsafe_allow_html=True)


def blank_section(title, height=300):
    """A section that is not built yet: a card with a title and an empty box."""
    with st.container(border=True):
        card_title(title)
        st.markdown(f"<div class='sr-blank' style='height:{height}px'></div>", unsafe_allow_html=True)


def render_simulation_dashboard():
    """Dashboard page: key results are live, the remaining sections are placeholders."""
    st.markdown(_CSS, unsafe_allow_html=True)
    st.title("SmartResQ: An Intelligent Emergency Response Framework for Smart Cities")
    st.caption("IMU + GPS sensor fusion (Kalman filter) on a simulated ambulance route in Pune")

    ok, err = ensure_log()
    if not ok:
        st.error("No pipeline log found and it could not be generated automatically. "
                 "Run `python examples/run_full_pipeline.py` and make sure "
                 "`examples/helix_pipeline_log.csv` is included in the deployed files.")
        if err:
            st.code(err)
        return None
    df = load_data(os.path.getmtime(LOG_PATH))

    # ---------- Sidebar controls ----------
    st.sidebar.markdown("<div class='sb-label'>Playback</div>", unsafe_allow_html=True)
    max_t = float(df["t"].max())
    playback_mode = st.sidebar.radio("Mode", ["Scrub timeline", "Auto-play"], index=0)
    if "sim_t" not in st.session_state:
        st.session_state.sim_t = max_t
    speed_mult, play = 1, False
    if playback_mode == "Auto-play":
        speed_mult = st.sidebar.slider("Playback speed (x realtime)", 1, 20, 8)
        play = st.sidebar.toggle("▶ Play", value=False)
        sim_t = st.session_state.sim_t
    else:
        sim_t = st.sidebar.slider("Time (s)", 0.0, max_t, st.session_state.sim_t, step=0.1)
        st.session_state.sim_t = sim_t
    st.sidebar.markdown("<div class='sb-label'>Map layers</div>", unsafe_allow_html=True)
    show_raw_gps = st.sidebar.checkbox("Raw GPS fixes", value=True)
    show_true = st.sidebar.checkbox("Ground-truth path", value=True)

    idx = (df["t"] - sim_t).abs().idxmin()
    current = df.loc[idx]
    prev_row = df.loc[max(idx - 1, 0)]
    valid_gps = df.dropna(subset=["raw_gps_error_m"])

    # ---------- Trip setup: pickup and destination (top of page) ----------
    with st.container(border=True):
        card_title("Trip setup: choose pickup and destination")
        choices = list(SEL_OPTIONS) + [CUSTOM]
        c1, c2 = st.columns(2)
        with c1:
            st.selectbox("📍 Pickup location", choices, index=0, key="pick_choice")
            if st.session_state.get("pick_choice") == CUSTOM:
                a, b = st.columns(2)
                a.number_input("Pickup latitude", value=float(df.true_lat.iloc[0]), format="%.5f", key="pick_lat")
                b.number_input("Pickup longitude", value=float(df.true_lon.iloc[0]), format="%.5f", key="pick_lon")
        with c2:
            st.selectbox("🏥 Destination (hospital)", choices, index=len(SEL_OPTIONS) - 1, key="dest_choice")
            if st.session_state.get("dest_choice") == CUSTOM:
                a, b = st.columns(2)
                a.number_input("Destination latitude", value=float(df.true_lat.iloc[-1]), format="%.5f", key="dest_lat")
                b.number_input("Destination longitude", value=float(df.true_lon.iloc[-1]), format="%.5f", key="dest_lon")

        cd, pick_i, dest_i, pick_off, dest_off = route_selection(df)
        pk, ds = df.loc[pick_i], df.loc[dest_i]
        st.caption(f"Pickup: {pk.true_lat:.5f}, {pk.true_lon:.5f} ({cd.loc[pick_i]:.0f} m from route start)   →   "
                   f"Destination: {ds.true_lat:.5f}, {ds.true_lon:.5f} ({cd.loc[dest_i]:.0f} m from route start)")
        if pick_off > 50:
            st.caption(f"The pickup you entered is {pick_off:.0f} m from the simulated route, so it was moved to the nearest route point.")
        if dest_off > 50:
            st.caption(f"The destination you entered is {dest_off:.0f} m from the simulated route, so it was moved to the nearest route point.")

        if dest_i <= pick_i:
            st.warning("The destination is not after the pickup on this route. The simulated ambulance only "
                       "drives forward, so choose a destination further along the route.")
        else:
            leg_m = float(cd.loc[dest_i] - cd.loc[pick_i])
            leg_s = float(ds.t - pk.t)
            if sim_t < pk.t:
                status = "Heading to pickup"
            elif sim_t < ds.t:
                status = "Patient on board"
            else:
                status = "Arrived"
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Trip distance", f"{leg_m:.0f} m")
            m2.metric("Trip time", f"{leg_s:.1f} s")
            m3.metric("Average speed", f"{leg_m / leg_s * 3.6:.1f} km/h" if leg_s > 0 else "n/a")
            m4.metric("Trip status", status)

    # ---------- Row 1: live metrics ----------
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Speed", f"{current.fused_speed_mps*3.6:.1f} km/h")
    k2.metric("Heading", f"{current.fused_heading_deg:.0f}°")
    k3.metric("Position uncertainty (1σ)", f"{current.pos_uncertainty_m:.2f} m",
              delta=f"{current.pos_uncertainty_m - prev_row.pos_uncertainty_m:+.3f} m/tick",
              delta_color="inverse")
    k4.metric("Fused position error", f"{current.fused_error_m:.2f} m")
    k5.metric("GPS status", "Dropout" if current.in_dropout_zone else "Locked",
              delta=f"{current.gps_dropout_s:.1f}s since fix" if current.gps_dropout_s > 0.5 else None)

    # ---------- Row 2: offline map | filter charts ----------
    map_col, side_col = st.columns([2, 1])
    with map_col:
        with st.container(border=True):
            card_title("Live position: raw GPS vs Kalman-fused track (offline view)")
            lat0, lon0 = float(df.true_lat.iloc[0]), float(df.true_lon.iloc[0])
            hist = df[df["t"] <= sim_t]
            fig = go.Figure()

            if show_true:
                x, y = to_local_xy(hist.true_lat, hist.true_lon, lat0, lon0)
                fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name="Ground truth",
                                         line=dict(width=2, color="#9ca3af"), opacity=0.6))
            if show_raw_gps:
                pts = hist.dropna(subset=["raw_gps_lat"])
                x, y = to_local_xy(pts.raw_gps_lat, pts.raw_gps_lon, lat0, lon0)
                fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name="Raw GPS fixes",
                                         marker=dict(size=6, color="#f59e0b")))
            x, y = to_local_xy(hist.fused_lat, hist.fused_lon, lat0, lon0)
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name="Kalman-fused track",
                                     line=dict(width=4, color="#2563eb")))
            cx, cy = to_local_xy([current.fused_lat], [current.fused_lon], lat0, lon0)
            fig.add_trace(go.Scatter(x=cx, y=cy, mode="markers", name="Ambulance (now)",
                                     marker=dict(size=16, color="#dc2626")))

            # Pickup and destination markers
            _cd, _pi, _di, _po, _do = route_selection(df)
            _pk, _ds = df.loc[_pi], df.loc[_di]
            mx, my = to_local_xy([_pk.true_lat, _ds.true_lat], [_pk.true_lon, _ds.true_lon], lat0, lon0)
            fig.add_trace(go.Scatter(x=[mx.iloc[0]], y=[my.iloc[0]], mode="markers+text",
                                     text=["Pickup"], textposition="top center", name="Pickup",
                                     marker=dict(size=16, color="#16a34a", symbol="circle",
                                                 line=dict(width=2, color="white"))))
            fig.add_trace(go.Scatter(x=[mx.iloc[1]], y=[my.iloc[1]], mode="markers+text",
                                     text=["Destination"], textposition="top center", name="Destination",
                                     marker=dict(size=16, color="#dc2626", symbol="circle",
                                                 line=dict(width=2, color="white"))))

            # Fixed bounds so the view does not jump while scrubbing
            ax, ay = to_local_xy(df.true_lat, df.true_lon, lat0, lon0)
            pad = 40
            fig.update_layout(
                xaxis=dict(title="East (m)", range=[ax.min() - pad, ax.max() + pad], showgrid=True),
                yaxis=dict(title="North (m)", range=[ay.min() - pad, ay.max() + pad],
                           scaleanchor="x", scaleratio=1, showgrid=True),
                margin=dict(l=0, r=0, t=0, b=0), height=460,
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig, **_stretch(st.plotly_chart))
    with side_col:
        blank_section("Filter confidence", height=190)
        blank_section("Speed & heading", height=190)

    # ---------- Row 3: run summary | error comparison ----------
    sum_col, fus_col = st.columns([1, 2])
    with sum_col:
        with st.container(border=True):
            card_title("Run summary")
            R = 6371000.0
            lat_r, lon_r = df.true_lat.map(math.radians), df.true_lon.map(math.radians)
            dist = float((R * (lat_r.diff() ** 2 + (lon_r.diff() * lat_r.map(math.cos)) ** 2) ** 0.5).sum())
            dt = float(df.t.diff().median()) if len(df) > 1 else 0.0
            summary = pd.DataFrame({
                "Metric": ["Route length (m)", "Duration (s)", "Max speed (km/h)",
                           "GPS fixes received", "GPS dropout (s)"],
                "Value": [f"{dist:.0f}", f"{df.t.max() - df.t.min():.1f}",
                          f"{df.fused_speed_mps.max()*3.6:.1f}", f"{len(valid_gps)}",
                          f"{df.in_dropout_zone.sum() * dt:.1f}"],
            })
            st.dataframe(summary, hide_index=True, height=215, **_stretch(st.dataframe))
    with fus_col:
        blank_section("Why fusion matters: fused error vs raw GPS error", height=215)

    # ---------- Row 4: planned features ----------
    blank_section("Geofence status", height=140)

    # ---------- Row 5: sensor view ----------
    blank_section("Raw sensor data vs filtered output", height=220)

    # ---------- Row 6: V2X ----------
    b1, b2 = st.columns(2)
    with b1:
        blank_section("V2X message log", height=220)
    with b2:
        blank_section("RSU preemption decisions", height=220)

    return {"playback_mode": playback_mode, "play": play, "sim_t": sim_t,
            "max_t": max_t, "speed_mult": speed_mult}


# ---------- Page layout ----------
if "page" not in st.session_state:
    st.session_state.page = PAGE_HOME

st.markdown(_SIDEBAR_CSS, unsafe_allow_html=True)
st.sidebar.markdown(
    "<div class='sb-brand'>🚑 SmartResQ</div>"
    "<div class='sb-tag'>An Intelligent Emergency Response Framework for Smart Cities</div>"
    "<div class='sb-label'>Menu</div>",
    unsafe_allow_html=True,
)
st.sidebar.radio("Go to", [PAGE_HOME, PAGE_DASH, PAGE_AI, PAGE_ABOUT], key="page",
                 label_visibility="collapsed")
st.sidebar.markdown("---")

_state = None
if st.session_state.page == PAGE_HOME:
    render_landing()
elif st.session_state.page == PAGE_AI:
    render_ai_page()
elif st.session_state.page == PAGE_ABOUT:
    render_about()
else:
    _state = render_simulation_dashboard()

st.sidebar.markdown("<div class='sb-foot'>Stage 1 · simulated data<br>Pune test route</div>", unsafe_allow_html=True)

# ---------- Auto-play loop ----------
if _state and _state["playback_mode"] == "Auto-play" and _state["play"]:
    next_t = _state["sim_t"] + 0.5 * _state["speed_mult"]
    if next_t > _state["max_t"]:
        next_t = 0.0
    st.session_state.sim_t = next_t
    time.sleep(0.3)
    st.rerun()
