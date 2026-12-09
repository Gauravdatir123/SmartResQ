"""
HELIX — Project Status & Under-Development UI
==============================================

Presentation layer for the mid-project submission. It renders:

  * Project Development Status (progress indicator, Phase 1 / Phase 2 summary)
  * Phase 1 - Completed Modules      (real, working, tested code)
  * Phase 2 - Modules Under Development  (placeholders ONLY - no functionality)
  * Future Development Roadmap

IMPORTANT: Everything in the Phase 2 panels is a static placeholder. They do
not read sensors, call APIs, open serial ports or send data. They exist to
show what is planned and to reserve space in the interface. When a module is
implemented, move its entry from PHASE2_MODULES to PHASE1_MODULES (and
replace its placeholder panel with the real widget) - the progress indicator
is computed from these two lists.
"""

import streamlit as st

# --------------------------------------------------------------------------
# Module registry (single source of truth for the progress indicator)
# --------------------------------------------------------------------------

PHASE1_MODULES = [
    {
        "icon": "🛣️",
        "name": "Route & Sensor Simulation (GPS + IMU)",
        "desc": "Ambulance drive along a real ~2.3 km OSRM road route in Pune, with "
                "curvature-aware speed limits and simulated noisy IMU (100 Hz) and "
                "GPS (5 Hz) data, including a GPS-dropout zone.",
        "file": "helix_v2x/estimation/road_route.py, simulate_route.py",
    },
    {
        "icon": "🧮",
        "name": "Kalman Filter Sensor Fusion",
        "desc": "5-state Extended Kalman Filter (IMU predict / GPS update) with "
                "dead-reckoning during dropout and uncertainty tracking.",
        "file": "helix_v2x/estimation/kalman_fusion.py",
    },
    {
        "icon": "📍",
        "name": "Geofencing Engine",
        "desc": "Approach / preempt / clearance rings per intersection with a "
                "state machine (IDLE → APPROACH → PREEMPT → EXIT_CLEARED) and "
                "bearing-based inbound-lane resolution.",
        "file": "helix_v2x/geofence/geofence.py",
    },
    {
        "icon": "📡",
        "name": "V2X BSM / SRM Messaging",
        "desc": "J2735-style Basic Safety Message and Signal Request Message with "
                "SpecialVehicleExtensions (siren / lightbar), encoded to binary wire bytes.",
        "file": "helix_v2x/messages/bsm.py, srm.py, special_vehicle_extensions.py",
    },
    {
        "icon": "🚦",
        "name": "Mock Roadside Unit (RSU)",
        "desc": "Simulated RSU that decodes SRM bytes and grants or denies "
                "preemption using role, distance, speed, bearing/lane and "
                "active-response checks.",
        "file": "helix_v2x/rsu/mock_rsu.py",
    },
    {
        "icon": "📊",
        "name": "Streamlit Dashboard & Visualisation",
        "desc": "Live map, filter-confidence plots, fused-vs-raw GPS error "
                "comparison and V2X / RSU decision log (Simulation Dashboard tab).",
        "file": "app.py",
    },
]

PHASE2_MODULES = [
    {
        "icon": "🛰️",
        "name": "Live GPS Tracking",
        "desc": "Track the ambulance's real position in real time from a physical "
                "GPS receiver, replacing the simulated GPS fixes.",
    },
    {
        "icon": "🗺️",
        "name": "Real-World Route Navigation",
        "desc": "Compute and follow driving routes between arbitrary real-world "
                "locations. Currently only one pre-fetched route is embedded.",
    },
    {
        "icon": "📌",
        "name": "Pickup & Destination Selection",
        "desc": "Let an operator choose the patient pickup point and the hospital "
                "destination that the route will be generated for.",
    },
    {
        "icon": "🚥",
        "name": "Real Traffic Signal Connectivity",
        "desc": "Connect to real traffic-signal controllers or signal data. "
                "Today only simulated intersections are used.",
    },
    {
        "icon": "🔌",
        "name": "ESP32 Hardware Integration",
        "desc": "Run sensor fusion and V2X messaging on an ESP32 with MPU6050 "
                "(IMU) and NEO-6M (GPS) hardware, replacing simulated sensors.",
    },
    {
        "icon": "📶",
        "name": "Real-Time RSU Communication",
        "desc": "Transmit BSM / SRM over a real radio link (e.g. ESP-NOW) to a "
                "physical RSU instead of passing bytes in memory.",
    },
]

ROADMAP = [
    {
        "phase": "Phase 1", "title": "Simulation Core", "status": "Completed",
        "items": ["Route + GPS/IMU simulation", "Kalman fusion", "Geofencing",
                  "BSM / SRM messaging", "Mock RSU", "Streamlit dashboard"],
    },
    {
        "phase": "Phase 2", "title": "Real-World Modules", "status": "Under Development",
        "items": ["Live GPS tracking", "Real-world route navigation",
                  "Pickup & destination selection", "Real traffic-signal connectivity",
                  "ESP32 hardware integration", "Real-time RSU communication"],
    },
    {
        "phase": "Phase 3", "title": "Integration & Testing", "status": "Planned",
        "items": ["Connect Phase 2 modules to the existing pipeline",
                  "Hardware-in-the-loop testing", "Field / drive tests",
                  "Port core logic to ESP32 C++"],
    },
    {
        "phase": "Phase 4", "title": "Hardening & Final Submission", "status": "Planned",
        "items": ["Message authentication (IEEE 1609.2-style signing)",
                  "Performance and reliability evaluation",
                  "Final documentation and demo"],
    },
]

_STATUS_COLORS = {"Completed": "#10b981", "Under Development": "#f59e0b", "Planned": "#6b7280"}

_CSS = """
<style>
.hx-banner {
  padding: 22px 26px; border-radius: 14px; margin-bottom: 18px;
  background: linear-gradient(135deg, rgba(37,99,235,0.18), rgba(124,58,237,0.14));
  border: 1px solid rgba(37,99,235,0.35);
}
.hx-banner h2 { margin: 0 0 4px 0; padding: 0; }
.hx-banner p  { margin: 0; opacity: 0.8; }
.hx-badge {
  display: inline-block; padding: 3px 10px; border-radius: 999px;
  font-size: 0.72rem; font-weight: 700; letter-spacing: 0.04em;
  text-transform: uppercase; white-space: nowrap;
}
.hx-card {
  padding: 16px 18px; border-radius: 12px; margin-bottom: 14px; min-height: 150px;
  border: 1px solid rgba(128,128,128,0.30); background: rgba(128,128,128,0.06);
}
.hx-card h4 { margin: 0 0 6px 0; padding: 0; font-size: 1.05rem; }
.hx-card p  { margin: 8px 0 0 0; font-size: 0.9rem; opacity: 0.85; }
.hx-card .hx-file { font-family: monospace; font-size: 0.75rem; opacity: 0.6; margin-top: 8px; }
.hx-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.hx-dev { border-left: 4px solid #f59e0b; }
.hx-done { border-left: 4px solid #10b981; }
.hx-reserved {
  margin-top: 12px; height: 110px; border-radius: 10px;
  border: 2px dashed rgba(128,128,128,0.45);
  display: flex; align-items: center; justify-content: center; text-align: center;
  font-size: 0.8rem; opacity: 0.55; padding: 8px;
  background: repeating-linear-gradient(45deg, transparent, transparent 10px,
              rgba(128,128,128,0.06) 10px, rgba(128,128,128,0.06) 20px);
}
.hx-bar { height: 16px; border-radius: 999px; background: rgba(128,128,128,0.25); overflow: hidden; }
.hx-bar > div { height: 100%; background: linear-gradient(90deg,#10b981,#2563eb); }
.hx-road { border-top: 4px solid; border-radius: 10px; padding: 14px 14px 6px 14px;
           border: 1px solid rgba(128,128,128,0.30); background: rgba(128,128,128,0.06); min-height: 250px; }
.hx-road ul { padding-left: 18px; margin: 8px 0; font-size: 0.85rem; }
</style>
"""


def _badge(text: str) -> str:
    color = _STATUS_COLORS.get(text, "#6b7280")
    return (f"<span class='hx-badge' style='background:{color}22;color:{color};"
            f"border:1px solid {color}'>{text}</span>")


def progress_summary():
    """Return (percent, n_done, n_total) computed from the module registry."""
    done, pending = len(PHASE1_MODULES), len(PHASE2_MODULES)
    total = done + pending
    return round(100 * done / total), done, total


def inject_css():
    st.markdown(_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Section renderers
# --------------------------------------------------------------------------

def render_project_status():
    """Project Development Status, Phase 1, Phase 2 summary, and roadmap."""
    inject_css()
    pct, done, total = progress_summary()

    st.markdown(
        "<div class='hx-banner'><h2>🚑 HELIX V2X — Smart Ambulance Priority System</h2>"
        "<p>Mid-Project Submission · Project Development Status</p></div>",
        unsafe_allow_html=True,
    )

    # ---- Progress indicator ----
    st.subheader("Project Development Status")
    m1, m2, m3 = st.columns(3)
    m1.metric("Overall progress", f"{pct}%")
    m2.metric("Phase 1 — Completed modules", f"{done} / {total}")
    m3.metric("Phase 2 — Implemented modules", f"0 / {len(PHASE2_MODULES)}")
    st.markdown(
        f"<div class='hx-bar'><div style='width:{pct}%'></div></div>"
        f"<div style='font-size:0.8rem;opacity:0.7;margin-top:4px'>"
        f"{done} of {total} planned modules complete. The simulation core is "
        f"finished; the real-world integration modules are still to be built.</div>",
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # ---- Phase 1 ----
    st.subheader("Phase 1 — Completed Modules")
    st.caption("Working, tested code. All data is simulated; see the Simulation Dashboard tab.")
    cols = st.columns(2)
    for i, m in enumerate(PHASE1_MODULES):
        with cols[i % 2]:
            st.markdown(
                f"<div class='hx-card hx-done'><div class='hx-top'><h4>{m['icon']} {m['name']}</h4>"
                f"{_badge('Completed')}</div><p>{m['desc']}</p>"
                f"<div class='hx-file'>{m['file']}</div></div>",
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # ---- Phase 2 summary ----
    st.subheader("Phase 2 — Modules Under Development")
    st.caption("Not yet implemented. Open the Under Development tab for the reserved module panels.")
    cols = st.columns(3)
    for i, m in enumerate(PHASE2_MODULES):
        with cols[i % 3]:
            st.markdown(
                f"<div class='hx-card hx-dev' style='min-height:110px'><div class='hx-top'>"
                f"<h4>{m['icon']} {m['name']}</h4></div>{_badge('Under Development')}</div>",
                unsafe_allow_html=True,
            )

    st.markdown("---")
    render_roadmap()


def render_roadmap():
    st.subheader("Future Development Roadmap")
    cols = st.columns(len(ROADMAP))
    for col, stage in zip(cols, ROADMAP):
        color = _STATUS_COLORS[stage["status"]]
        items = "".join(f"<li>{x}</li>" for x in stage["items"])
        col.markdown(
            f"<div class='hx-road' style='border-top-color:{color}'>"
            f"<div style='font-size:0.75rem;opacity:0.7'>{stage['phase']}</div>"
            f"<b>{stage['title']}</b><br>{_badge(stage['status'])}<ul>{items}</ul></div>",
            unsafe_allow_html=True,
        )
    st.caption("Roadmap stages are planned scope, not committed dates.")


def render_under_development():
    """Placeholder panels for every Phase 2 module. No functionality by design."""
    inject_css()
    st.markdown(
        "<div class='hx-banner'><h2>🚧 Modules Under Development</h2>"
        "<p>These sections are not implemented yet. The panels are placeholders — "
        "nothing here uses live data or hardware.</p></div>",
        unsafe_allow_html=True,
    )
    cols = st.columns(2)
    for i, m in enumerate(PHASE2_MODULES):
        with cols[i % 2]:
            st.markdown(
                f"<div class='hx-card hx-dev'><div class='hx-top'><h4>{m['icon']} {m['name']}</h4>"
                f"{_badge('Under Development')}</div><p>{m['desc']}</p>"
                f"<div class='hx-reserved'>Reserved for future implementation</div></div>",
                unsafe_allow_html=True,
            )
