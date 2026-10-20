"""
Animation Viewer Component — Tab 3
Embeds the Vidigi HTML animation in an iframe, provides controls
and download options, and shows raw event log sub-tab.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Optional

import streamlit as st


def render_animation_viewer(pipeline_state=None) -> None:
    """
    Render the Animation Viewer tab.
    Shows Vidigi animated digital twin or a helpful placeholder.

    Args:
        pipeline_state: PipelineState with animation_html (may be None).
    """
    animation_html: Optional[str] = None
    if pipeline_state:
        animation_html = getattr(pipeline_state, "animation_html", None)
    if not animation_html:
        animation_html = st.session_state.get("animation_html", None)

    # ── Header ─────────────────────────────────────────────────────────────────
    col_h, col_tag = st.columns([3, 1])
    with col_h:
        st.markdown("### 🎬 Animation Viewer")
        st.caption("Interactive Vidigi 2D Animated Digital Twin")
    with col_tag:
        if animation_html:
            st.markdown('<span class="tag green">Ready</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="tag">Pending</span>', unsafe_allow_html=True)

    if not animation_html:
        # Check if we have simulation data to generate animation on-demand
        event_log = getattr(pipeline_state, "event_log_df", None) if pipeline_state else st.session_state.get("event_log_df")
        epdf = getattr(pipeline_state, "event_position_df", None) if pipeline_state else None
        if epdf is None:
            # Try to build spatial layout if IR exists
            ir = getattr(pipeline_state, "simulation_ir", None) if pipeline_state else st.session_state.get("simulation_ir")
            if ir:
                try:
                    from src.agents.spatial_agent import SpatialAgent
                    sa = SpatialAgent(st.session_state.get("settings", {}))
                    res = sa.run(ir)
                    epdf = res.get("event_position_df") if isinstance(res, dict) else res
                except Exception:
                    epdf = None

        if event_log is not None and not (hasattr(event_log, "empty") and event_log.empty):
            st.info("Simulation data is available. Click below to render the 2D digital twin animation:")
            if st.button("🎬 Render Animation", type="primary", use_container_width=True):
                with st.spinner("Rendering Vidigi 2D digital twin…"):
                    try:
                        from src.agents.analytics_agent import AnalyticsAgent
                        analytics = AnalyticsAgent(st.session_state.get("settings", {}))
                        html = analytics._build_animation(event_log, epdf, ir)
                        if html:
                            st.session_state.animation_html = html
                            if pipeline_state:
                                pipeline_state.animation_html = html
                            st.toast("✅ Animation ready!", icon="🎬")
                            st.rerun()
                        else:
                            st.error("Could not render animation. Check that event names match between simulation and spatial layout.")
                    except Exception as e:
                        st.error(f"Animation rendering error: {e}")
            return

        _render_animation_placeholder()
        return

    # ── Controls row ───────────────────────────────────────────────────────────
    c1, c2, c3 = st.columns([1, 1, 3])
    with c1:
        st.download_button(
            label="⬇ Download HTML",
            data=animation_html,
            file_name="simulation_animation.html",
            mime="text/html",
            use_container_width=True,
            help="Save the interactive animation as a standalone HTML file",
        )
    with c2:
        height_px = st.selectbox(
            "Height",
            [500, 600, 700, 800, 900],
            index=1,
            key="animation_height_select",
        )
    with c3:
        st.caption("💡 The animation is fully interactive — click, zoom, and pan inside the frame.")

    st.divider()

    # Determine duration for caption
    sim_dur_str = "Full Simulation Window"
    if pipeline_state and getattr(pipeline_state, "simulation_ir", None):
        cfg = pipeline_state.simulation_ir.get("simulation_config", {})
        dur = cfg.get("duration")
        unit = cfg.get("time_unit", "min")
        if dur:
            sim_dur_str = f"0 to {dur} {unit}"
    elif st.session_state.get("simulation_ir"):
        cfg = st.session_state["simulation_ir"].get("simulation_config", {})
        dur = cfg.get("duration")
        unit = cfg.get("time_unit", "min")
        if dur:
            sim_dur_str = f"0 to {dur} {unit}"

    st.caption(f"⏱ **Time Window:** {sim_dur_str} · Click **▶ Play** to start animation or drag the timeline slider below.")
    # ── Animation iframe ───────────────────────────────────────────────────────
    _embed_animation(animation_html, height=height_px)

    # ── Sub-tab: Event Log ─────────────────────────────────────────────────────
    _render_event_log_subtab(pipeline_state)


# ── Sub-Components ─────────────────────────────────────────────────────────────

def _embed_animation(html_content: str, height: int = 600) -> None:
    """Embed the Vidigi animation HTML using Streamlit components."""
    import streamlit.components.v1 as components
    components.html(html_content, height=height, scrolling=True)


def _render_animation_placeholder() -> None:
    """Show a rich placeholder with step-by-step instructions."""
    st.markdown("""
    <div class="empty-state" style="padding: 32px 24px;">
        <span class="empty-state-icon">🎬</span>
        <div class="empty-state-title">Animation Not Yet Generated</div>
        <div class="empty-state-desc">
            The Vidigi animated digital twin will appear here after
            the simulation runs successfully.
        </div>
    </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**How the animation is built:**")

    steps = [
        ("🔍 Agent 1", "Extracts your system into a structured IR JSON"),
        ("📐 Agent 2", "Computes x,y screen coordinates for each station"),
        ("💻 Agent 3", "Generates SimPy code with Vidigi event logging"),
        ("🛡️ Agent 4", "Executes the simulation and produces the event log"),
        ("📊 Agent 5", "Calls `vidigi.animate_activity_log()` → renders HTML"),
    ]
    for icon_label, desc in steps:
        st.markdown(f"- **{icon_label}** — {desc}")

    st.info("▶ Start by describing your system in the **🤖 Studio** tab.")


def _render_event_log_subtab(pipeline_state) -> None:
    """Show a sub-expander with the event log DataFrame used for animation."""
    if not pipeline_state:
        return
    event_log_df = getattr(pipeline_state, "event_log_df", None)
    if event_log_df is None or (hasattr(event_log_df, "empty") and event_log_df.empty):
        return

    with st.expander(f"📋 Raw Event Log ({len(event_log_df)} rows)", expanded=False):
        st.caption(
            "This is the `event_log` DataFrame produced by the SimPy simulation "
            "and consumed by Vidigi to build the animation above."
        )
        st.dataframe(event_log_df, use_container_width=True, height=300)

        # Download event log as CSV
        csv_data = event_log_df.to_csv(index=False)
        st.download_button(
            label="⬇ Download Event Log (CSV)",
            data=csv_data,
            file_name="event_log.csv",
            mime="text/csv",
        )
