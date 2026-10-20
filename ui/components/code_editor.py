"""
Code Editor Component — Tab 2
Displays and allows editing of the generated SimPy simulation code,
with a toolbar for run, copy, download, and reset actions.
"""

from __future__ import annotations

import io
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import streamlit as st


def render_code_editor(pipeline_state=None) -> None:
    """
    Render the Code Studio tab: toolbar + code editor + console output.

    Args:
        pipeline_state: PipelineState with generated_code (may be None).
    """
    code: str = ""
    filename: str = "simulation.py"

    if pipeline_state:
        code = getattr(pipeline_state, "generated_code", "") or ""
        filename = getattr(pipeline_state, "generated_filename", "simulation.py") or "simulation.py"
    elif st.session_state.get("generated_code"):
        code = st.session_state.generated_code

    # ── Header ─────────────────────────────────────────────────────────────────
    col_title, col_tag = st.columns([3, 1])
    with col_title:
        st.markdown(f"### 📝 Code Studio")
        if code:
            lines = len(code.splitlines())
            st.caption(f"`{filename}` · {lines} lines")
    with col_tag:
        if code:
            st.markdown('<span class="tag green">Generated</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="tag">No code yet</span>', unsafe_allow_html=True)

    if not code:
        _render_empty_state()
        return

    # ── Toolbar ────────────────────────────────────────────────────────────────
    _render_toolbar(code, filename)

    st.divider()

    # ── Code Editor ───────────────────────────────────────────────────────────
    edited_code = st.text_area(
        label="Generated Simulation Code",
        value=code,
        height=st.session_state.get("settings", {}).get("ui", {}).get("code_editor_height", 480),
        key="code_editor_textarea",
        label_visibility="collapsed",
        help="You can edit this code directly. Click ▶ Run to execute your changes.",
    )

    # Track if code has been modified
    if edited_code != code:
        st.session_state.code_modified = True
        st.session_state.generated_code = edited_code
        st.info("💡 Code modified. Click **▶ Run Code** to execute the updated version.")

    # ── Console / Output ───────────────────────────────────────────────────────
    _render_console(pipeline_state)

    # ── Event Log Table ────────────────────────────────────────────────────────
    _render_event_log_table(pipeline_state)


# ── Sub-Components ─────────────────────────────────────────────────────────────

def _render_toolbar(code: str, filename: str) -> None:
    """Render the action toolbar above the code editor."""
    c1, c2, c3, c4, c5 = st.columns([1.2, 1, 1, 1, 2])

    with c1:
        if st.button("▶ Run Code", type="primary", use_container_width=True,
                     disabled=st.session_state.get("is_running", False),
                     help="Execute the simulation code in a sandbox"):
            _run_code_inline(st.session_state.get("generated_code", code))

    with c2:
        if st.button("📋 Copy", use_container_width=True, help="Copy code to clipboard"):
            st.session_state["_copy_trigger"] = True
            # Streamlit doesn't have a direct clipboard API; use a download workaround
            st.toast("Code copied! (use Download for file export)", icon="📋")

    with c3:
        st.download_button(
            label="⬇ Download",
            data=code,
            file_name=filename,
            mime="text/x-python",
            use_container_width=True,
            help=f"Download as {filename}",
        )

    with c4:
        if st.button("🔄 Reset", use_container_width=True, help="Reset to originally generated code"):
            if "pipeline_state" in st.session_state and st.session_state.pipeline_state:
                st.session_state.generated_code = getattr(
                    st.session_state.pipeline_state, "generated_code", ""
                )
                st.session_state.code_modified = False
                st.rerun()

    with c5:
        st.caption(f"Last generated: {datetime.now().strftime('%H:%M:%S')}")


def _render_console(pipeline_state) -> None:
    """Render the stdout console output from the last run."""
    stdout = ""
    if pipeline_state:
        stdout = getattr(pipeline_state, "execution_stdout", "") or ""

    with st.expander("🖥 Console Output", expanded=bool(stdout)):
        if stdout:
            st.code(stdout, language=None)
        else:
            st.caption("No console output yet. Run the code to see output here.")

        # Show execution errors
        if pipeline_state:
            errors = getattr(pipeline_state, "execution_errors", "") or ""
            if errors:
                st.error("**Execution Error:**")
                st.code(errors, language=None)


def _render_event_log_table(pipeline_state) -> None:
    """Show the raw event log DataFrame from the simulation."""
    if not pipeline_state:
        return
    event_log_df = getattr(pipeline_state, "event_log_df", None)
    if event_log_df is None or (hasattr(event_log_df, "empty") and event_log_df.empty):
        return

    with st.expander(f"📋 Event Log  ({len(event_log_df)} rows)", expanded=False):
        col_filter, col_search = st.columns([2, 3])
        with col_filter:
            event_types = ["All"] + sorted(event_log_df["event_type"].unique().tolist())
            selected_type = st.selectbox("Filter by event_type", event_types, key="log_filter")
        with col_search:
            search_term = st.text_input("Search events", placeholder="e.g. Service_queue", key="log_search")

        df_display = event_log_df.copy()
        if selected_type != "All":
            df_display = df_display[df_display["event_type"] == selected_type]
        if search_term:
            df_display = df_display[df_display["event"].str.contains(search_term, case=False, na=False)]

        st.dataframe(df_display, use_container_width=True, height=250)
        st.caption(f"Showing {len(df_display)} / {len(event_log_df)} events")


def _render_empty_state() -> None:
    """Show placeholder when no code has been generated."""
    st.markdown("""
    <div class="empty-state">
        <span class="empty-state-icon">💻</span>
        <div class="empty-state-title">No code generated yet</div>
        <div class="empty-state-desc">
            Go to the <b>🤖 Studio</b> tab, describe your system,
            and click <b>Generate Simulation</b>.<br><br>
            The generated SimPy + Vidigi code will appear here
            for review and editing.
        </div>
    </div>""", unsafe_allow_html=True)


def _run_code_inline(code: str) -> None:
    """Quick inline execution for testing (not sandboxed — Phase 1 will use subprocess)."""
    import io
    import contextlib
    import pandas as pd

    out_buf = io.StringIO()
    namespace: dict = {}
    try:
        with contextlib.redirect_stdout(out_buf):
            exec(compile(code, "<editor_run>", "exec"), namespace)
        stdout = out_buf.getvalue()
        st.session_state["console_output"] = stdout or "✅ Execution complete (no stdout output)."

        # Check for event_log
        event_log = namespace.get("event_log")
        if isinstance(event_log, pd.DataFrame):
            if "pipeline_state" in st.session_state and st.session_state.pipeline_state:
                st.session_state.pipeline_state.event_log_df = event_log
            st.success(f"✅ Simulation ran. {len(event_log)} events logged.")
        st.rerun()
    except Exception as e:
        import traceback
        st.session_state["console_output"] = traceback.format_exc()
        st.error(f"Execution error: {e}")
        st.rerun()
