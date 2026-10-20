"""
Agent Triage Panel Component — Tab 1 Right Column
Renders the live 5-agent pipeline with status badges, elapsed times,
and collapsible log streams for each agent.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import streamlit as st


# ── Agent Metadata (display order) ────────────────────────────────────────────

AGENT_DEFS = [
    {"key": "analyst",   "number": "01", "icon": "🔍", "name": "System Analyst",    "role": "NL → IR JSON"},
    {"key": "spatial",   "number": "02", "icon": "📐", "name": "Spatial Architect",  "role": "IR → Layout"},
    {"key": "coder",     "number": "03", "icon": "💻", "name": "SimPy Coder",        "role": "IR → Code"},
    {"key": "verifier",  "number": "04", "icon": "🛡️", "name": "Verifier",           "role": "Execute & Heal"},
    {"key": "analytics", "number": "05", "icon": "📊", "name": "Analytics",          "role": "KPIs & Report"},
]

STATUS_COLORS = {
    "idle":    "#94a3b8",
    "running": "#2563eb",
    "done":    "#16a34a",
    "error":   "#dc2626",
    "skipped": "#d97706",
}

STATUS_LABELS = {
    "idle":    "IDLE",
    "running": "● RUNNING",
    "done":    "✓ DONE",
    "error":   "✗ ERROR",
    "skipped": "SKIPPED",
}


# ── Main Render ────────────────────────────────────────────────────────────────

def render_agent_triage(pipeline_state=None) -> None:
    """
    Render the full agent pipeline triage panel.

    Args:
        pipeline_state: PipelineState object or None (shows idle state).
    """
    st.markdown('<div class="section-label">🤖 Agent Pipeline</div>', unsafe_allow_html=True)

    # Extract statuses from pipeline_state or session state
    statuses = _get_statuses(pipeline_state)
    times    = _get_times(pipeline_state)
    logs     = _get_logs(pipeline_state)

    # ── Pipeline flow diagram ─────────────────────────────────────────────────
    _render_pipeline_cards(statuses, times)

    # ── Agent log expanders ───────────────────────────────────────────────────
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-label" style="margin-top:8px;">📋 Agent Logs</div>', unsafe_allow_html=True)
    _render_agent_logs(statuses, times, logs, pipeline_state)

    # ── Retry indicator ───────────────────────────────────────────────────────
    if pipeline_state and getattr(pipeline_state, "total_retries", 0) > 0:
        retries = pipeline_state.total_retries
        st.markdown(
            f'<div class="tag amber">🔄 Self-healed: {retries} retry{"" if retries == 1 else "ies"}</div>',
            unsafe_allow_html=True,
        )


# ── Sub-Components ─────────────────────────────────────────────────────────────

def _render_pipeline_cards(statuses: Dict[str, str], times: Dict[str, str]) -> None:
    """Render a horizontal row of agent cards with arrows between them."""
    cols = st.columns([1, 0.15, 1, 0.15, 1, 0.15, 1, 0.15, 1])
    col_indices   = [0, 2, 4, 6, 8]
    arrow_indices = [1, 3, 5, 7]

    for i, agent_def in enumerate(AGENT_DEFS):
        key    = agent_def["key"]
        status = statuses.get(key, "idle")
        t      = times.get(key, "—")
        color  = STATUS_COLORS.get(status, "#94a3b8")
        label  = STATUS_LABELS.get(status, "IDLE")

        with cols[col_indices[i]]:
            st.markdown(f"""
<div class="agent-card {status}">
    <span class="agent-number">AGENT {agent_def['number']}</span>
    <span class="agent-icon">{agent_def['icon']}</span>
    <div class="agent-name">{agent_def['name']}</div>
    <div class="agent-role">{agent_def['role']}</div>
    <span class="status-badge {status}">{label}</span>
    <div class="agent-time">{t}</div>
</div>""", unsafe_allow_html=True)

        # Arrow between cards
        if i < len(AGENT_DEFS) - 1:
            next_status = statuses.get(AGENT_DEFS[i + 1]["key"], "idle")
            arrow_color = STATUS_COLORS.get(next_status, "#e2e8f0")
            with cols[arrow_indices[i]]:
                st.markdown(
                    f'<div class="pipeline-arrow" style="color:{arrow_color};">→</div>',
                    unsafe_allow_html=True,
                )


def _render_agent_logs(
    statuses: Dict[str, str],
    times: Dict[str, str],
    logs: Dict[str, List[str]],
    pipeline_state,
) -> None:
    """Render a collapsible log expander per agent."""
    for agent_def in AGENT_DEFS:
        key    = agent_def["key"]
        status = statuses.get(key, "idle")
        t      = times.get(key, "—")
        agent_logs = logs.get(key, [])

        # Determine expander label
        if status == "running":
            label = f"⏳ {agent_def['name']} — Running…"
        elif status == "done":
            label = f"✅ {agent_def['name']} — {t}"
        elif status == "error":
            label = f"❌ {agent_def['name']} — ERROR"
        else:
            label = f"⬜ {agent_def['name']} — Idle"

        expanded = status in ("running", "error")

        with st.expander(label, expanded=expanded):
            if not agent_logs:
                st.caption("No log entries yet.")
            else:
                log_text = "\n".join(agent_logs[-20:])  # Last 20 lines
                st.code(log_text, language=None)

            # Show error if any
            if pipeline_state and status == "error":
                agent_info = getattr(pipeline_state, "agents", {}).get(key)
                if agent_info and agent_info.error_message:
                    st.error(f"**Error:** {agent_info.error_message}")

            # Show output summary if done
            if pipeline_state and status == "done":
                agent_info = getattr(pipeline_state, "agents", {}).get(key)
                if agent_info and agent_info.output_summary:
                    st.success(f"**Output:** {agent_info.output_summary}")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _get_statuses(pipeline_state) -> Dict[str, str]:
    if pipeline_state and hasattr(pipeline_state, "agents"):
        return {k: v.status.value for k, v in pipeline_state.agents.items()}
    return st.session_state.get("agent_statuses", {k["key"]: "idle" for k in AGENT_DEFS})


def _get_times(pipeline_state) -> Dict[str, str]:
    if pipeline_state and hasattr(pipeline_state, "agents"):
        return {k: v.elapsed_str for k, v in pipeline_state.agents.items()}
    return st.session_state.get("agent_times", {k["key"]: "—" for k in AGENT_DEFS})


def _get_logs(pipeline_state) -> Dict[str, List[str]]:
    if pipeline_state and hasattr(pipeline_state, "agents"):
        return {k: v.log_lines for k, v in pipeline_state.agents.items()}
    return st.session_state.get("agent_logs", {k["key"]: [] for k in AGENT_DEFS})
