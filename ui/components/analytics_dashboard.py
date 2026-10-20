"""
Analytics Dashboard Component — Tab 4
Shows KPI metric cards, Plotly charts (queue, utilization, cycle time),
executive Markdown report, and a what-if comparison placeholder.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import streamlit as st


def render_analytics_dashboard(pipeline_state=None) -> None:
    """
    Render the Analytics Dashboard tab.

    Args:
        pipeline_state: PipelineState with kpis, analytics_report_md, event_log_df.
    """
    kpis: Optional[Dict[str, Any]] = None
    report_md: Optional[str] = None
    event_log_df = None

    if pipeline_state:
        kpis        = getattr(pipeline_state, "kpis", None)
        report_md   = getattr(pipeline_state, "analytics_report_md", None)
        event_log_df = getattr(pipeline_state, "event_log_df", None)

    # ── Header ─────────────────────────────────────────────────────────────────
    col_h, col_dl = st.columns([4, 1])
    with col_h:
        st.markdown("### 📊 Analytics Dashboard")
    with col_dl:
        if report_md:
            st.download_button(
                "⬇ Report",
                data=report_md,
                file_name="simulation_report.md",
                mime="text/markdown",
                use_container_width=True,
            )

    if not kpis and not event_log_df:
        _render_empty_state()
        return

    # ── KPI Cards ─────────────────────────────────────────────────────────────
    if kpis:
        _render_kpi_cards(kpis)

    st.divider()

    # ── Charts ────────────────────────────────────────────────────────────────
    if event_log_df is not None and not (hasattr(event_log_df, "empty") and event_log_df.empty):
        _render_charts(event_log_df, pipeline_state)
    else:
        _render_chart_placeholders()

    st.divider()

    # ── Executive Report ──────────────────────────────────────────────────────
    if report_md:
        with st.expander("📄 Executive Report", expanded=True):
            st.markdown(report_md)

    # ── What-If Placeholder (Phase 3 feature) ─────────────────────────────────
    with st.expander("🔄 What-If Comparison  (Phase 3 — Coming Soon)", expanded=False):
        st.info(
            "In Phase 3, you will be able to run multiple scenario variants "
            "(e.g., 'What if I add 1 more server?') side-by-side and compare KPIs."
        )


# ── KPI Cards ─────────────────────────────────────────────────────────────────

def _render_kpi_cards(kpis: Dict[str, Any]) -> None:
    """Render the 4 primary KPI metric cards."""
    stub_note = " *(stub)*" if kpis.get("_stub") else ""

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        throughput = kpis.get("throughput", "—")
        unit = kpis.get("throughput_unit", "entities/min")
        _kpi_card("Throughput", f"{throughput}", unit, "blue")

    with c2:
        avg_wait = kpis.get("avg_wait_time_min")
        _kpi_card("Avg Wait (Wq)", f"{avg_wait:.2f}" if avg_wait else "—", "min", "green")

    with c3:
        utilization = kpis.get("utilization_pct")
        color = "amber" if utilization and utilization > 85 else "green"
        if utilization and utilization >= 100:
            color = "red"
        _kpi_card("Utilization (ρ)", f"{utilization:.1f}%" if utilization else "—", "", color)

    with c4:
        p95 = kpis.get("p95_cycle_time_min")
        _kpi_card("95th Pct Cycle", f"{p95:.2f}" if p95 else "—", "min", "purple")

    # Second row: completed, peak queue, bottleneck
    c5, c6, c7, _ = st.columns([1, 1, 1, 1])
    with c5:
        n = kpis.get("n_entities_completed", "—")
        _kpi_card("Entities Completed", str(n), "entities", "blue")
    with c6:
        peak_q = kpis.get("peak_queue_length", "—")
        _kpi_card("Peak Queue", str(peak_q), "entities", "amber" if (isinstance(peak_q, (int, float)) and peak_q > 10) else "blue")
    with c7:
        bottleneck = kpis.get("bottleneck_stage", "—")
        _kpi_card("Bottleneck", str(bottleneck), "stage", "purple")


def _kpi_card(label: str, value: str, sub: str, color: str = "blue") -> None:
    """Render a single KPI card using custom HTML."""
    st.markdown(f"""
<div class="kpi-card {color}">
    <div class="kpi-value">{value}</div>
    <div class="kpi-label">{label}</div>
    {'<div class="kpi-sub">' + sub + '</div>' if sub else ''}
</div>""", unsafe_allow_html=True)


# ── Charts ────────────────────────────────────────────────────────────────────

def _render_charts(event_log_df: pd.DataFrame, pipeline_state) -> None:
    """Render Plotly charts from real event log data."""
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("**Queue Length Over Time**")
        _plot_queue_over_time(event_log_df)

    with col_b:
        st.markdown("**Cycle Time Distribution**")
        _plot_cycle_time_distribution(event_log_df)

    st.markdown("**Event Timeline (first 200 entities)**")
    _plot_event_timeline(event_log_df)


def _plot_queue_over_time(df: pd.DataFrame) -> None:
    """Exact queue length Lq(t) >= 0 per stage over simulation time."""
    try:
        queue_events = df[df["event_type"].isin(["queue"])].copy()
        start_events = df[df["event_type"].isin(["resource_use_start", "resource_use"])].copy()

        if queue_events.empty:
            st.info("No queue events in log.")
            return

        # Canonical stage name so arrival to queue and entry to service properly offset
        queue_events["delta"] = 1
        queue_events["stage"] = queue_events["event"].str.replace("_queue", "", regex=False).str.replace("_service", "", regex=False)

        start_events["delta"] = -1
        start_events["stage"] = start_events["event"].str.replace("_queue", "", regex=False).str.replace("_service", "", regex=False)

        combined = pd.concat([
            queue_events[["time", "stage", "delta"]],
            start_events[["time", "stage", "delta"]]
        ]).sort_values("time")

        combined["queue_depth"] = combined.groupby("stage")["delta"].cumsum().clip(lower=0)

        fig = px.line(
            combined, x="time", y="queue_depth", color="stage",
            labels={"time": "Simulation Time (minutes)", "queue_depth": "Queue Length (Lq)", "stage": "Stage"},
            template="plotly_white",
            line_shape="hv",
        )
        fig.update_traces(fill="tozeroy")
        fig.update_layout(
            height=280,
            margin=dict(l=10, r=10, t=25, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            yaxis=dict(rangemode="tozero", title="Waiting Entities"),
            xaxis=dict(title="Simulation Time (minutes)"),
        )
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.warning(f"Could not plot queue over time: {e}")


def _plot_cycle_time_distribution(df: pd.DataFrame) -> None:
    """Comparative histogram of Wait Time (Wq) vs Total Cycle Time (W)."""
    try:
        arr_mask = df["event_type"].isin(["arrival", "Customer_arrival"]) | df["event"].str.endswith("_arrival", na=False)
        dep_mask = df["event_type"].isin(["departure", "Customer_departure"]) | df["event"].str.endswith("_departure", na=False)
        start_mask = df["event_type"].isin(["resource_use_start", "resource_use"])

        arrivals   = df[arr_mask].groupby("entity_id")["time"].min().reset_index().rename(columns={"time": "t_arrive"})
        departures = df[dep_mask].groupby("entity_id")["time"].max().reset_index().rename(columns={"time": "t_depart"})
        starts     = df[start_mask].groupby("entity_id")["time"].min().reset_index().rename(columns={"time": "t_start"})

        merged = arrivals.merge(departures, on="entity_id")
        if merged.empty:
            st.info("Insufficient data for cycle time distribution.")
            return

        merged["cycle_time"] = (merged["t_depart"] - merged["t_arrive"]).clip(lower=0)

        if not starts.empty:
            merged = merged.merge(starts, on="entity_id", how="left")
            merged["wait_time"] = (merged["t_start"] - merged["t_arrive"]).clip(lower=0)

        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=merged["cycle_time"],
            name="Cycle Time (W)",
            marker_color="#2563eb",
            opacity=0.75,
            nbinsx=25,
        ))

        if "wait_time" in merged.columns and not merged["wait_time"].dropna().empty:
            fig.add_trace(go.Histogram(
                x=merged["wait_time"],
                name="Wait Time (Wq)",
                marker_color="#f59e0b",
                opacity=0.75,
                nbinsx=25,
            ))

        mean_cycle = merged["cycle_time"].mean()
        fig.add_vline(
            x=mean_cycle,
            line_dash="dash",
            line_color="#1d4ed8",
            annotation_text=f"Mean W: {mean_cycle:.1f}m",
            annotation_position="top right"
        )

        fig.update_layout(
            barmode="overlay",
            template="plotly_white",
            height=280,
            margin=dict(l=10, r=10, t=25, b=10),
            xaxis_title="Duration (minutes)",
            yaxis_title="Entity Count",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.warning(f"Could not plot cycle time distribution: {e}")


def _plot_event_timeline(df: pd.DataFrame) -> None:
    """Clean Resource Gantt Timeline on numerical simulation time (minutes) — no 1970 datetimes."""
    try:
        starts = df[df["event_type"].isin(["resource_use_start", "resource_use"])][["entity_id", "event", "time", "resource_id"]].rename(columns={"time": "start"})
        ends   = df[df["event_type"] == "resource_use_end"][["entity_id", "event", "time"]].rename(columns={"time": "finish"})

        gantt = starts.merge(ends, on=["entity_id", "event"]).sort_values("start").head(150)
        if gantt.empty:
            st.info("No service events for timeline.")
            return

        gantt["duration"] = (gantt["finish"] - gantt["start"]).clip(lower=0.01)
        gantt["stage"] = gantt["event"].str.replace("_service", "", regex=False).str.replace("_queue", "", regex=False)
        gantt["server_label"] = gantt["stage"] + " (Unit " + gantt["resource_id"].fillna(1).astype(int).astype(str) + ")"

        fig = go.Figure(go.Bar(
            base=gantt["start"],
            x=gantt["duration"],
            y=gantt["server_label"],
            orientation="h",
            marker=dict(
                color="#3b82f6",
                line=dict(color="#1d4ed8", width=1),
            ),
            customdata=gantt[["entity_id", "start", "finish", "duration"]].values,
            hovertemplate=(
                "<b>Entity #%{customdata[0]}</b><br>"
                "Start: %{customdata[1]:.2f} min<br>"
                "Finish: %{customdata[2]:.2f} min<br>"
                "Service Duration: %{customdata[3]:.2f} min<extra></extra>"
            ),
            showlegend=False,
        ))

        fig.update_layout(
            template="plotly_white",
            height=240,
            margin=dict(l=10, r=10, t=20, b=10),
            xaxis=dict(
                title="Simulation Time (minutes)",
                rangemode="tozero",
            ),
            yaxis=dict(title="Resource Unit"),
        )
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.warning(f"Could not plot event timeline: {e}")


def _render_chart_placeholders() -> None:
    """Placeholder charts with a loading skeleton look."""
    col_a, col_b = st.columns(2)

    def _placeholder_fig(title: str, h: int = 280) -> go.Figure:
        fig = go.Figure()
        fig.add_annotation(
            text=f"📊 {title}<br><span style='font-size:12px;color:#94a3b8'>Run a simulation to populate</span>",
            xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
            font=dict(size=14, color="#64748b"),
        )
        fig.update_layout(
            height=h, template="plotly_white",
            plot_bgcolor="#f8fafc", paper_bgcolor="#f8fafc",
            margin=dict(l=0, r=0, t=30, b=0),
            xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
            yaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        )
        return fig

    with col_a:
        st.markdown("**Queue Length Over Time**")
        st.plotly_chart(_placeholder_fig("Queue Length Over Time"), use_container_width=True)

    with col_b:
        st.markdown("**Cycle Time Distribution**")
        st.plotly_chart(_placeholder_fig("Cycle Time Distribution"), use_container_width=True)

    st.markdown("**Resource Utilization Timeline**")
    st.plotly_chart(_placeholder_fig("Resource Utilization Timeline", h=260), use_container_width=True)


def _render_empty_state() -> None:
    st.markdown("""
    <div class="empty-state">
        <span class="empty-state-icon">📊</span>
        <div class="empty-state-title">No Analytics Yet</div>
        <div class="empty-state-desc">
            Run a simulation from the <b>🤖 Studio</b> tab.
            KPI cards, Plotly charts, and an executive report will appear here.
        </div>
    </div>""", unsafe_allow_html=True)
    _render_chart_placeholders()
