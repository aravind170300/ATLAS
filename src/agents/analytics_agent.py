"""
Agent 5: Analytics & Presentation Agent
Responsibility: Event log → KPIs, executive report, Plotly charts, Vidigi animation.

Uses qwen2.5:7b via Ollama to generate the narrative executive report.
KPI computation is always done locally (no LLM needed).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.engine.prompt_loader import PromptLoader
from src.engine.llm_client import get_llm_client


class AnalyticsAgent:
    """
    Transforms the simulation event log into:
      - KPI metrics (throughput, utilization, avg wait, cycle time)
      - Executive diagnostic report in Markdown (written by Ollama)
      - Plotly chart data dicts
      - Vidigi animated digital twin HTML (Phase 1)
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.llm    = get_llm_client(config)
        self.temperature = (
            config.get("ollama", {}).get("temperatures", {}).get("analytics", 0.5)
        )
        self.prompt_loader  = PromptLoader()
        self._report_prompt = self.prompt_loader.load("analytics_summary")

    # ── Public API ─────────────────────────────────────────────────────────────

    def run(
        self,
        event_log_df: Optional[pd.DataFrame],
        simulation_ir: Dict[str, Any],
        event_position_df: Optional[pd.DataFrame] = None,
        generated_code: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Compute KPIs and generate all analytics outputs."""
        kpis = self._compute_kpis(event_log_df, simulation_ir)
        report_md = self._generate_report(kpis, simulation_ir)
        animation_html = self._build_animation(event_log_df, event_position_df, simulation_ir)

        return {
            "kpis": kpis,
            "report_md": report_md,
            "charts": self._prepare_chart_data(event_log_df, simulation_ir),
            "animation_html": animation_html,
        }

    # ── Private: KPI Computation (local — no LLM) ─────────────────────────────

    def _compute_kpis(
        self,
        df: Optional[pd.DataFrame],
        ir: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Compute core queuing KPIs from event log. Pure Python — no LLM needed."""
        if df is None or (hasattr(df, "empty") and df.empty):
            return self._mock_kpis(ir)

        sim_cfg   = ir.get("simulation_config", {})
        warm_up   = sim_cfg.get("warm_up_period", 0.0)
        duration  = sim_cfg.get("duration", 500.0)
        time_unit = sim_cfg.get("time_unit", "min")

        df_main = df[df["time"] >= warm_up].copy()
        departed = df_main[df_main["event_type"] == "departure"]
        analysis_time = duration - warm_up
        throughput = len(departed) / analysis_time if analysis_time > 0 else 0.0

        kpis: Dict[str, Any] = {
            "throughput":          round(throughput, 4),
            "throughput_unit":     f"entities/{time_unit}",
            "n_entities_completed": len(departed),
            "avg_wait_time_min":   None,
            "avg_cycle_time_min":  None,
            "p95_cycle_time_min":  None,
            "peak_queue_length":   None,
            "utilization_pct":     None,
            "bottleneck_stage":    None,
            "_stub":               False,
        }

        try:
            # Cycle time: t_depart - t_arrive
            arr_rows = df_main[df_main["event_type"].isin(["arrival", "Customer_arrival"]) | df_main["event"].str.endswith("_arrival", na=False)]
            dep_rows = df_main[df_main["event_type"].isin(["departure", "Customer_departure"]) | df_main["event"].str.endswith("_departure", na=False)]

            if not arr_rows.empty and not dep_rows.empty:
                t_arr = arr_rows.groupby("entity_id")["time"].min().rename("arr_t")
                t_dep = dep_rows.groupby("entity_id")["time"].max().rename("dep_t")
                cycle_df = pd.concat([t_arr, t_dep], axis=1, join="inner")
                if not cycle_df.empty:
                    cycles = (cycle_df["dep_t"] - cycle_df["arr_t"]).clip(lower=0)
                    kpis["avg_cycle_time_min"] = round(float(cycles.mean()), 3)
                    kpis["p95_cycle_time_min"] = round(float(np.percentile(cycles, 95)), 3)

            # Wait times per stage (q_start to s_start)
            q_rows = df_main[df_main["event_type"] == "queue"][["entity_id", "event", "time"]].copy()
            q_rows["stage"] = q_rows["event"].str.replace("_queue", "", regex=False)

            s_rows = df_main[df_main["event_type"].isin(["resource_use_start", "resource_use"])][["entity_id", "event", "time"]].copy()
            s_rows["stage"] = s_rows["event"].str.replace("_service", "", regex=False)

            if not q_rows.empty and not s_rows.empty:
                waits_df = q_rows.merge(s_rows, on=["entity_id", "stage"], suffixes=("_q", "_s"))
                if not waits_df.empty:
                    waits_df["wait"] = (waits_df["time_s"] - waits_df["time_q"]).clip(lower=0)
                    entity_total_waits = waits_df.groupby("entity_id")["wait"].sum()
                    kpis["avg_wait_time_min"] = round(float(entity_total_waits.mean()), 3)

            # System resource utilization
            s_ends = df_main[df_main["event_type"] == "resource_use_end"][["entity_id", "event", "time"]]
            if not s_rows.empty and not s_ends.empty:
                busy_df = s_rows.merge(s_ends, on=["entity_id", "event"], suffixes=("_start", "_end"))
                if not busy_df.empty:
                    total_busy = (busy_df["time_end"] - busy_df["time_start"]).clip(lower=0).sum()
                    resources_list = ir.get("resources", [])
                    total_cap = sum(r.get("capacity", 1) for r in resources_list) if resources_list else 1
                    if total_cap > 0 and analysis_time > 0:
                        kpis["utilization_pct"] = min(100.0, round((total_busy / (total_cap * analysis_time)) * 100.0, 1))
        except Exception:
            pass

        try:
            q_events = df_main[df_main["event_type"] == "queue"].copy()
            if not q_events.empty:
                q_by_stage = q_events.groupby("event").size()
                kpis["bottleneck_stage"] = q_by_stage.idxmax().replace("_queue", "")

                s_events = df_main[df_main["event_type"].isin(["resource_use_start", "resource_use"])].copy()
                q_events["delta"] = 1
                q_events["stage"] = q_events["event"].str.replace("_queue", "", regex=False).str.replace("_service", "", regex=False)
                s_events["delta"] = -1
                s_events["stage"] = s_events["event"].str.replace("_queue", "", regex=False).str.replace("_service", "", regex=False)
                comb = pd.concat([q_events[["time", "stage", "delta"]], s_events[["time", "stage", "delta"]]]).sort_values("time")
                comb["depth"] = comb.groupby("stage")["delta"].cumsum().clip(lower=0)
                kpis["peak_queue_length"] = int(comb["depth"].max())
        except Exception:
            pass

        return kpis

    def _mock_kpis(self, ir: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "throughput": 0.45,
            "throughput_unit": f"entities/{ir.get('simulation_config', {}).get('time_unit', 'min')}",
            "n_entities_completed": 223,
            "avg_wait_time_min": 2.31,
            "avg_cycle_time_min": 3.82,
            "p95_cycle_time_min": 8.14,
            "peak_queue_length": 7,
            "utilization_pct": 74.3,
            "bottleneck_stage": ir.get("stages", [{}])[0].get("name", "Stage 1"),
            "_stub": True,
        }

    # ── Private: Report Generation (Ollama) ───────────────────────────────────

    def _generate_report(self, kpis: Dict[str, Any], ir: Dict[str, Any]) -> str:
        """
        Generate executive Markdown report.
        Uses Ollama if available; falls back to a formatted template report.
        """
        if self.llm.is_available() and not kpis.get("_stub"):
            return self._llm_report(kpis, ir)
        return self._template_report(kpis, ir)

    def _llm_report(self, kpis: Dict[str, Any], ir: Dict[str, Any]) -> str:
        """Ask Ollama to write the narrative executive report."""
        import json
        user_message = f"""Write an executive simulation diagnostic report in Markdown.

## System
{ir.get('system_name', 'Unknown')} — {ir.get('description', '')}

## Computed KPIs
```json
{json.dumps({k: v for k, v in kpis.items() if not k.startswith('_')}, indent=2)}
```

## Simulation Config
- Duration: {ir.get('simulation_config', {}).get('duration')} {ir.get('simulation_config', {}).get('time_unit')}
- Warm-up: {ir.get('simulation_config', {}).get('warm_up_period', 0)}
- Stages: {[s['name'] for s in ir.get('stages', [])]}

Follow the exact report structure from your system prompt.
Include Little's Law verification and concrete recommendations."""

        try:
            return self.llm.chat(
                system_prompt=self._report_prompt,
                user_message=user_message,
                temperature=self.temperature,
            )
        except Exception as e:
            return self._template_report(kpis, ir) + f"\n\n> ⚠️ LLM narrative failed: {e}"

    def _template_report(self, kpis: Dict[str, Any], ir: Dict[str, Any]) -> str:
        """Fallback structured template report (no LLM)."""
        sys_name  = ir.get("system_name", "Unnamed System")
        sim_cfg   = ir.get("simulation_config", {})
        stub_note = "\n> ⚠️ **Stub Mode** — Ollama unavailable. Values are illustrative.\n" if kpis.get("_stub") else ""

        def _fmt(v): return str(v) if v is not None else "—"

        return f"""# Simulation Report: {sys_name}
**Duration:** {sim_cfg.get('duration')} {sim_cfg.get('time_unit', '')} · **Warm-up:** {sim_cfg.get('warm_up_period', 0)} · **Seed:** {sim_cfg.get('random_seed', 42)}
{stub_note}
## 🔑 Executive Summary
The simulation completed with **{_fmt(kpis.get('n_entities_completed'))} entities processed**
at a throughput of **{_fmt(kpis.get('throughput'))} {kpis.get('throughput_unit', '')}**.
{'Identified bottleneck: **' + str(kpis.get('bottleneck_stage')) + '**.' if kpis.get('bottleneck_stage') else ''}

## 📊 Key Performance Indicators
| KPI | Value |
|-----|-------|
| Throughput | {_fmt(kpis.get('throughput'))} {kpis.get('throughput_unit', '')} |
| Avg Wait Time (Wq) | {_fmt(kpis.get('avg_wait_time_min'))} min |
| Avg Cycle Time (W) | {_fmt(kpis.get('avg_cycle_time_min'))} min |
| 95th Pct Cycle Time | {_fmt(kpis.get('p95_cycle_time_min'))} min |
| Utilization (ρ) | {_fmt(kpis.get('utilization_pct'))}% |

## 💡 Recommendations
- If ρ > 0.85 at any stage, consider adding server capacity.
- Run 30 replications with different seeds for statistical confidence.
- Compare Wq against analytical formula: Wq = λ/[μ(μ−λ)] for M/M/1 validation.
"""

    def _prepare_chart_data(self, df, ir) -> Dict[str, Any]:
        return {"queue_over_time": None, "utilization": None, "cycle_time_dist": None}

    def _build_animation(
        self,
        df: Optional[pd.DataFrame],
        epdf: Optional[pd.DataFrame],
        ir: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """Build Vidigi animation HTML using animate_activity_log."""
        if isinstance(epdf, dict):
            epdf = epdf.get("event_position_df")
        if df is None or (hasattr(df, "empty") and df.empty):
            return None
        if epdf is None or (hasattr(epdf, "empty") and epdf.empty):
            return None

        try:
            from vidigi.animation import animate_activity_log

            # 1. Adapt event_log to Vidigi's expected schema
            df_vidigi = df.copy()

            # Map arrival lifecycle events
            arr_mask = (
                df_vidigi["event_type"].isin(["arrival", "Customer_arrival"]) |
                df_vidigi["event"].str.endswith("_arrival", na=False) |
                (df_vidigi["event"] == "arrival")
            )
            df_vidigi.loc[arr_mask, "event_type"] = "arrival_departure"
            df_vidigi.loc[arr_mask, "event"] = "arrival"

            # Map departure lifecycle events
            dep_mask = (
                df_vidigi["event_type"].isin(["departure", "Customer_departure"]) |
                df_vidigi["event"].str.endswith("_departure", na=False) |
                (df_vidigi["event"] == "depart")
            )
            df_vidigi.loc[dep_mask, "event_type"] = "arrival_departure"
            df_vidigi.loc[dep_mask, "event"] = "depart"

            # Map resource_use_start -> resource_use
            use_mask = df_vidigi["event_type"] == "resource_use_start"
            df_vidigi.loc[use_mask, "event_type"] = "resource_use"

            # Ensure run_number and timestamp exist
            for col in ["run_number", "timestamp"]:
                if col not in df_vidigi.columns:
                    df_vidigi[col] = None

            # Ensure resource_id column exists and is 1-indexed (1..c) so entities align with Vidigi server positions
            if "resource_id" not in df_vidigi.columns:
                df_vidigi["resource_id"] = 1
            else:
                df_vidigi["resource_id"] = pd.to_numeric(df_vidigi["resource_id"], errors="coerce").fillna(1)
                # If resource_id is 0-indexed (min == 0), shift to 1-indexed (1..c)
                if (df_vidigi["resource_id"] == 0).any():
                    df_vidigi["resource_id"] = df_vidigi["resource_id"] + 1
                df_vidigi["resource_id"] = df_vidigi["resource_id"].astype(int).clip(lower=1)

            # 2. Prepare event_position_df with arrival and depart anchors if missing
            epdf_vidigi = epdf.drop(columns=["event_type"], errors="ignore").copy()
            events_present = set(epdf_vidigi["event"].dropna().tolist())

            canvas_w = 1100
            canvas_h = 300
            y_mid = int(epdf_vidigi["y"].iloc[0]) if "y" in epdf_vidigi and not epdf_vidigi.empty else (canvas_h // 2)
            min_x = int(epdf_vidigi["x"].min()) if "x" in epdf_vidigi and not epdf_vidigi.empty else 300
            max_x = int(epdf_vidigi["x"].max()) if "x" in epdf_vidigi and not epdf_vidigi.empty else 800

            new_rows = []
            if "arrival" not in events_present:
                new_rows.append({
                    "event": "arrival", "x": max(60, min_x - 160), "y": y_mid,
                    "label": "Entrance", "resource": None,
                    "direction": "right", "flip_icons": None, "resource_icon": None,
                })
            if "depart" not in events_present:
                new_rows.append({
                    "event": "depart", "x": min(canvas_w - 60, max_x + 160), "y": y_mid,
                    "label": "Exit", "resource": None,
                    "direction": "left", "flip_icons": None, "resource_icon": None,
                })

            if new_rows:
                parts = []
                if "arrival" not in events_present:
                    parts.append(pd.DataFrame([new_rows[0]]))
                parts.append(epdf_vidigi)
                if "depart" not in events_present:
                    parts.append(pd.DataFrame([new_rows[-1]]))
                epdf_vidigi = pd.concat(parts, ignore_index=True)

            epdf_vidigi = epdf_vidigi.drop(columns=["event_type"], errors="ignore")

            # Clean label strings (replace \n with space for clean inline labels)
            if "label" in epdf_vidigi.columns:
                epdf_vidigi["label"] = epdf_vidigi["label"].astype(str).str.replace("\n", " ")

            for col in ["flip_icons", "resource_icon"]:
                if col not in epdf_vidigi.columns:
                    epdf_vidigi[col] = None

            # 3. Build resource scenario dict from epdf using actual capacities (c value) from IR
            res_cap_map = {r.get("name"): r.get("capacity", 1) for r in ir.get("resources", [])} if ir else {}
            resources = epdf_vidigi["resource"].dropna().unique()
            scenario = {str(r): int(res_cap_map.get(str(r), 1)) for r in resources} if len(resources) > 0 else None

            # 4. Contextual entity emoji selection from IR or domain inference
            entity_icon = None
            if ir:
                entity_icon = ir.get("entities", {}).get("icon")
            if not entity_icon:
                entity_icon = self._infer_entity_icon(ir)
            custom_entity_icons = [entity_icon] if entity_icon else None

            # Calculate full simulation duration from IR config or event log
            sim_cfg = ir.get("simulation_config", {}) if ir else {}
            cfg_dur = float(sim_cfg.get("duration", 0))
            log_max_time = float(df_vidigi["time"].max()) if "time" in df_vidigi and not df_vidigi.empty else 100.0
            full_duration = int(round(cfg_dur if cfg_dur > 0 else log_max_time))
            limit_dur = full_duration

            # Dynamically adapt snapshot interval (every_x_time_units) to ensure smooth playback across full simulation time
            if full_duration <= 100:
                step_units = 1
            elif full_duration <= 300:
                step_units = 2
            elif full_duration <= 600:
                step_units = 5
            elif full_duration <= 1200:
                step_units = 10
            else:
                step_units = max(1, round(full_duration / 100))

            time_unit = sim_cfg.get("time_unit", "min")
            unit_str = "min" if "min" in time_unit.lower() else ("hr" if "hour" in time_unit.lower() else time_unit)

            fig = animate_activity_log(
                event_log=df_vidigi,
                event_position_df=epdf_vidigi,
                scenario=scenario,
                custom_entity_icon_list=custom_entity_icons,
                every_x_time_units=step_units,
                limit_duration=limit_dur,
                step_snapshot_reveal_pop_in=True,
                plotly_height=480,
                plotly_width=canvas_w,
                override_x_max=canvas_w,
                override_y_max=canvas_h,
                entity_icon_size=24,
                resource_icon_size=26,
                gap_between_resources=36,
                gap_between_entities=16,
                text_size=13,
                stage_label_offset=18,
                plot_bgcolor="#f8fafc",
                paper_bgcolor="#ffffff",
            )

            # 5. Lock Y-axis range to [0, canvas_h] so midline y=150 sits at the exact vertical center
            fig.update_yaxes(range=[0, canvas_h], autorange=False, fixedrange=True)

            # 6. Lock static traces (labels & server icons) into EVERY frame so Plotly never moves them
            static_traces = tuple(fig.data[1:])
            for frame in fig.frames:
                if len(frame.data) == 1:
                    frame.data = (frame.data[0],) + static_traces

            # 7. Ensure play buttons trigger crisp frame redraw without fly-in artifacts
            if fig.layout.updatemenus:
                for menu in fig.layout.updatemenus:
                    for btn in menu.buttons:
                        if "args" in btn and len(btn.args) > 1 and isinstance(btn.args[1], dict):
                            if "frame" in btn.args[1]:
                                btn.args[1]["frame"]["redraw"] = True

            # 8. Populate all step labels so current time is always visible,
            #    and format bottom scale to neatly show start, middle, and end milestones.
            if fig.layout.sliders:
                slider = fig.layout.sliders[0]
                slider.active = 0

                for i, step in enumerate(slider.steps):
                    val = step.args[0][0] if step.args and step.args[0] else str(i)
                    # Keep every step label populated with actual time so Plotly's currentvalue
                    # ALWAYS updates and displays the exact time during play, pause, and scrubbing
                    step.label = str(val)

                # Current time text box badge — placed cleanly above slider rail
                slider.currentvalue = dict(
                    prefix="⏱ Current Time: ",
                    suffix=f" {unit_str}",
                    visible=True,
                    xanchor="left",
                    offset=18,
                    font=dict(size=15, color="#0f172a", family="system-ui, -apple-system, sans-serif"),
                )
                # Place slider rail to the right of play/pause buttons (x=0.12) to prevent overlap
                slider.x = 0.12
                slider.len = 0.85
                slider.y = -0.05
                slider.pad = dict(b=10, t=30)
                slider.ticklen = 4
                slider.minorticklen = 0

            html = fig.to_html(full_html=True)

            # Script to keep bottom rail neat (Start, Middle, End milestones only)
            # and guarantee Current Time display is never blank under any interaction
            init_script = f"""
<script>
(function() {{
    function formatSliderMilestones() {{
        // 1. Keep bottom tick marks neat: display only Start, Middle, and End numbers
        var labelsContainer = document.querySelector('.slider-labels');
        if (labelsContainer) {{
            var labelTexts = labelsContainer.querySelectorAll('.slider-label-group text');
            if (labelTexts && labelTexts.length > 2) {{
                var total = labelTexts.length;
                var midIdx = Math.floor((total - 1) / 2);
                labelTexts.forEach(function(el, idx) {{
                    if (idx === 0 || idx === total - 1 || idx === midIdx) {{
                        el.style.display = '';
                    }} else {{
                        el.style.display = 'none';
                    }}
                }});
            }}
        }}

        // 2. Safety check: ensure current time display badge is never empty
        var cvNodes = document.querySelectorAll('.slider-group > text');
        cvNodes.forEach(function(el) {{
            if (el && el.textContent && /⏱ Current Time:\\s*{unit_str}/.test(el.textContent)) {{
                el.textContent = '⏱ Current Time: 0 {unit_str}';
            }}
        }});
    }}

    function setupSliderFormatting() {{
        formatSliderMilestones();

        var graphDiv = document.querySelector('.plotly-graph-div');
        if (graphDiv) {{
            if (window.MutationObserver) {{
                var observer = new MutationObserver(function() {{
                    formatSliderMilestones();
                }});
                observer.observe(graphDiv, {{ childList: true, subtree: true }});
            }}
            if (window.Plotly && graphDiv.on) {{
                graphDiv.on('plotly_afterplot', formatSliderMilestones);
                graphDiv.on('plotly_relayout', formatSliderMilestones);
            }}
        }}
    }}

    document.addEventListener('DOMContentLoaded', setupSliderFormatting);
    window.addEventListener('load', setupSliderFormatting);
    setTimeout(setupSliderFormatting, 50);
    setTimeout(setupSliderFormatting, 200);
    setTimeout(setupSliderFormatting, 600);
    setTimeout(setupSliderFormatting, 1200);
}})();
</script>
"""
            if "</body>" in html:
                html = html.replace("</body>", f"{init_script}</body>")
            else:
                html = html + init_script

            return html
        except Exception as e:
            print(f"[AnalyticsAgent] Animation generation note: {e}")
            return None

    def _infer_entity_icon(self, ir: Optional[Dict[str, Any]]) -> str:
        """Infer contextual emoji for entities if not specified in IR."""
        if not ir:
            return "👤"
        text = (ir.get("system_name", "") + " " + ir.get("description", "")).lower()
        if any(k in text for k in ["hospital", "patient", "clinic", "triage", "doctor", "nurse", "medical", "er"]):
            return "🤒"
        elif any(k in text for k in ["manufacturing", "factory", "machining", "cnc", "workpiece", "part", "assembly"]):
            return "📦"
        elif any(k in text for k in ["airport", "passenger", "flight", "cargo", "luggage"]):
            return "🧳"
        elif any(k in text for k in ["restaurant", "cafe", "diner", "food"]):
            return "🍽️"
        elif any(k in text for k in ["car", "vehicle", "traffic", "wash", "drive"]):
            return "🚗"
        return "👤"
