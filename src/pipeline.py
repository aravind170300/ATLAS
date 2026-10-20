"""
Master Pipeline Orchestrator

Connects all 5 agents in sequence with error recovery.
Yields PipelineState after each agent step so the Streamlit UI can
stream live status updates without blocking.

Usage (from Streamlit):
    pipeline = SimulationPipeline(config)
    for state in pipeline.run(user_prompt):
        # Update session state and re-render UI
        st.session_state.pipeline_state = state
        st.rerun()
"""

from __future__ import annotations

import time
import traceback
from typing import Dict, Any, Generator

from src.state import PipelineState, AgentStatus
from src.agents.analyst_agent import AnalystAgent
from src.agents.spatial_agent import SpatialAgent
from src.agents.coder_agent import CoderAgent
from src.agents.verifier_agent import VerifierAgent
from src.agents.analytics_agent import AnalyticsAgent


class SimulationPipeline:
    """
    Orchestrates the 5-agent pipeline:
      1. AnalystAgent   — NL → IR JSON
      2. SpatialAgent   — IR → event_position_df
      3. CoderAgent     — IR + layout → SimPy code
      4. VerifierAgent  — Execute + self-heal (max N retries)
      5. AnalyticsAgent — Event log → KPIs + report + animation
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.max_retries: int = config.get("pipeline", {}).get("max_self_healing_retries", 3)

        # Instantiate agents (lazy — LLM clients initialized on first call)
        self.analyst   = AnalystAgent(config)
        self.spatial   = SpatialAgent(config)
        self.coder     = CoderAgent(config)
        self.verifier  = VerifierAgent(config)
        self.analytics = AnalyticsAgent(config)

    # ── Public API ─────────────────────────────────────────────────────────────

    def run(self, user_prompt: str) -> Generator[PipelineState, None, None]:
        """
        Run the full pipeline.
        Yields PipelineState after each significant state change.
        The caller should update Streamlit session_state on each yield.
        """
        state = PipelineState(user_prompt=user_prompt)
        yield state  # Initial idle state

        # ── Agent 1: System Analyst ──────────────────────────────────────────
        state.set_agent_running("analyst")
        yield state
        try:
            simulation_ir = self.analyst.run(user_prompt)
            state.simulation_ir = simulation_ir

            n_stages = len(simulation_ir.get("stages", []))
            if simulation_ir.get("_stub"):
                reason = simulation_ir.get("_stub_reason", "LLM unavailable")
                raw_out = simulation_ir.get("_llm_raw_output", "")
                state.set_agent_done(
                    "analyst",
                    f"⚠️ Stub IR (LLM failed) — {reason[:80]}",
                )
                state.agents["analyst"].add_log(f"[WARN] Using fallback IR. Reason: {reason}")
                if raw_out:
                    state.agents["analyst"].add_log(f"[LLM RAW OUTPUT]: {raw_out[:300]}")
            else:
                warnings = simulation_ir.get("warnings", [])
                summary = f"Extracted {n_stages} stage(s)"
                if warnings:
                    summary += f" ⚠️ {warnings[0]}"
                state.set_agent_done("analyst", summary)
                for w in warnings:
                    state.agents["analyst"].add_log(f"[WARN] {w}")

        except Exception as e:
            state.set_agent_error("analyst", str(e))
            state.pipeline_success = False
            state.failure_reason = f"Agent 1 (Analyst) failed: {e}"
            yield state
            return
        yield state

        # ── Agent 2: Spatial Architect ───────────────────────────────────────
        state.set_agent_running("spatial")
        yield state
        try:
            spatial_result = self.spatial.run(state.simulation_ir)
            state.event_position_df   = spatial_result["event_position_df"]
            state.topology_descriptor = spatial_result["topology_descriptor"]
            n_stations = len(state.event_position_df) if state.event_position_df is not None else 0
            layout_type = state.topology_descriptor.get("layout_type", "linear")
            state.set_agent_done("spatial", f"Placed {n_stations} event positions ({layout_type})")
        except Exception as e:
            state.set_agent_error("spatial", str(e))
            state.pipeline_success = False
            state.failure_reason = f"Agent 2 (Spatial) failed: {e}"
            yield state
            return
        yield state

        # ── Agent 3 + 4: Coder + Verifier (self-healing loop) ───────────────
        for attempt in range(self.max_retries + 1):
            # --- Agent 3: Coder ---
            state.set_agent_running("coder")
            if attempt > 0:
                state.agents["coder"].add_log(f"Self-healing attempt {attempt}/{self.max_retries}…")
            yield state
            try:
                code_result = self.coder.run(
                    simulation_ir=state.simulation_ir,
                    event_position_df=state.event_position_df,
                    repair_instructions=state.heal_history[-1] if state.heal_history else None,
                    current_code=state.generated_code if attempt > 0 else None,
                )
                state.generated_code = code_result["code"]
                state.generated_filename = code_result.get("filename", "simulation.py")
                state.set_agent_done("coder", f"Generated {len(state.generated_code.splitlines())} lines")
            except Exception as e:
                state.set_agent_error("coder", str(e))
                state.pipeline_success = False
                state.failure_reason = f"Agent 3 (Coder) failed: {e}"
                yield state
                return
            yield state

            # --- Agent 4: Verifier ---
            state.set_agent_running("verifier")
            yield state
            try:
                verify_result = self.verifier.run(
                    code=state.generated_code,
                    event_position_df=state.event_position_df,
                    simulation_ir=state.simulation_ir,
                )
                if verify_result["success"]:
                    state.event_log_df = verify_result.get("event_log_df")
                    state.execution_stdout = verify_result.get("stdout", "")
                    state.set_agent_done("verifier", f"✅ {verify_result.get('n_events', '?')} events logged")
                    state.total_retries = attempt
                    break
                else:
                    # Verification failed — prepare for self-healing
                    error_msg = verify_result.get("error", "Unknown execution error")
                    state.heal_history.append(error_msg)
                    state.total_retries = attempt + 1
                    if attempt < self.max_retries:
                        state.agents["verifier"].add_log(f"⚠️ Heal attempt {attempt+1}: {error_msg[:80]}")
                        state.agents["verifier"].status = AgentStatus.IDLE
                        state.agents["coder"].status = AgentStatus.IDLE
                        yield state
                    else:
                        # Retries exhausted — try template fallback for standard or multi-stage systems
                        state.agents["verifier"].add_log("🔄 Retries exhausted. Falling back to verified base template…")
                        fallback_code = self.coder.template_manager.render_template(state.simulation_ir)
                        fb_verify = self.verifier.run(
                            code=fallback_code,
                            event_position_df=state.event_position_df,
                            simulation_ir=state.simulation_ir,
                        )
                        if fb_verify["success"]:
                            state.generated_code = fallback_code
                            state.event_log_df = fb_verify.get("event_log_df")
                            state.execution_stdout = fb_verify.get("stdout", "")
                            state.set_agent_done("verifier", f"✅ {fb_verify.get('n_events', '?')} events (template fallback)")
                            state.total_retries = attempt + 1
                            break

                        state.set_agent_error("verifier", f"Max retries ({self.max_retries}) exhausted")
                        state.pipeline_success = False
                        state.failure_reason = f"Self-healing failed after {self.max_retries} attempts: {error_msg[:100]}"
                        yield state
                        return
            except Exception as e:
                state.set_agent_error("verifier", str(e))
                state.pipeline_success = False
                state.failure_reason = f"Agent 4 (Verifier) failed: {e}"
                yield state
                return
            yield state

        # ── Agent 5: Analytics ───────────────────────────────────────────────
        state.set_agent_running("analytics")
        yield state
        try:
            analytics_result = self.analytics.run(
                event_log_df=state.event_log_df,
                simulation_ir=state.simulation_ir,
                event_position_df=state.event_position_df,
                generated_code=state.generated_code,
            )
            state.kpis               = analytics_result.get("kpis")
            state.analytics_report_md = analytics_result.get("report_md")
            state.animation_html     = analytics_result.get("animation_html")
            state.set_agent_done("analytics", "Dashboard & report ready")
        except Exception as e:
            # Analytics failure is non-fatal — simulation still succeeded
            state.set_agent_error("analytics", str(e))
            state.agents["analytics"].add_log("Analytics failed but simulation data is available")

        state.pipeline_success = True
        state.completed_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        yield state  # Final state
