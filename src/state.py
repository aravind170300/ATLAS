"""
PipelineState — shared truth object that flows through all 5 agents.

All agents READ from and WRITE to a single PipelineState instance,
which is also mirrored into Streamlit session_state for live UI updates.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


# ─── Agent Status Enum ────────────────────────────────────────────────────────

class AgentStatus(str, Enum):
    IDLE     = "idle"
    RUNNING  = "running"
    DONE     = "done"
    ERROR    = "error"
    SKIPPED  = "skipped"


# ─── Per-Agent Info ───────────────────────────────────────────────────────────

@dataclass
class AgentInfo:
    """Tracks the live state of a single agent execution."""
    key: str                                      # e.g. "analyst"
    display_name: str                             # e.g. "System Analyst"
    role: str                                     # Short role description
    icon: str                                     # Emoji icon

    status: AgentStatus = AgentStatus.IDLE
    started_at: Optional[float] = None            # time.time() timestamp
    elapsed_seconds: Optional[float] = None
    output_summary: Optional[str] = None
    error_message: Optional[str] = None
    log_lines: List[str] = field(default_factory=list)
    retry_count: int = 0

    def add_log(self, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_lines.append(f"[{ts}] {message}")

    @property
    def elapsed_str(self) -> str:
        if self.elapsed_seconds is None:
            return "—"
        if self.elapsed_seconds < 60:
            return f"{self.elapsed_seconds:.1f}s"
        return f"{self.elapsed_seconds/60:.1f}m"


# ─── Full Pipeline State ──────────────────────────────────────────────────────

@dataclass
class PipelineState:
    """
    Central shared state object for one GenSim-IFM pipeline run.

    The pipeline.py orchestrator mutates this object in place and yields it
    after each agent completes so the Streamlit UI can re-render live status.
    """

    # Identity
    run_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8].upper())
    user_prompt: str = ""
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    completed_at: Optional[str] = None

    # Agent info (ordered pipeline)
    agents: Dict[str, AgentInfo] = field(default_factory=lambda: {
        "analyst":   AgentInfo("analyst",   "System Analyst",     "Industrial Systems Engineer",    "🔍"),
        "spatial":   AgentInfo("spatial",   "Spatial Architect",  "Facility Layout & Geometry",     "📐"),
        "coder":     AgentInfo("coder",     "SimPy Coder",        "Software Engineer",              "💻"),
        "verifier":  AgentInfo("verifier",  "Verifier",           "Automated QA & Debugger",        "🛡️"),
        "analytics": AgentInfo("analytics", "Analytics Agent",    "Operations Research Analyst",    "📊"),
    })

    # Agent 1 output
    simulation_ir: Optional[Dict[str, Any]] = None

    # Agent 2 output
    event_position_df: Optional[Any] = None       # pandas DataFrame
    topology_descriptor: Optional[Dict[str, Any]] = None  # LLM topology classification result

    # Agent 3 output
    generated_code: Optional[str] = None
    generated_filename: Optional[str] = None

    # Agent 4 output
    event_log_df: Optional[Any] = None            # pandas DataFrame
    execution_stdout: Optional[str] = None
    execution_errors: Optional[str] = None
    heal_history: List[str] = field(default_factory=list)

    # Agent 5 output
    analytics_report_md: Optional[str] = None
    kpis: Optional[Dict[str, Any]] = None         # {throughput, avg_wait, utilization, ...}
    animation_html: Optional[str] = None

    # Pipeline metadata
    total_retries: int = 0
    pipeline_success: Optional[bool] = None
    failure_reason: Optional[str] = None

    # ── Helpers ────────────────────────────────────────────────────────────────

    @property
    def agent_list(self) -> List[AgentInfo]:
        """Ordered list of agents for pipeline display."""
        return list(self.agents.values())

    @property
    def is_complete(self) -> bool:
        return self.pipeline_success is not None

    @property
    def current_running_agent(self) -> Optional[str]:
        for key, agent in self.agents.items():
            if agent.status == AgentStatus.RUNNING:
                return key
        return None

    def set_agent_running(self, key: str) -> None:
        import time
        a = self.agents[key]
        a.status = AgentStatus.RUNNING
        a.started_at = time.time()
        a.add_log(f"Starting {a.display_name}…")

    def set_agent_done(self, key: str, summary: str = "") -> None:
        import time
        a = self.agents[key]
        a.status = AgentStatus.DONE
        if a.started_at:
            a.elapsed_seconds = time.time() - a.started_at
        a.output_summary = summary
        a.add_log(f"✅ Completed in {a.elapsed_str}")

    def set_agent_error(self, key: str, error: str) -> None:
        import time
        a = self.agents[key]
        a.status = AgentStatus.ERROR
        if a.started_at:
            a.elapsed_seconds = time.time() - a.started_at
        a.error_message = error
        a.add_log(f"❌ Error: {error[:120]}")

    def to_session_dict(self) -> Dict[str, Any]:
        """Serialize for Streamlit session state storage."""
        return {
            "run_id": self.run_id,
            "user_prompt": self.user_prompt,
            "created_at": self.created_at,
            "agent_statuses": {k: v.status.value for k, v in self.agents.items()},
            "agent_times": {k: v.elapsed_str for k, v in self.agents.items()},
            "simulation_ir": self.simulation_ir,
            "generated_code": self.generated_code,
            "kpis": self.kpis,
            "pipeline_success": self.pipeline_success,
        }
