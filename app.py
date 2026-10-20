"""
GenSim-IFM: Agentic AI for Autonomous Discrete-Event Simulation & Animated Digital Twins
Main Streamlit Application Entry Point

Run with:  streamlit run app.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

# ── Python path setup ─────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st

# ── Page Config (MUST be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="GenSim-IFM · Digital Twin Generator",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": "https://github.com/hsma-programme/vidigi",
        "Report a bug": None,
        "About": "**GenSim-IFM** — Agentic AI for Discrete-Event Simulation & Animated Digital Twins\n\nIIT Bombay MTP · Industrial Foundation Models",
    },
)

# ── Load CSS ──────────────────────────────────────────────────────────────────
def _load_css() -> None:
    css_file = Path(__file__).parent / "ui" / "styles" / "theme.css"
    if css_file.exists():
        st.markdown(f"<style>{css_file.read_text()}</style>", unsafe_allow_html=True)

_load_css()

# ── Load Config ───────────────────────────────────────────────────────────────
@st.cache_resource
def _load_config() -> Dict[str, Any]:
    import yaml
    config: Dict[str, Any] = {}
    for fname in ["model_config.yaml", "settings.yaml"]:
        p = Path(__file__).parent / "config" / fname
        if p.exists():
            config.update(yaml.safe_load(p.read_text()))
    return config

CONFIG = _load_config()

# ── Session State Init ────────────────────────────────────────────────────────
def _init_state() -> None:
    defaults: Dict[str, Any] = {
        # Chat
        "messages": [],
        # Pipeline
        "pipeline_state": None,
        "is_running": False,
        # Outputs
        "generated_code": "",
        "simulation_ir": None,
        "event_log_df": None,
        "animation_html": None,
        # Agent status (mirrored from pipeline_state for quick access)
        "agent_statuses": {k: "idle" for k in ["analyst", "spatial", "coder", "verifier", "analytics"]},
        "agent_times":    {k: "—"    for k in ["analyst", "spatial", "coder", "verifier", "analytics"]},
        "agent_logs":     {k: []     for k in ["analyst", "spatial", "coder", "verifier", "analytics"]},
        # History
        "run_history": [],
        # Config (can be overridden by sidebar)
        "llm_model": CONFIG.get("ollama", {}).get("default_model", "qwen2.5:7b"),
        "temperature": CONFIG.get("ollama", {}).get("temperatures", {}).get("coder", 0.2),
        "sim_duration": CONFIG.get("simulation_defaults", {}).get("duration", 500.0),
        "random_seed":  CONFIG.get("simulation_defaults", {}).get("random_seed", 42),
        "settings": CONFIG,
        # UI
        "code_modified": False,
        "active_run_id": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

_init_state()

# ── Import UI components ──────────────────────────────────────────────────────
from ui.components.chat_panel       import render_chat_panel, add_message, EXAMPLE_SCENARIOS
from ui.components.agent_triage     import render_agent_triage
from ui.components.code_editor      import render_code_editor
from ui.components.animation_viewer import render_animation_viewer
from ui.components.analytics_dashboard import render_analytics_dashboard
from ui.components.ir_inspector     import render_ir_inspector

# ── Pipeline import & helpers ────────────────────────────────────────────────
from src.pipeline import SimulationPipeline

def _get_pipeline() -> SimulationPipeline:
    """Create a fresh SimulationPipeline instance configured with active sidebar settings."""
    import copy
    cfg = copy.deepcopy(CONFIG)

    # Propagate selected model to Ollama config
    selected_model = st.session_state.get("llm_model")
    if selected_model:
        cfg.setdefault("ollama", {})["default_model"] = selected_model

    # Propagate temperature override
    selected_temp = st.session_state.get("temperature")
    if selected_temp is not None:
        cfg.setdefault("ollama", {}).setdefault("temperatures", {})
        cfg["ollama"]["temperatures"]["coder"] = float(selected_temp)

    # Propagate simulation defaults
    cfg.setdefault("simulation_defaults", {})["duration"] = float(st.session_state.get("sim_duration", 500.0))
    cfg.setdefault("simulation_defaults", {})["random_seed"] = int(st.session_state.get("random_seed", 42))

    pipeline = SimulationPipeline(cfg)
    # Proactively evict any other models from VRAM to optimize GPU memory
    try:
        if hasattr(pipeline.analyst, "llm") and hasattr(pipeline.analyst.llm, "unload_other_models"):
            pipeline.analyst.llm.unload_other_models()
    except Exception:
        pass

    return pipeline

def reset_all_state() -> None:
    """Completely reset all pipeline state, messages, agent triage, and tab outputs back to a clean start."""
    keys_to_clear = [
        "pipeline_state",
        "generated_code",
        "simulation_ir",
        "event_log_df",
        "animation_html",
        "active_run_id",
        "code_editor_textarea",
        "ir_editor_textarea",
        "_copy_trigger",
        "chat_user_input",
    ]
    for k in keys_to_clear:
        st.session_state.pop(k, None)

    st.session_state.messages = []
    st.session_state.is_running = False
    st.session_state.code_modified = False
    st.session_state.generated_code = ""
    st.session_state.simulation_ir = None
    st.session_state.event_log_df = None
    st.session_state.animation_html = None
    st.session_state.pipeline_state = None
    st.session_state.agent_statuses = {k: "idle" for k in ["analyst", "spatial", "coder", "verifier", "analytics"]}
    st.session_state.agent_times = {k: "—" for k in ["analyst", "spatial", "coder", "verifier", "analytics"]}
    st.session_state.agent_logs = {k: [] for k in ["analyst", "spatial", "coder", "verifier", "analytics"]}

# ── Pipeline Execution ────────────────────────────────────────────────────────

def run_pipeline(user_prompt: str) -> None:
    """
    Execute the 5-agent pipeline and stream status updates to the UI.
    Uses Streamlit's st.status context for live progress display.
    """
    add_message("user", user_prompt)
    st.session_state.is_running = True
    st.session_state.pipeline_state = None

    pipeline = _get_pipeline()

    # Override config with current sidebar settings
    CONFIG.setdefault("simulation_defaults", {})["duration"] = st.session_state.sim_duration
    CONFIG.setdefault("simulation_defaults", {})["random_seed"] = st.session_state.random_seed

    try:
        with st.status("🤖 Running GenSim-IFM Pipeline…", expanded=True) as status_box:
            for state in pipeline.run(user_prompt):
                st.session_state.pipeline_state = state

                # Mirror to session state for quick access
                if hasattr(state, "agents"):
                    st.session_state.agent_statuses = {k: v.status.value for k, v in state.agents.items()}
                    st.session_state.agent_times    = {k: v.elapsed_str   for k, v in state.agents.items()}
                    st.session_state.agent_logs     = {k: v.log_lines      for k, v in state.agents.items()}

                # Show running agent
                running = state.current_running_agent
                if running and hasattr(state, "agents"):
                    agent_info = state.agents[running]
                    status_box.write(f"{agent_info.icon} **{agent_info.display_name}** running…")

                # Mirror outputs
                if state.generated_code:
                    st.session_state.generated_code = state.generated_code
                if state.simulation_ir:
                    st.session_state.simulation_ir = state.simulation_ir
                if state.event_log_df is not None:
                    st.session_state.event_log_df = state.event_log_df
                if state.animation_html:
                    st.session_state.animation_html = state.animation_html

            # Final status
            final_state = st.session_state.pipeline_state
            if final_state and final_state.pipeline_success:
                status_box.update(label="✅ Pipeline Complete!", state="complete")
                add_message("assistant",
                    f"✅ **Simulation generated successfully** (Run `{final_state.run_id}`).\n\n"
                    f"- Check **📝 Code** tab to view/edit the SimPy simulation.\n"
                    f"- Check **📊 Analytics** tab for KPIs and charts.\n"
                    f"{'- Check **🎬 Animation** tab for the Vidigi digital twin.' if final_state.animation_html else ''}"
                )
                # Save to run history
                st.session_state.run_history.insert(0, final_state.to_session_dict())
                st.session_state.run_history = st.session_state.run_history[:10]
            elif final_state:
                status_box.update(label=f"❌ Pipeline Failed: {final_state.failure_reason}", state="error")
                add_message("assistant",
                    f"❌ **Pipeline failed** at step: `{final_state.failure_reason}`\n\n"
                    "Check the Agent Logs panel for details. You can try rephrasing your description."
                )

    except Exception as e:
        add_message("assistant", f"❌ Unexpected error: `{str(e)}`")
    finally:
        st.session_state.is_running = False
        st.rerun()


def load_ir_and_skip_agent1(ir: Dict[str, Any]) -> None:
    """Load a pre-validated IR and bypass Agent 1, starting from Agent 2."""
    st.session_state.simulation_ir = ir
    add_message("system", f"📂 Loaded pre-validated IR: **{ir.get('system_name', 'Unnamed')}**. Running from Agent 2…")
    # TODO: Phase 3 — implement skip-to-agent-2 pipeline entry
    st.info("IR loaded. Full pipeline bypass coming in Phase 3 — running full pipeline for now.")
    run_pipeline(f"Use this IR: {ir.get('description', ir.get('system_name', ''))}")


# ── Sidebar ───────────────────────────────────────────────────────────────────

def _render_sidebar() -> None:
    with st.sidebar:
        # Logo / title
        st.markdown("""
        <div style="padding: 8px 0 16px 0;">
            <div style="font-size: 1.3rem; font-weight: 800; color: #1e293b; letter-spacing: -0.5px;">
                🏭 GenSim-IFM
            </div>
            <div style="font-size: 0.7rem; color: #94a3b8; margin-top: 2px;">
                Industrial Foundation Models · IIT Bombay MTP
            </div>
        </div>""", unsafe_allow_html=True)

        st.divider()

        # ── Ollama Status ─────────────────────────────────────────────────────
        st.markdown('<div class="section-label">🦙 Ollama LLM (Local)</div>', unsafe_allow_html=True)

        @st.cache_data(ttl=10)
        def _check_ollama():
            try:
                import ollama
                resp = ollama.list()
                names = [m.get("name", "") or m.get("model", "") for m in resp.get("models", [])]
                return True, [n for n in names if n]
            except Exception:
                return False, []

        ollama_ok, ollama_models = _check_ollama()

        if ollama_ok:
            st.markdown('<span class="tag green">✓ Ollama Running</span>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<span class="tag" style="background:#fee2e2;color:#b91c1c;">✗ Ollama Offline</span>',
                unsafe_allow_html=True,
            )
            st.caption("Start with: `ollama serve`\nApp uses stub templates while offline.")

        # Model selector: show available models, default to qwen2.5:7b
        default_model = CONFIG.get("ollama", {}).get("default_model", "qwen2.5:7b")
        choices = sorted(set([default_model] + ollama_models))

        st.session_state.llm_model = st.selectbox(
            "Model",
            choices,
            index=choices.index(default_model) if default_model in choices else 0,
            help="Single model used across all 5 agents. Pull new models: `ollama pull <model>`",
        )

        # Pull button if selected model isn't downloaded yet
        if ollama_ok and st.session_state.llm_model not in ollama_models:
            if st.button(f"⬇ Pull {st.session_state.llm_model}", use_container_width=True):
                with st.spinner(f"Pulling {st.session_state.llm_model}… (may take a few minutes)"):
                    try:
                        import ollama
                        ollama.pull(st.session_state.llm_model)
                        _check_ollama.clear()
                        st.toast(f"✅ {st.session_state.llm_model} ready!", icon="🦙")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Pull failed: {e}")

        st.session_state.temperature = st.slider(
            "Temperature",
            min_value=0.0, max_value=1.0,
            value=float(st.session_state.get("temperature", 0.2)),
            step=0.05,
            help="0 = deterministic. Per-agent tuning is in config/model_config.yaml.",
        )

        st.divider()

        # ── Simulation Defaults ────────────────────────────────────────────────
        st.markdown('<div class="section-label">🎛️ Simulation Defaults</div>', unsafe_allow_html=True)

        st.session_state.sim_duration = st.number_input(
            "Duration (time units)",
            min_value=10.0, max_value=100000.0,
            value=float(st.session_state.get("sim_duration", 500.0)),
            step=50.0,
            help="Override the simulation duration (if not specified in prompt).",
        )
        st.session_state.random_seed = st.number_input(
            "Random Seed",
            min_value=0, max_value=99999,
            value=int(st.session_state.get("random_seed", 42)),
            step=1,
        )

        st.divider()

        # ── Run History ────────────────────────────────────────────────────────
        history = st.session_state.get("run_history", [])
        if history:
            st.markdown('<div class="section-label">📜 Run History</div>', unsafe_allow_html=True)
            for i, run in enumerate(history[:5]):
                run_id = run.get("run_id", f"Run {i+1}")
                ts     = run.get("created_at", "")[:16].replace("T", " ")
                success = run.get("pipeline_success", False)
                icon    = "✅" if success else "❌"
                if st.button(f"{icon} {run_id} · {ts}", key=f"history_{i}", use_container_width=True):
                    # Restore run state
                    st.session_state.simulation_ir   = run.get("simulation_ir")
                    st.session_state.generated_code  = run.get("generated_code", "")
                    st.toast(f"Loaded run {run_id}", icon="📂")
                    st.rerun()
            st.divider()

        # ── Export ─────────────────────────────────────────────────────────────
        st.markdown('<div class="section-label">📦 Export</div>', unsafe_allow_html=True)
        col_e1, col_e2 = st.columns(2)
        with col_e1:
            if st.session_state.get("simulation_ir"):
                ir_str = json.dumps(st.session_state.simulation_ir, indent=2)
                st.download_button("IR JSON", ir_str, "simulation_ir.json", "application/json",
                                   use_container_width=True, help="Download the Simulation IR")
        with col_e2:
            if st.session_state.get("generated_code"):
                st.download_button("Code .py", st.session_state.generated_code, "simulation.py",
                                   "text/x-python", use_container_width=True, help="Download SimPy code")

        # ── Session Reset ──────────────────────────────────────────────────────
        st.divider()
        if st.button("🔄 Reset Session (Fresh Start)", use_container_width=True, help="Clear all chats, logs, generated code, animation, and analytics"):
            reset_all_state()
            st.toast("Session reset back to fresh start!", icon="🔄")
            st.rerun()

        # ── About ──────────────────────────────────────────────────────────────
        st.divider()
        st.caption(
            "**GenSim-IFM** v0.1.0-skeleton\n\n"
            "Built on SimPy + Vidigi + Plotly\n\n"
            "IIT Bombay MTP · Industrial Foundation Models"
        )


# ── App Header ────────────────────────────────────────────────────────────────

def _render_header() -> None:
    col_title, col_status = st.columns([4, 1])
    with col_title:
        st.markdown("""
        <div class="gensim-header">
            <span style="font-size:1.8rem;">🏭</span>
            <div>
                <div class="gensim-title">GenSim-IFM</div>
                <div class="gensim-subtitle">Agentic AI · Discrete-Event Simulation · Animated Digital Twins</div>
            </div>
            <span class="gensim-badge">IIT Bombay MTP</span>
        </div>""", unsafe_allow_html=True)
    with col_status:
        if st.session_state.get("is_running"):
            st.markdown('<span class="status-badge running" style="margin-top:16px; display:inline-block;">⏳ RUNNING</span>', unsafe_allow_html=True)
        elif st.session_state.get("pipeline_state"):
            ps = st.session_state.pipeline_state
            if getattr(ps, "pipeline_success", None) is True:
                run_id = getattr(ps, "run_id", "?")
                st.markdown(f'<span class="status-badge done" style="margin-top:16px; display:inline-block;">✓ DONE · {run_id}</span>', unsafe_allow_html=True)
            elif getattr(ps, "pipeline_success", None) is False:
                st.markdown('<span class="status-badge error" style="margin-top:16px; display:inline-block;">✗ FAILED</span>', unsafe_allow_html=True)


# ── Main App ──────────────────────────────────────────────────────────────────

def main() -> None:
    _render_sidebar()
    _render_header()

    ps = st.session_state.get("pipeline_state")

    # ── 5 Main Tabs ───────────────────────────────────────────────────────────
    tab_studio, tab_code, tab_anim, tab_analytics, tab_ir = st.tabs([
        "🤖 Studio",
        "📝 Code",
        "🎬 Animation",
        "📊 Analytics",
        "🔬 IR Inspector",
    ])

    # ── Tab 1: Studio (Chat + Agent Triage) ──────────────────────────────────
    with tab_studio:
        col_chat, col_triage = st.columns([6, 4])

        with col_chat:
            render_chat_panel(
                on_submit=run_pipeline,
                on_load_ir=load_ir_and_skip_agent1,
                on_clear=reset_all_state,
            )

        with col_triage:
            render_agent_triage(pipeline_state=ps)

    # ── Tab 2: Code Studio ───────────────────────────────────────────────────
    with tab_code:
        render_code_editor(pipeline_state=ps)

    # ── Tab 3: Animation Viewer ──────────────────────────────────────────────
    with tab_anim:
        render_animation_viewer(pipeline_state=ps)

    # ── Tab 4: Analytics Dashboard ───────────────────────────────────────────
    with tab_analytics:
        render_analytics_dashboard(pipeline_state=ps)

    # ── Tab 5: IR Inspector ──────────────────────────────────────────────────
    with tab_ir:
        render_ir_inspector(
            pipeline_state=ps,
            on_rerun=load_ir_and_skip_agent1,
        )


if __name__ == "__main__":
    main()
