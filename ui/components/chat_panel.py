"""
Chat Panel Component — Tab 1 Left Column
Renders the conversation chat interface with message bubbles,
quick-start example buttons, and the user input box.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import streamlit as st


# ── Example Scenarios ──────────────────────────────────────────────────────────

EXAMPLE_SCENARIOS = [
    {
        "id":    "mm1",
        "icon":  "📦",
        "title": "M/M/1 Single Server",
        "tag":   "Classic",
        "desc":  "Customers arrive at rate λ=0.5/min, single server with mean service 1.5 min.",
        "prompt": (
            "Simulate a single-server queue where customers arrive according to a Poisson process "
            "with mean inter-arrival time of 2 minutes. The single server has an exponential service "
            "time with mean 1.5 minutes. Run for 500 minutes with a 50-minute warm-up."
        ),
        "ir_file": "mm1_queue.json",
    },
    {
        "id":    "er",
        "icon":  "🏥",
        "title": "Emergency Room Triage",
        "tag":   "Healthcare",
        "desc":  "Patients → Triage nurses → Physician consultation.",
        "prompt": (
            "Model a hospital emergency room. Patients arrive on average every 8 minutes. "
            "There are 2 triage nurses and each assessment takes between 3 and 15 minutes (triangular, mode 7). "
            "After triage, patients see one of 3 physicians with exponential consultation time averaging 20 minutes. "
            "Run for 8 hours (480 minutes) with 1-hour warm-up."
        ),
        "ir_file": "hospital_er.json",
    },
    {
        "id":    "tandem",
        "icon":  "🏭",
        "title": "3-Stage Tandem Factory",
        "tag":   "Manufacturing",
        "desc":  "Jackson network: Rough Machining → Finishing → Inspection.",
        "prompt": (
            "Simulate a 3-station CNC manufacturing cell. Workpieces arrive every 5 minutes on average "
            "(Poisson). Station A (Rough Machining, 1 CNC, exp mean 4 min) → Station B (Finishing, 1 CNC, "
            "exp mean 3.5 min) → Station C (Quality Inspection, 1 machine, exp mean 4.5 min). "
            "Run for 1000 minutes with 100-minute warm-up."
        ),
        "ir_file": "tandem_factory.json",
    },
]


# ── Main Render Function ───────────────────────────────────────────────────────

def render_chat_panel(
    on_submit: Callable[[str], None],
    on_load_ir: Callable[[Dict], None],
    on_clear: Optional[Callable[[], None]] = None,
) -> None:
    """
    Render the full chat panel (left column of Studio tab).

    Args:
        on_submit:  Called when user submits a new prompt.
        on_load_ir: Called when user clicks a quick-load example (passes IR dict).
        on_clear:   Called when user clicks Clear button.
    """
    # ── Quick-start examples ──────────────────────────────────────────────────
    if not st.session_state.get("messages"):
        _render_welcome_and_examples(on_submit, on_load_ir)
    else:
        _render_chat_history()
        _render_example_chips(on_submit)

    # ── Input box ─────────────────────────────────────────────────────────────
    st.divider()
    _render_input_box(on_submit, on_clear)


# ── Sub-Components ─────────────────────────────────────────────────────────────

def _render_welcome_and_examples(on_submit, on_load_ir) -> None:
    """Full welcome screen shown when chat is empty."""
    st.markdown("""
    <div class="empty-state" style="padding: 20px 0 12px 0; text-align:left;">
        <span style="font-size:0.82rem; color:#64748b;">
        Describe any industrial, healthcare, or logistics system in plain English.
        GenSim-IFM will analyze, model, and simulate it automatically.
        </span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-label">⚡ Quick Start Examples</div>', unsafe_allow_html=True)

    examples_dir = Path(__file__).parent.parent.parent / "examples"

    for ex in EXAMPLE_SCENARIOS:
        col_btn, col_load = st.columns([4, 1])
        with col_btn:
            if st.button(
                f"{ex['icon']} **{ex['title']}**  —  {ex['desc']}",
                key=f"example_{ex['id']}",
                use_container_width=True,
                help=f"Load: {ex['prompt'][:80]}…",
            ):
                on_submit(ex["prompt"])
        with col_load:
            ir_path = examples_dir / ex["ir_file"]
            if ir_path.exists():
                if st.button("IR", key=f"load_ir_{ex['id']}", help="Load pre-validated IR directly"):
                    with open(ir_path) as f:
                        on_load_ir(json.load(f))


def _render_chat_history() -> None:
    """Render all chat messages as styled bubbles."""
    messages: List[Dict] = st.session_state.get("messages", [])

    chat_html = '<div class="chat-container">'
    for msg in messages[-40:]:  # Show last 40 messages
        role = msg.get("role", "assistant")
        content = msg.get("content", "")
        ts = msg.get("timestamp", "")

        if role == "user":
            avatar = "👤"
            bubble_cls = "user"
        elif role == "system":
            avatar = "⚙️"
            bubble_cls = "system"
        else:
            avatar = "🤖"
            bubble_cls = "assistant"

        chat_html += f"""
        <div class="chat-message {role}">
            <div class="chat-avatar {role}">{avatar}</div>
            <div>
                <div class="chat-bubble {bubble_cls}">{_escape_html(content)}</div>
                <div class="chat-timestamp">{ts}</div>
            </div>
        </div>"""

    chat_html += "</div>"
    st.markdown(chat_html, unsafe_allow_html=True)


def _render_example_chips(on_submit) -> None:
    """Compact example buttons shown below the chat when there are messages."""
    with st.expander("⚡ Try an Example", expanded=False):
        for ex in EXAMPLE_SCENARIOS:
            if st.button(f"{ex['icon']} {ex['title']}", key=f"chip_{ex['id']}", use_container_width=True):
                on_submit(ex["prompt"])


def _render_input_box(
    on_submit: Callable[[str], None],
    on_clear: Optional[Callable[[], None]] = None,
) -> None:
    """Render the user input text area and submit button."""
    with st.form(key="chat_input_form", clear_on_submit=True):
        user_input = st.text_area(
            label="Your system description",
            placeholder=(
                "Example: Simulate a call center with 4 agents where calls arrive every 3 minutes "
                "on average and handling time is exponentially distributed with mean 10 minutes…"
            ),
            height=100,
            label_visibility="collapsed",
        )
        col_submit, col_clear = st.columns([3, 1])
        with col_submit:
            submitted = st.form_submit_button(
                "▶ Generate Simulation",
                use_container_width=True,
                type="primary",
                disabled=st.session_state.get("is_running", False),
            )
        with col_clear:
            clear = st.form_submit_button("🗑 Clear", use_container_width=True)

    if submitted and user_input.strip():
        on_submit(user_input.strip())
    if clear:
        if on_clear:
            on_clear()
        else:
            # Fallback full reset
            for k in [
                "pipeline_state", "generated_code", "simulation_ir", "event_log_df",
                "animation_html", "active_run_id", "code_editor_textarea",
                "ir_editor_textarea", "_copy_trigger", "chat_user_input",
            ]:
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
        st.rerun()


# ── Helpers ────────────────────────────────────────────────────────────────────

def add_message(role: str, content: str) -> None:
    """Add a message to session_state.messages with a timestamp."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    st.session_state.messages.append({
        "role": role,
        "content": content,
        "timestamp": datetime.now().strftime("%H:%M"),
    })


def _escape_html(text: str) -> str:
    """Minimal HTML escaping for chat bubble content."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")
