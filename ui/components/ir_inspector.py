"""
IR Inspector Component — Tab 5
JSON tree viewer for the Simulation Intermediate Representation,
with schema validation, edit & re-run, and export capabilities.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import streamlit as st


_SCHEMA_PATH = Path(__file__).parent.parent.parent / "schema" / "simulation_ir.json"


def render_ir_inspector(
    pipeline_state=None,
    on_rerun: Optional[Callable[[Dict], None]] = None,
) -> None:
    """
    Render the IR Inspector tab.

    Args:
        pipeline_state: PipelineState with simulation_ir.
        on_rerun:       Callback to re-run pipeline from a manually edited IR.
    """
    ir: Optional[Dict[str, Any]] = None
    if pipeline_state:
        ir = getattr(pipeline_state, "simulation_ir", None)
    if ir is None:
        ir = st.session_state.get("simulation_ir")

    # ── Header ─────────────────────────────────────────────────────────────────
    col_h, col_val = st.columns([3, 1])
    with col_h:
        st.markdown("### 🔬 IR Inspector")
        st.caption("Intermediate Representation — the structured contract between NL and code generation.")
    with col_val:
        if ir:
            is_valid, errors = _validate_ir(ir)
            if is_valid:
                st.markdown('<span class="tag green">✓ Valid Schema</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="tag" style="background:#fee2e2;color:#b91c1c;">✗ Invalid</span>', unsafe_allow_html=True)

    if not ir:
        _render_empty_state()
        return

    # ── Two-column layout: JSON viewer + metadata ──────────────────────────────
    col_json, col_meta = st.columns([3, 1])

    with col_json:
        _render_json_editor(ir, on_rerun)

    with col_meta:
        _render_ir_metadata(ir)
        _render_stability_check(ir)

    # ── Schema validation details ──────────────────────────────────────────────
    _render_schema_validation(ir)

    # ── Heal history ──────────────────────────────────────────────────────────
    if pipeline_state:
        heal_history = getattr(pipeline_state, "heal_history", [])
        if heal_history:
            with st.expander(f"🔄 Self-Healing History ({len(heal_history)} attempts)", expanded=False):
                for i, entry in enumerate(heal_history, 1):
                    st.markdown(f"**Attempt {i}:**")
                    st.code(entry, language=None)


# ── Sub-Components ─────────────────────────────────────────────────────────────

def _render_json_editor(ir: Dict[str, Any], on_rerun) -> None:
    """Render an editable JSON text area with action buttons."""
    ir_json_str = json.dumps(ir, indent=2)

    # Action toolbar
    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        st.download_button(
            "⬇ Export IR",
            data=ir_json_str,
            file_name="simulation_ir.json",
            mime="application/json",
            use_container_width=True,
        )
    with c2:
        if st.button("📋 Copy JSON", use_container_width=True):
            st.toast("JSON ready to copy from editor below!", icon="📋")

    # Editable text area
    edited_json_str = st.text_area(
        label="Simulation IR JSON",
        value=ir_json_str,
        height=480,
        key="ir_editor_textarea",
        label_visibility="collapsed",
        help="Edit the IR JSON directly, then click 'Re-Run from IR' to bypass Agent 1.",
    )

    # Re-run from edited IR
    if on_rerun and edited_json_str != ir_json_str:
        st.info("💡 IR modified. Click **Re-Run from IR** to use this version.")
        if st.button("▶ Re-Run from IR", type="primary"):
            try:
                new_ir = json.loads(edited_json_str)
                is_valid, errors = _validate_ir(new_ir)
                if not is_valid:
                    st.error(f"Schema validation failed:\n{chr(10).join(errors)}")
                else:
                    st.session_state.simulation_ir = new_ir
                    on_rerun(new_ir)
            except json.JSONDecodeError as e:
                st.error(f"Invalid JSON: {e}")


def _render_ir_metadata(ir: Dict[str, Any]) -> None:
    """Show a compact metadata summary of the IR."""
    st.markdown('<div class="section-label">System Info</div>', unsafe_allow_html=True)

    system_name = ir.get("system_name", "—")
    st.markdown(f"**Name:** {system_name}")

    entities = ir.get("entities", {})
    st.markdown(f"**Entity:** {entities.get('name', '—')}")
    st.markdown(f"**Arrival:** {entities.get('arrival_distribution', '—')}")

    resources = ir.get("resources", [])
    st.markdown(f"**Resources:** {len(resources)}")
    for r in resources:
        st.markdown(f"- {r.get('name', '?')} (cap: {r.get('capacity', '?')})")

    stages = ir.get("stages", [])
    st.markdown(f"**Stages:** {len(stages)}")
    for s in stages:
        st.markdown(f"- {s.get('name', '?')} ({s.get('service_distribution', '?')})")

    cfg = ir.get("simulation_config", {})
    st.markdown(f"**Duration:** {cfg.get('duration', '?')} {cfg.get('time_unit', '')}")
    st.markdown(f"**Warm-up:** {cfg.get('warm_up_period', 0)}")
    st.markdown(f"**Seed:** {cfg.get('random_seed', '?')}")

    if ir.get("_stub"):
        st.warning("⚠️ Stub IR — real LLM extraction pending (Phase 3).")


def _render_stability_check(ir: Dict[str, Any]) -> None:
    """Compute and display ρ for each stage."""
    st.markdown('<div class="section-label" style="margin-top:12px;">Stability Check (ρ)</div>', unsafe_allow_html=True)

    entities = ir.get("entities", {})
    arrival_params = entities.get("arrival_params", {})
    lam = None

    arr_dist = entities.get("arrival_distribution", "exponential")
    if arr_dist == "exponential":
        mean_iat = arrival_params.get("mean_interarrival") or (1.0 / arrival_params["rate"] if "rate" in arrival_params else None)
        if mean_iat:
            lam = 1.0 / mean_iat

    if lam is None:
        st.caption("Cannot compute ρ without arrival rate.")
        return

    resources_map = {r["name"]: r.get("capacity", 1) for r in ir.get("resources", [])}

    for stage in ir.get("stages", []):
        svc_params = stage.get("service_params", {})
        svc_mean = svc_params.get("mean") or svc_params.get("value")
        if not svc_mean:
            continue
        mu = 1.0 / svc_mean
        c  = resources_map.get(stage.get("resource", ""), 1)
        rho = lam / (c * mu)

        color = "#16a34a" if rho < 0.85 else ("#d97706" if rho < 1.0 else "#dc2626")
        icon  = "✅" if rho < 0.85 else ("⚠️" if rho < 1.0 else "🔴")
        st.markdown(
            f"**{stage.get('name', '?')}**: "
            f"<span style='color:{color};font-weight:700;'>{icon} ρ = {rho:.3f}</span>",
            unsafe_allow_html=True,
        )


def _render_schema_validation(ir: Dict[str, Any]) -> None:
    """Run and show JSON schema validation results."""
    is_valid, errors = _validate_ir(ir)
    with st.expander(f"📋 Schema Validation {'✅ Passed' if is_valid else f'❌ {len(errors)} issues'}", expanded=not is_valid):
        if is_valid:
            st.success("IR conforms to `schema/simulation_ir.json`.")
        else:
            for err in errors:
                st.error(err)


def _render_empty_state() -> None:
    st.markdown("""
    <div class="empty-state">
        <span class="empty-state-icon">🔬</span>
        <div class="empty-state-title">No IR Generated Yet</div>
        <div class="empty-state-desc">
            The Simulation Intermediate Representation will appear here
            after Agent 1 processes your system description.
            <br><br>
            You can also paste and validate your own IR JSON here.
        </div>
    </div>""", unsafe_allow_html=True)

    # Allow paste-and-validate even without a run
    st.markdown("---")
    st.markdown("**Paste & Validate IR**")
    paste = st.text_area("Paste IR JSON here", height=200, key="ir_paste_area", placeholder='{"system_name": "...", ...}')
    if st.button("Validate JSON"):
        try:
            ir = json.loads(paste)
            is_valid, errors = _validate_ir(ir)
            if is_valid:
                st.success("✅ Valid IR schema!")
                st.session_state.simulation_ir = ir
            else:
                for e in errors:
                    st.error(e)
        except json.JSONDecodeError as e:
            st.error(f"Invalid JSON: {e}")


# ── Schema Validation Helper ───────────────────────────────────────────────────

def _validate_ir(ir: Dict[str, Any]):
    """Validate against schema/simulation_ir.json using jsonschema if available."""
    try:
        import jsonschema
        if _SCHEMA_PATH.exists():
            with open(_SCHEMA_PATH) as f:
                schema = json.load(f)
            try:
                jsonschema.validate(ir, schema)
                return True, []
            except jsonschema.ValidationError as e:
                return False, [f"Validation error: {e.message} (at {'.'.join(str(p) for p in e.path)})"]
            except jsonschema.SchemaError as e:
                return False, [f"Schema error: {e.message}"]
        else:
            # Minimal manual check
            required = ["system_name", "entities", "resources", "stages", "simulation_config"]
            missing = [k for k in required if k not in ir]
            if missing:
                return False, [f"Missing required fields: {missing}"]
            return True, []
    except ImportError:
        # jsonschema not installed — do minimal check
        required = ["system_name", "entities", "resources", "stages", "simulation_config"]
        missing = [k for k in required if k not in ir]
        if missing:
            return False, [f"Missing required fields: {missing}"]
        return True, []
