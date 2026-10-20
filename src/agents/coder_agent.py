"""
Agent 3: SimPy + Vidigi Coder Agent
Responsibility: IR JSON + event_position_df → Executable Python simulation code

Uses qwen2.5:7b via Ollama for code generation.
Falls back to the template-based M/M/1 skeleton if Ollama is unavailable or if code is invalid.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

import pandas as pd

from src.engine.prompt_loader import PromptLoader
from src.engine.template_manager import TemplateManager
from src.engine.llm_client import get_llm_client


class CoderAgent:
    """
    Generates executable, idiomatic Python simulation code using SimPy + Vidigi,
    ready for sandboxed execution by Agent 4.

    Input:
        simulation_ir:       dict — validated IR from Agent 1
        event_position_df:   pd.DataFrame — spatial layout from Agent 2
        repair_instructions: Optional[str] — self-healing instructions from Agent 4
        current_code:        Optional[str] — failing code from previous attempt

    Output: dict — {"code": str, "filename": str}
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.llm    = get_llm_client(config)
        self.temperature = (
            config.get("ollama", {}).get("temperatures", {}).get("coder", 0.2)
        )
        self.prompt_loader    = PromptLoader()
        self.template_manager = TemplateManager()
        self._system_prompt   = self.prompt_loader.load("coder_system")

    # ── Public API ─────────────────────────────────────────────────────────────

    def run(
        self,
        simulation_ir: Dict[str, Any],
        event_position_df: pd.DataFrame,
        repair_instructions: Optional[str] = None,
        current_code: Optional[str] = None,
    ) -> Dict[str, str]:
        """
        Generate SimPy + Vidigi simulation code.

        Falls back to template-based code if Ollama is unavailable.
        """
        name = simulation_ir.get("system_name", "simulation").replace(" ", "_").lower()
        filename = f"{name}.py"

        if not self.llm.is_available():
            code = self.template_manager.render_template(simulation_ir)
            return {"code": code, "filename": filename, "_stub": True}

        try:
            raw_output = self._call_llm(simulation_ir, event_position_df, repair_instructions, current_code)
            code = self.llm.extract_python_code(raw_output)

            # Sanity check on generated code
            if not code or "import simpy" not in code or "event_log" not in code:
                # LLM output was malformed — fallback to template
                code = self.template_manager.render_template(simulation_ir)
                return {"code": code, "filename": filename, "_stub": True}

            return {"code": code, "filename": filename}
        except Exception:
            code = self.template_manager.render_template(simulation_ir)
            return {"code": code, "filename": filename, "_stub": True}

    # ── Private Methods ────────────────────────────────────────────────────────

    def _call_llm(
        self,
        ir: Dict[str, Any],
        epdf: pd.DataFrame,
        repair: Optional[str] = None,
        current_code: Optional[str] = None,
    ) -> str:
        """Compose the user message and call Ollama."""
        ir_compact = json.dumps(ir, indent=2)
        layout_str = epdf[["event", "x", "y", "direction"]].to_string(index=False) if epdf is not None else "N/A"

        if current_code and repair:
            user_message = f"""The previous simulation code failed with an error. Please fix the error.

## Currently Failing Code
```python
{current_code}
```

## Error & Self-Healing Instructions
{repair}

## System Specification IR
```json
{ir_compact}
```

## Event Position Layout
```
{layout_str}
```

CRITICAL RULES:
1. NEVER use `env.until`. SimPy Environment has no attribute `until`. The simulation stops automatically at `env.run(until=...)`.
2. NEVER attach custom attributes to `simpy.Resource`.
3. For multi-stage/tandem systems, pass all needed resources into the entity process and yield through each stage in order before logging departure.
4. Return the COMPLETE, corrected Python script inside a ```python ``` code block.
Make sure all imports are present, event_log is defined at module level, and events match the layout.
"""
        else:
            user_message = f"""Generate a complete, executable SimPy simulation for this system.

## Simulation IR
```json
{ir_compact}
```

## Event Position Layout (use these exact event names for queues and services)
```
{layout_str}
```

CRITICAL RULES:
1. NEVER use `env.until`. SimPy Environment has no attribute `until`. The simulation stops automatically at `env.run(until=...)`.
2. NEVER attach custom attributes to `simpy.Resource`.
3. For multi-stage/tandem systems, pass all needed resources into the entity process and route through each stage in sequence:
   Stage 1 queue -> Stage 1 service -> Stage 2 queue -> Stage 2 service -> Departure.
4. Output the complete, runnable Python code inside a ```python ``` code block.
Make sure `run_simulation()` is called and `event_log = pd.DataFrame(event_log_rows)` is defined at module level.
"""

        return self.llm.chat(
            system_prompt=self._system_prompt,
            user_message=user_message,
            temperature=self.temperature,
        )
