"""
Agent 4: Sandboxed Verifier & Self-Healing Agent
Responsibility: Execute code, validate output, generate repair instructions via Ollama.

Uses qwen2.5:7b for structured error analysis when code fails.
Verification logic (AST check, exec) runs locally without LLM.
"""

from __future__ import annotations

import ast
import io
import traceback
from contextlib import redirect_stdout
from typing import Any, Dict, Optional

import pandas as pd

from src.engine.prompt_loader import PromptLoader
from src.engine.llm_client import get_llm_client


class VerifierAgent:
    """
    Executes the generated SimPy simulation, validates the event log schema,
    and produces self-healing repair instructions via Ollama on failure.

    Verification (AST + exec) is always local — no LLM needed.
    LLM is only used to ANALYZE the error and generate repair hints for Agent 3.
    """

    REQUIRED_LOG_COLUMNS = {"entity_id", "event_type", "event", "time", "resource_id"}

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.llm    = get_llm_client(config)
        self.temperature = (
            config.get("ollama", {}).get("temperatures", {}).get("verifier", 0.1)
        )
        self.test_duration = config.get("pipeline", {}).get("test_duration", 20.0)
        self.prompt_loader  = PromptLoader()
        self._repair_prompt = self.prompt_loader.load("debugger_feedback")

    # ── Public API ─────────────────────────────────────────────────────────────

    def run(
        self,
        code: str,
        event_position_df: pd.DataFrame,
        simulation_ir: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Execute code and validate the resulting event log.

        Returns: {"success": bool, "event_log_df": df|None, "n_events": int,
                  "stdout": str, "error": str|None}
        """
        # Step 1: AST syntax check (no LLM needed)
        ok, syntax_err = self._check_syntax(code)
        if not ok:
            error_msg = f"AST SyntaxError: {syntax_err}"
            repair = self.generate_repair_instructions(code, error_msg)
            return self._failure(error_msg, repair=repair)

        # Step 2: Execute in local namespace with __name__ == '__main__'
        exec_result = self._safe_exec(code, simulation_ir)
        if not exec_result["success"]:
            error_msg = exec_result["error"]
            repair = self.generate_repair_instructions(code, error_msg)
            return self._failure(error_msg, stdout=exec_result.get("stdout", ""), repair=repair)

        # Step 3: Validate event log schema
        event_log = exec_result.get("event_log")
        if event_log is None or not isinstance(event_log, pd.DataFrame):
            error_msg = "Simulation produced no `event_log` DataFrame variable."
            repair = self.generate_repair_instructions(code, error_msg)
            return self._failure(error_msg, repair=repair)

        missing_cols = self.REQUIRED_LOG_COLUMNS - set(event_log.columns)
        if missing_cols:
            error_msg = f"Event log missing columns: {missing_cols}. Found: {list(event_log.columns)}"
            repair = self.generate_repair_instructions(code, error_msg)
            return self._failure(error_msg, repair=repair)

        # Step 4: Validate event names against spatial layout
        # Note: 'arrival' and 'departure' are lifecycle events and do not need to be in event_position_df
        if event_position_df is not None and not event_position_df.empty:
            valid_events = set(event_position_df["event"].tolist())
            stage_events = event_log[~event_log["event_type"].isin(["arrival", "departure"])]
            if not stage_events.empty:
                logged_stage_events = set(stage_events["event"].unique())
                unknown = logged_stage_events - valid_events
                if unknown:
                    error_msg = (
                        f"Event log contains unregistered event names: {unknown}.\n"
                        f"Valid events from layout: {valid_events}"
                    )
                    repair = self.generate_repair_instructions(code, error_msg)
                    return self._failure(error_msg, repair=repair)

        return {
            "success": True,
            "event_log_df": event_log,
            "n_events": len(event_log),
            "stdout": exec_result.get("stdout", ""),
            "error": None,
            "repair": None,
        }

    def generate_repair_instructions(self, code: str, error: str) -> str:
        """
        Use Ollama to analyze the error and produce targeted repair instructions
        that Agent 3 will use in the next attempt.
        """
        if not self.llm.is_available():
            return self._heuristic_repair(error)

        code_snippet = "\n".join(code.splitlines()[:80])
        user_message = f"""A SimPy simulation script failed with the following error:

## Error Traceback
```
{error}
```

## Failing Code (first 80 lines)
```python
{code_snippet}
```

Analyze the error and respond ONLY with a JSON object:
{{
  "error_category": "<MISSING_YIELD|RESOURCE_KEY_MISMATCH|EVENT_NAME_MISMATCH|SIMPY_DEADLOCK|IMPORT_ERROR|TYPE_ERROR|DISTRIBUTION_ERROR|SCHEMA_VIOLATION|RUNTIME_EXCEPTION>",
  "root_cause": "<one sentence>",
  "affected_lines": [<line numbers>],
  "repair_instructions": "<precise fix description>",
  "confidence": <0.0 to 1.0>
}}"""

        try:
            raw = self.llm.chat(
                system_prompt=self._repair_prompt,
                user_message=user_message,
                temperature=self.temperature,
            )
            repair_data = self.llm.extract_json(raw)
            return (
                f"[{repair_data.get('error_category', 'UNKNOWN')}] "
                f"{repair_data.get('root_cause', '')}\n\n"
                f"Fix: {repair_data.get('repair_instructions', '')}"
            )
        except Exception:
            return self._heuristic_repair(error)

    # ── Private Methods ────────────────────────────────────────────────────────

    def _check_syntax(self, code: str):
        try:
            ast.parse(code)
            return True, None
        except SyntaxError as e:
            return False, str(e)

    def _safe_exec(self, code: str, ir: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute code in local namespace with stdout capture.
        Sets __name__ to '__main__' so standard entry points execute.
        Inspects functions (e.g. main/run_simulation) and logs if not top-level.
        """
        namespace: dict = {
            "__builtins__": __builtins__,
            "__name__": "__main__",
        }
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                exec(compile(code, "<generated>", "exec"), namespace)

            # 1. Direct variable check
            for var in ["event_log", "df_event_log", "results", "log_df", "activity_log"]:
                if var in namespace and isinstance(namespace[var], pd.DataFrame):
                    return {"success": True, "event_log": namespace[var], "stdout": buf.getvalue()}

            # 2. Check if a callable function exists (main, run_simulation, run) and call it
            for func_name in ["main", "run_simulation", "run", "simulate"]:
                if func_name in namespace and callable(namespace[func_name]):
                    try:
                        with redirect_stdout(buf):
                            res = namespace[func_name]()
                        if isinstance(res, pd.DataFrame):
                            return {"success": True, "event_log": res, "stdout": buf.getvalue()}
                        for var in ["event_log", "df_event_log", "results", "log_df", "activity_log"]:
                            if var in namespace and isinstance(namespace[var], pd.DataFrame):
                                return {"success": True, "event_log": namespace[var], "stdout": buf.getvalue()}
                    except Exception as func_err:
                        return {"success": False, "error": f"Error running {func_name}(): {func_err}", "stdout": buf.getvalue()}

            return {"success": False, "error": "No event_log DataFrame found in simulation output.", "stdout": buf.getvalue()}
        except Exception:
            return {"success": False, "error": traceback.format_exc(), "stdout": buf.getvalue()}

    def _heuristic_repair(self, error: str) -> str:
        """Rule-based repair hint when Ollama is offline."""
        error_lower = error.lower()
        if "yield" in error_lower and "timeout" in error_lower:
            return "[MISSING_YIELD] Add 'yield' before env.timeout() and resource.request() calls."
        if "syntaxerror" in error_lower:
            return "[SYNTAX_ERROR] Check for missing colons, unmatched brackets, or incorrect indentation."
        if "nameerror" in error_lower:
            return "[NAME_ERROR] A variable is used before being defined. Check resource variable names."
        if "keyerror" in error_lower:
            return "[KEY_ERROR] A dictionary key doesn't exist. Verify event names match event_position_df exactly."
        if "missing columns" in error_lower or "schema" in error_lower:
            return "[SCHEMA_VIOLATION] Ensure event_log has columns: entity_id, event_type, event, time, resource_id."
        return f"[RUNTIME_ERROR] Fix the following error: {error[:200]}"

    def _failure(self, error: str, stdout: str = "", repair: str = "") -> Dict[str, Any]:
        return {
            "success": False,
            "event_log_df": None,
            "n_events": 0,
            "stdout": stdout,
            "error": error,
            "repair": repair,
        }
