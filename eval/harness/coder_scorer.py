"""
eval/harness/coder_scorer.py
Execution-based scorer for the Coder Agent evaluation harness.

Scoring philosophy:
  Generated SimPy code is non-deterministic in form -- many valid programs model
  the same system. Correctness is assessed by:
    1. Syntax validity (ast.parse)
    2. Subprocess execution (30s timeout, isolated)
    3. Inspecting the resulting event_log DataFrame for schema and content

Dimension weights (total = 100 pts):
  syntax_valid         10 pts  -- ast.parse() succeeds
  runs_without_error   20 pts  -- subprocess completes without exception / timeout
  event_log_schema     20 pts  -- event_log DataFrame with all 5 required columns
  event_coverage       30 pts  -- required event names and types present
  statistical_sanity   20 pts  -- valid entity count, timestamps, event order

Pass threshold: >= 75 / 100
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import textwrap
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PASS_THRESHOLD = 75

DIMS: Dict[str, int] = {
    "syntax_valid":        10,
    "runs_without_error":  20,
    "event_log_schema":    20,
    "event_coverage":      30,
    "statistical_sanity":  20,
}

REQUIRED_LOG_COLUMNS = {"entity_id", "event_type", "event", "time", "resource_id"}
VALID_EVENT_TYPES    = {"arrival", "queue", "resource_use_start", "resource_use_end", "departure"}

# Subprocess shim appended to generated code to capture event_log as JSON
_SHIM = textwrap.dedent("""

# -- eval shim (appended by coder_scorer) ----------------------------------
import sys as _sys, json as _json
try:
    _out = event_log.to_json(orient='records', date_format='iso')
    print('__EVENT_LOG_JSON__' + _out + '__END_EVENT_LOG__')
except Exception as _e:
    print('__EVENT_LOG_ERROR__' + str(_e), file=_sys.stderr)
""")


# -- helpers ---------------------------------------------------------------

def _check_syntax(code: str) -> Tuple[bool, Optional[str]]:
    """Try to parse code with ast. Returns (ok, error_msg)."""
    try:
        ast.parse(code)
        return True, None
    except SyntaxError as e:
        return False, f"{type(e).__name__}: {e}"


def _get_python_exe() -> str:
    venv_py = Path(__file__).resolve().parents[2] / ".venv" / "bin" / "python"
    if venv_py.exists():
        return str(venv_py)
    return sys.executable


def _run_code(code: str, timeout: int = 30) -> Dict[str, Any]:
    """
    Execute code in a subprocess. Returns:
      {"success": bool, "event_log": list|None, "stdout": str, "stderr": str, "error": str|None}
    """
    augmented = code + _SHIM

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py",
                                     delete=False, encoding="utf-8") as f:
        f.write(augmented)
        tmp_path = f.name

    try:
        py_exe = _get_python_exe()
        result = subprocess.run(
            [py_exe, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        stdout = result.stdout
        stderr = result.stderr

        # Extract event_log JSON from marker
        event_log = None
        if "__EVENT_LOG_JSON__" in stdout:
            start = stdout.index("__EVENT_LOG_JSON__") + len("__EVENT_LOG_JSON__")
            end   = stdout.index("__END_EVENT_LOG__", start)
            json_str = stdout[start:end]
            try:
                event_log = json.loads(json_str)
            except json.JSONDecodeError as e:
                return {
                    "success": False, "event_log": None,
                    "stdout": stdout, "stderr": stderr,
                    "error": f"event_log JSON parse error: {e}"
                }

        if result.returncode != 0 and event_log is None:
            return {
                "success": False, "event_log": None,
                "stdout": stdout, "stderr": stderr,
                "error": f"Exit code {result.returncode}: {stderr[:500]}"
            }

        return {"success": True, "event_log": event_log,
                "stdout": stdout, "stderr": stderr, "error": None}

    except subprocess.TimeoutExpired:
        return {
            "success": False, "event_log": None,
            "stdout": "", "stderr": "",
            "error": f"Subprocess timed out after {timeout}s"
        }
    except Exception as e:
        return {
            "success": False, "event_log": None,
            "stdout": "", "stderr": "",
            "error": str(e)
        }
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _compute_service_durations(event_log: List[dict], stage_event: str) -> List[float]:
    """
    From event_log rows, compute per-entity service durations at a given stage.
    Matches resource_use_start / resource_use_end pairs by entity_id.
    """
    starts: Dict[Any, float] = {}
    durations: List[float] = []
    for row in event_log:
        if row.get("event") == stage_event:
            eid = row.get("entity_id")
            if row.get("event_type") == "resource_use_start":
                starts[eid] = float(row["time"])
            elif row.get("event_type") == "resource_use_end":
                if eid in starts:
                    durations.append(float(row["time"]) - starts.pop(eid))
    return durations


# -- Dimension checkers ----------------------------------------------------

def _score_syntax(code: str) -> Tuple[int, dict]:
    ok, err = _check_syntax(code)
    return (DIMS["syntax_valid"] if ok else 0), {"ok": ok, "error": err}


def _score_runs(exec_result: Dict[str, Any]) -> Tuple[int, dict]:
    ok = exec_result["success"]
    return (DIMS["runs_without_error"] if ok else 0), {
        "ok": ok, "error": exec_result.get("error"),
        "stderr_preview": (exec_result.get("stderr") or "")[:300],
    }


def _score_schema(event_log: Optional[List[dict]]) -> Tuple[int, dict]:
    if event_log is None:
        return 0, {"ok": False, "reason": "event_log is None"}
    if not isinstance(event_log, list):
        return 0, {"ok": False, "reason": "event_log is not a list"}
    if len(event_log) == 0:
        # Empty DataFrame is still valid -- schema cannot be checked, give partial credit
        return DIMS["event_log_schema"] // 2, {
            "ok": "partial", "reason": "event_log is empty (short simulation)"
        }
    cols = set(event_log[0].keys()) if event_log else set()
    missing = REQUIRED_LOG_COLUMNS - cols
    if missing:
        return 0, {"ok": False, "missing_columns": list(missing), "found": list(cols)}
    return DIMS["event_log_schema"], {"ok": True, "row_count": len(event_log)}


def _score_coverage(
    event_log: Optional[List[dict]],
    tc: dict,
    is_stub: bool,
) -> Tuple[int, dict]:
    if is_stub:
        return 0, {"ok": False, "reason": "stub -- coverage not scored"}

    checks = tc.get("checks", {})
    # Test explicitly says coverage not required
    if not checks.get("event_coverage", True):
        return DIMS["event_coverage"], {"ok": "skipped", "reason": "event_coverage=False in test spec"}

    if event_log is None or len(event_log) == 0:
        return 0, {"ok": False, "reason": "event_log empty"}

    expected   = tc.get("expected_events", {})
    req_names  = expected.get("required_event_names", [])
    req_types  = expected.get("required_event_types", [])
    branch_chk = expected.get("branching_check", {})

    actual_names = {r["event"] for r in event_log if "event" in r}
    actual_types = {r["event_type"] for r in event_log if "event_type" in r}

    details = {}
    score_frac = 1.0

    # Check required event names (fuzzy substring match allowed)
    missing_names = []
    for name in req_names:
        if name not in actual_names:
            if not any(name.lower() in n.lower() or n.lower() in name.lower()
                       for n in actual_names):
                missing_names.append(name)
    if missing_names:
        fraction_missing = len(missing_names) / max(len(req_names), 1)
        score_frac -= fraction_missing * 0.6
        details["missing_event_names"] = missing_names

    # Check required event types
    missing_types = [t for t in req_types if t not in actual_types]
    if missing_types:
        fraction_missing = len(missing_types) / max(len(req_types), 1)
        score_frac -= fraction_missing * 0.4
        details["missing_event_types"] = missing_types

    # Branching check (for split/rework scenarios)
    if branch_chk:
        downstream = branch_chk.get("downstream_queue_events", [])
        found_downstream = [
            q for q in downstream
            if any(q.lower() in n.lower() or n.lower() in q.lower() for n in actual_names)
        ]
        if not found_downstream:
            score_frac -= 0.3
            details["branching_check"] = {"expected_one_of": downstream, "found": list(actual_names)}

    score_frac = max(0.0, score_frac)
    pts = round(DIMS["event_coverage"] * score_frac)
    details["ok"] = pts == DIMS["event_coverage"]
    details["score_fraction"] = round(score_frac, 2)
    return pts, details


def _score_sanity(
    event_log: Optional[List[dict]],
    tc: dict,
    is_stub: bool,
) -> Tuple[int, dict]:
    if is_stub:
        return 0, {"ok": False, "reason": "stub -- sanity not scored"}

    checks = tc.get("checks", {})
    if not checks.get("statistical_sanity", True):
        return DIMS["statistical_sanity"], {"ok": "skipped", "reason": "statistical_sanity=False in test spec"}

    if event_log is None:
        return 0, {"ok": False, "reason": "no event_log"}

    if len(event_log) == 0:
        return DIMS["statistical_sanity"] // 2, {"ok": "partial", "reason": "empty event_log (short simulation)"}

    details = {}
    score_frac = 1.0

    # Check min_entities
    min_ents   = tc.get("expected_events", {}).get("min_entities", 1)
    entity_ids = {r.get("entity_id") for r in event_log} - {None}
    if len(entity_ids) < min_ents:
        score_frac -= 0.3
        details["entity_count"] = {"expected_min": min_ents, "found": len(entity_ids)}

    # Check timestamps non-negative
    times = [r.get("time") for r in event_log if r.get("time") is not None]
    negative_times = [t for t in times if t < 0]
    if negative_times:
        score_frac -= 0.4
        details["negative_timestamps"] = len(negative_times)

    # Check that each entity's timestamps are monotone (non-decreasing)
    per_entity: Dict[Any, List[float]] = defaultdict(list)
    for r in event_log:
        eid = r.get("entity_id")
        t   = r.get("time")
        if eid is not None and t is not None:
            per_entity[eid].append(float(t))
    bad_monotone = 0
    for eid, ts in per_entity.items():
        for i in range(1, len(ts)):
            if ts[i] < ts[i-1] - 1e-9:
                bad_monotone += 1
                break
    if bad_monotone > 0:
        score_frac -= 0.2
        details["non_monotone_entities"] = bad_monotone

    # Service distribution mean check (optional, +/- tolerance%)
    svc_chk = tc.get("expected_events", {}).get("service_distribution_check")
    if svc_chk and len(event_log) > 0:
        stage_evt     = svc_chk.get("stage_event", "")
        expected_mean = svc_chk.get("expected_mean", 0)
        tolerance_pct = svc_chk.get("tolerance_pct", 30)
        durations     = _compute_service_durations(event_log, stage_evt)

        if len(durations) >= 3 and expected_mean > 0:
            observed_mean = sum(durations) / len(durations)
            pct_error     = abs(observed_mean - expected_mean) / expected_mean * 100
            within_tol    = pct_error <= tolerance_pct
            details["service_mean_check"] = {
                "expected": expected_mean,
                "observed": round(observed_mean, 3),
                "pct_error": round(pct_error, 1),
                "tolerance_pct": tolerance_pct,
                "pass": within_tol,
            }
            if not within_tol:
                score_frac -= 0.2

        # Uniform bounds check
        distribution = svc_chk.get("distribution", "")
        if distribution == "uniform" and len(durations) >= 3:
            u_min = svc_chk.get("uniform_min")
            u_max = svc_chk.get("uniform_max")
            if u_min is not None and u_max is not None:
                out_of_bounds = [d for d in durations if d < u_min - 0.01 or d > u_max + 0.01]
                if len(out_of_bounds) > len(durations) * 0.05:
                    score_frac -= 0.1
                    details["uniform_bounds_check"] = {
                        "expected_range": [u_min, u_max],
                        "violations": len(out_of_bounds),
                        "pass": False,
                    }

    score_frac = max(0.0, score_frac)
    pts = round(DIMS["statistical_sanity"] * score_frac)
    details["ok"] = pts >= DIMS["statistical_sanity"] * 0.8
    return pts, details


# -- Main scorer -----------------------------------------------------------

class CoderScorer:
    """
    Scores a CoderAgent output against a coder test case.

    Usage:
        scorer = CoderScorer()
        result = scorer.score(test_case, code_output)
    """

    def score(
        self,
        tc: dict,
        code_output: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Score generated code against a test case.

        Args:
            tc:          The test case dict (loaded from eval/test_cases/coder/...)
            code_output: The dict returned by CoderAgent.run():
                         {"code": str, "filename": str, "_stub": bool (optional)}

        Returns:
            {
                "total_score": int,
                "pass": bool,
                "dim_scores": {dim: pts},
                "score_details": {dim: detail_dict},
                "event_log_preview": list[dict] (first 10 rows),
                "exec_stdout": str,
                "is_stub": bool,
            }
        """
        code    = code_output.get("code", "")
        is_stub = bool(code_output.get("_stub", False))

        # If test explicitly forces stub injection
        if tc.get("stub_inject", False):
            is_stub = True

        dim_scores  = {}
        details     = {}
        event_log   = None
        exec_result = {"success": False, "event_log": None, "stdout": "", "stderr": "", "error": "not run"}

        # -- D1: Syntax -------------------------------------------------------
        pts, det = _score_syntax(code)
        dim_scores["syntax_valid"] = pts
        details["syntax_valid"]    = det
        syntax_ok = det["ok"]

        # -- D2+: Execute if syntax valid -------------------------------------
        if syntax_ok:
            exec_result = _run_code(code)
            event_log   = exec_result.get("event_log")

        # -- D2: Runs without error ------------------------------------------
        checks = tc.get("checks", {})
        if is_stub and not checks.get("runs_without_error", True):
            dim_scores["runs_without_error"] = 0
            details["runs_without_error"]    = {"ok": False, "reason": "stub -- no_stub check failed"}
        else:
            pts, det = _score_runs(exec_result)
            dim_scores["runs_without_error"] = pts
            details["runs_without_error"]    = det

        # -- D3: Event log schema --------------------------------------------
        if is_stub and not checks.get("event_log_schema", True):
            dim_scores["event_log_schema"] = 0
            details["event_log_schema"]    = {"ok": False, "reason": "stub"}
        else:
            pts, det = _score_schema(event_log)
            dim_scores["event_log_schema"] = pts
            details["event_log_schema"]    = det

        # -- D4: Event coverage ----------------------------------------------
        pts, det = _score_coverage(event_log, tc, is_stub)
        dim_scores["event_coverage"] = pts
        details["event_coverage"]    = det

        # -- D5: Statistical sanity ------------------------------------------
        pts, det = _score_sanity(event_log, tc, is_stub)
        dim_scores["statistical_sanity"] = pts
        details["statistical_sanity"]    = det

        total = sum(dim_scores.values())

        return {
            "total_score":       total,
            "pass":              total >= PASS_THRESHOLD,
            "dim_scores":        dim_scores,
            "score_details":     details,
            "event_log_preview": (event_log or [])[:10],
            "exec_stdout":       (exec_result.get("stdout") or "")[:500],
            "is_stub":           is_stub,
        }
