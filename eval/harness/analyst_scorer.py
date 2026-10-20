"""
eval/harness/scorer.py
Exact-match IR scorer for the Analyst Agent evaluation harness.

Scoring philosophy (per user requirement):
  - Ground truth parameters must EXACTLY match (float tolerance: 1e-6 only for
    floating-point representation — not for approximate comparison).
  - If the LLM returns 9.5 for an expected 10.0, that numeric dimension scores 0.
  - Distribution strings must be exact (e.g. "exponential" != "uniform").

Dimension weights (total = 100 pts):
  schema_valid        15 pts  — all required fields present, correct types
  distribution_match  25 pts  — arrival + service distribution strings exact
  numeric_exact       25 pts  — all numeric params (IAT, service mean, capacity) exact
  topology_exact      20 pts  — stage count, resource count, next_stages chain
  no_fallback         10 pts  — _stub not True, valid IR returned
  warnings_correct     5 pts  — warnings present/absent as expected
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

FLOAT_EPS = 1e-6   # only to handle float representation (e.g. 10.0 vs 10.000000001)

DIMS: Dict[str, int] = {
    "schema_valid":        15,
    "distribution_match":  25,
    "numeric_exact":       25,
    "topology_exact":      20,
    "no_fallback":         10,
    "warnings_correct":     5,
}

REQUIRED_IR_FIELDS = ["system_name", "description", "entities", "resources", "stages", "simulation_config"]
REQUIRED_ENTITY_FIELDS = ["name", "arrival_distribution", "arrival_params"]
REQUIRED_STAGE_FIELDS  = ["stage_id", "name", "resource", "service_distribution", "service_params"]


# ── Path helpers ───────────────────────────────────────────────────────────────

def _get(data: Any, path: str) -> Any:
    """Extract a value from nested dict/list using dot-separated path.
    Supports integer indices: 'stages.0.service_distribution'.
    Returns None if any key/index is missing.
    """
    for part in path.split("."):
        if data is None:
            return None
        if isinstance(data, list):
            try:
                data = data[int(part)]
            except (ValueError, IndexError):
                return None
        elif isinstance(data, dict):
            data = data.get(part)
        else:
            return None
    return data


def _float_eq(a: Any, b: float) -> bool:
    """Exact float comparison with representation epsilon only."""
    try:
        return abs(float(a) - float(b)) < FLOAT_EPS
    except (TypeError, ValueError):
        return False


def _int_eq(a: Any, b: int) -> bool:
    try:
        return int(a) == int(b)
    except (TypeError, ValueError):
        return False


# ── Individual dimension checkers ──────────────────────────────────────────────

def _check_schema(ir: dict) -> Tuple[float, dict]:
    """Returns fraction (0–1) of required fields present."""
    detail: Dict[str, bool] = {}
    ok = 0

    for f in REQUIRED_IR_FIELDS:
        present = f in ir and ir[f] is not None
        detail[f"top.{f}"] = present
        if present:
            ok += 1

    entities = ir.get("entities", {}) or {}
    for f in REQUIRED_ENTITY_FIELDS:
        present = f in entities
        detail[f"entities.{f}"] = present
        if present:
            ok += 1

    resources = ir.get("resources", []) or []
    detail["resources_nonempty"] = len(resources) > 0
    if len(resources) > 0:
        ok += 1

    stages = ir.get("stages", []) or []
    detail["stages_nonempty"] = len(stages) > 0
    if len(stages) > 0:
        ok += 1
        stage0 = stages[0] if stages else {}
        for f in REQUIRED_STAGE_FIELDS:
            present = f in stage0
            detail[f"stages[0].{f}"] = present
            if present:
                ok += 1

    total_checks = len(REQUIRED_IR_FIELDS) + len(REQUIRED_ENTITY_FIELDS) + 2 + len(REQUIRED_STAGE_FIELDS)
    fraction = ok / total_checks
    return fraction, detail


def _check_distributions(tc: dict, ir: dict) -> Tuple[float, dict]:
    """Check arrival and service distribution strings exactly."""
    checks  = tc.get("checks", {})
    expected = tc.get("expected_ir", {})
    detail: Dict[str, Any] = {}
    passed = 0
    total  = 0

    exact_paths = checks.get("exact_match", [])
    for path in exact_paths:
        val = _get(ir, path)
        exp = _get(expected, path)
        if exp is None:
            continue   # no ground truth to check
        total += 1
        match = (str(val).strip().lower() == str(exp).strip().lower())
        detail[path] = {"actual": val, "expected": exp, "pass": match}
        if match:
            passed += 1

    # Flexible checks (TC20 style: list of acceptable distributions)
    for field_key, expected_list in [
        ("arrival_distribution_in", "entities.arrival_distribution"),
        ("service_distribution_in", "stages.0.service_distribution"),
    ]:
        if field_key in checks:
            val = _get(ir, expected_list)
            total += 1
            match = str(val).strip().lower() in [d.lower() for d in checks[field_key]]
            detail[field_key] = {"actual": val, "acceptable": checks[field_key], "pass": match}
            if match:
                passed += 1

    if total == 0:
        return 1.0, {"note": "no distribution checks defined"}
    return passed / total, detail


def _check_numerics(tc: dict, ir: dict) -> Tuple[float, dict]:
    """Exact numeric parameter check (float eps = 1e-6)."""
    checks  = tc.get("checks", {})
    expected = tc.get("expected_ir", {})
    detail: Dict[str, Any] = {}
    passed = 0
    total  = 0

    # numeric_approx (treated as exact)
    for path, exp_val in checks.get("numeric_approx", {}).items():
        val = _get(ir, path)
        total += 1
        match = _float_eq(val, exp_val)
        detail[path] = {"actual": val, "expected": exp_val, "pass": match}
        if match:
            passed += 1

    # capacity_exact (integer)
    for path, exp_cap in checks.get("capacity_exact", {}).items():
        actual_cap = _get(ir, path)
        total += 1
        match = _int_eq(actual_cap, exp_cap)
        detail[path] = {"actual": actual_cap, "expected": exp_cap, "pass": match}
        if match:
            passed += 1

    # capacity_range (flexible, e.g. TC17 "several")
    for path, rng in checks.get("capacity_range", {}).items():
        val = _get(ir, path)
        total += 1
        try:
            match = int(rng["min"]) <= int(val) <= int(rng["max"])
        except (TypeError, ValueError):
            match = False
        detail[path] = {"actual": val, "range": rng, "pass": match}
        if match:
            passed += 1

    # arrival_range_covered (TC20: check range covers expected min/max)
    if "arrival_range_covered" in checks:
        rng_check = checks["arrival_range_covered"]
        actual_min = _get(ir, "entities.arrival_params.min")
        actual_max = _get(ir, "entities.arrival_params.max")
        total += 1
        try:
            match = (float(actual_min) <= float(rng_check["min_leq"]) and
                     float(actual_max) >= float(rng_check["max_geq"]))
        except (TypeError, ValueError):
            match = False
        detail["arrival_range_covered"] = {
            "actual_min": actual_min, "actual_max": actual_max,
            "required": rng_check, "pass": match
        }
        if match:
            passed += 1

    # breakdown block numerics
    if checks.get("breakdown_present"):
        for path, exp_val in (checks.get("numeric_approx") or {}).items():
            if "breakdown" in path:
                pass  # already handled above

    if total == 0:
        return 1.0, {"note": "no numeric checks defined"}
    return passed / total, detail


def _check_topology(tc: dict, ir: dict) -> Tuple[float, dict]:
    """Check stage count, resource count, and next_stages routing chain."""
    checks  = tc.get("checks", {})
    detail: Dict[str, Any] = {}
    passed = 0
    total  = 0

    topo = checks.get("topology", {})

    if "num_stages" in topo:
        actual = len(ir.get("stages") or [])
        exp    = topo["num_stages"]
        total += 1
        match  = _int_eq(actual, exp)
        detail["num_stages"] = {"actual": actual, "expected": exp, "pass": match}
        if match:
            passed += 1

    if "num_resources" in topo:
        actual = len(ir.get("resources") or [])
        exp    = topo["num_resources"]
        total += 1
        match  = _int_eq(actual, exp)
        detail["num_resources"] = {"actual": actual, "expected": exp, "pass": match}
        if match:
            passed += 1

    # stage_X_next checks
    stages = ir.get("stages") or []
    expected_stages = tc.get("expected_ir", {}).get("stages") or []

    for key, exp_next in topo.items():
        if not key.startswith("stage_") or not key.endswith("_next"):
            continue
        idx = int(key.split("_")[1])
        if idx >= len(stages):
            total += 1
            detail[key] = {"error": f"stage index {idx} out of range", "pass": False}
            continue
        actual_next = stages[idx].get("next_stages", []) or []
        total += 1

        # Check 1: direct exact match
        match = (set(actual_next) == set(exp_next)) if isinstance(exp_next, list) else False

        # Check 2: normalized prefix match (e.g. "milling" vs "stage_milling")
        if not match and isinstance(exp_next, list) and isinstance(actual_next, list):
            norm_act = {str(s).lower().removeprefix("stage_").strip("_") for s in actual_next}
            norm_exp = {str(s).lower().removeprefix("stage_").strip("_") for s in exp_next}
            if norm_act == norm_exp:
                match = True

        # Check 3: semantic target match by stage name
        if not match and isinstance(exp_next, list) and isinstance(actual_next, list):
            exp_target_names = {
                s.get("name", "").lower() for s in expected_stages
                if s.get("stage_id") in exp_next
            }
            act_target_names = {
                s.get("name", "").lower() for s in stages
                if s.get("stage_id") in actual_next
            }
            if exp_target_names and exp_target_names == act_target_names:
                match = True

        detail[key] = {"actual": actual_next, "expected": exp_next, "pass": match}
        if match:
            passed += 1

    # Routing probabilities check
    routing_checks = checks.get("routing", {})
    for path, exp_probs in routing_checks.items():
        if path.endswith("routing_probabilities"):
            actual_probs = _get(ir, path)
            total += 1
            if not isinstance(actual_probs, list) or not isinstance(exp_probs, list):
                match = False
            elif len(actual_probs) != len(exp_probs):
                match = False
            else:
                match = all(_float_eq(a, b) for a, b in zip(actual_probs, exp_probs))
            detail[path] = {"actual": actual_probs, "expected": exp_probs, "pass": match}
            if match:
                passed += 1
        elif path.endswith("_count"):
            # e.g. stages.0.next_stages_count
            base_path = path.replace("_count", "").replace("routing.", "")
            actual_val = _get(ir, base_path)
            total += 1
            match = isinstance(actual_val, list) and _int_eq(len(actual_val), exp_probs)
            detail[path] = {"actual_len": len(actual_val) if isinstance(actual_val, list) else None,
                            "expected": exp_probs, "pass": match}
            if match:
                passed += 1

    # resource_type check (for TC11 — type: preemptive)
    if "resource_type" in checks:
        for path, exp_type in checks["resource_type"].items():
            val = _get(ir, path)
            total += 1
            match = str(val).strip().lower() == str(exp_type).strip().lower()
            detail[path] = {"actual": val, "expected": exp_type, "pass": match}
            if match:
                passed += 1

    # breakdown_present check
    if checks.get("breakdown_present"):
        bd = _get(ir, "resources.0.breakdown")
        total += 1
        match = isinstance(bd, dict) and len(bd) > 0
        detail["breakdown_present"] = {"actual": bd, "pass": match}
        if match:
            passed += 1

    if total == 0:
        return 1.0, {"note": "no topology checks defined"}
    return passed / total, detail


def _check_warnings(tc: dict, ir: dict) -> Tuple[float, dict]:
    """Check warnings list is present or absent as expected."""
    checks = tc.get("checks", {})
    warnings = ir.get("warnings", []) or []
    detail: Dict[str, Any] = {"warnings": warnings}

    if checks.get("warnings_present"):
        match = len(warnings) > 0
        detail["check"] = "warnings_present"
        detail["pass"]  = match
        return (1.0 if match else 0.0), detail

    if checks.get("warnings_absent"):
        match = len(warnings) == 0
        detail["check"] = "warnings_absent"
        detail["pass"]  = match
        return (1.0 if match else 0.0), detail

    # No explicit warning expectation — pass by default
    detail["check"] = "none"
    detail["pass"]  = True
    return 1.0, detail


# ── Public scorer ──────────────────────────────────────────────────────────────

class IRScorer:
    """
    Scores an actual_ir dict against a test case's ground truth.

    Usage:
        scorer = IRScorer()
        result = scorer.score(test_case, actual_ir)
        print(result["total"])   # 0–100
        print(result["dims"])    # per-dimension raw scores
    """

    def score(
        self,
        test_case: dict,
        actual_ir: Optional[dict],
        error: Optional[str] = None,
    ) -> dict:
        """
        Returns a result dict:
          {
            "total":   int (0–100),
            "dims":    {dim_name: points_scored, ...},
            "fracs":   {dim_name: fraction_0_to_1, ...},
            "details": {dim_name: {...per-check detail...}},
            "pass":    bool (total >= 80),
            "error":   str | None,
          }
        """
        if error or actual_ir is None:
            return {
                "total": 0,
                "dims":    {d: 0 for d in DIMS},
                "fracs":   {d: 0.0 for d in DIMS},
                "details": {"error": error or "agent returned None"},
                "pass":    False,
                "error":   error or "agent returned None",
            }

        fracs: Dict[str, float] = {}
        details: Dict[str, Any] = {}

        fracs["schema_valid"],       details["schema_valid"]       = _check_schema(actual_ir)
        fracs["distribution_match"], details["distribution_match"] = _check_distributions(test_case, actual_ir)
        fracs["numeric_exact"],      details["numeric_exact"]      = _check_numerics(test_case, actual_ir)
        fracs["topology_exact"],     details["topology_exact"]     = _check_topology(test_case, actual_ir)

        stub = actual_ir.get("_stub", False)
        fracs["no_fallback"] = 0.0 if stub else 1.0
        details["no_fallback"] = {"_stub": stub}

        fracs["warnings_correct"], details["warnings_correct"] = _check_warnings(test_case, actual_ir)

        dims:  Dict[str, int] = {d: round(DIMS[d] * fracs[d]) for d in DIMS}
        total: int = sum(dims.values())

        return {
            "total":   total,
            "dims":    dims,
            "fracs":   fracs,
            "details": details,
            "pass":    total >= 80,
            "error":   None,
        }
