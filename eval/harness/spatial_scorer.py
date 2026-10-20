"""
eval/harness/spatial_scorer.py
Evaluation scorer for Agent 2 (Spatial Architect).

Evaluates both:
  1. Cognitive Layer: TopologyClassifier's TopologyDescriptor JSON (layout_type, lanes, rework, branches)
  2. Physical Layer: Geometric layout in event_position_df (collisions, clearances, monotonicity, canvas bounds)

Dimension weights (total = 100 pts):
  topology_classification     25 pts  -- layout_type, has_rework, n_parallel_branches, lane completeness
  collision_and_clearance     25 pts  -- zero station/queue overlaps, minimum clearances
  flow_direction_and_ordering 20 pts  -- left-to-right flow monotonicity, queue placement upstream
  canvas_boundaries           15 pts  -- all coordinates within [10, 1100] x [10, 300]
  event_position_df_schema    15 pts  -- DataFrame schema, 2 rows/stage, no fallback to mock layout

Pass threshold: >= 75 / 100
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

logger = logging.getLogger(__name__)

PASS_THRESHOLD = 75

DIMS: Dict[str, int] = {
    "topology_classification":     25,
    "collision_and_clearance":     25,
    "flow_direction_and_ordering": 20,
    "canvas_boundaries":           15,
    "event_position_df_schema":    15,
}

REQUIRED_DF_COLUMNS = {"event", "x", "y", "label", "resource", "event_type", "direction"}


# ── Geometry Helpers ─────────────────────────────────────────────────────────

def _bboxes_overlap(
    x1: float, y1: float, w1: float, h1: float,
    x2: float, y2: float, w2: float, h2: float,
) -> bool:
    """Check axis-aligned bounding box overlap."""
    return not (x1 + w1 <= x2 or x2 + w2 <= x1 or y1 + h1 <= y2 or y2 + h2 <= y1)


# ── Dimension Scorers ────────────────────────────────────────────────────────

def _score_topology(
    tc: dict,
    topology_descriptor: Optional[Dict[str, Any]],
    stages: List[Dict],
) -> Tuple[int, dict]:
    """Score TopologyDescriptor: layout_type, has_rework, branches, stage partitioning."""
    if not topology_descriptor or not isinstance(topology_descriptor, dict):
        return 0, {"ok": False, "reason": "No valid topology_descriptor returned"}

    expected = tc.get("expected_topology", {})
    details = {}
    pts = 0

    # 1. layout_type (10 pts)
    act_lt = topology_descriptor.get("layout_type")
    exp_lt = expected.get("layout_type")
    lt_match = (act_lt == exp_lt)
    if lt_match:
        pts += 10
    details["layout_type"] = {"expected": exp_lt, "actual": act_lt, "pass": lt_match}

    # 2. has_rework (5 pts)
    act_rw = bool(topology_descriptor.get("has_rework", False))
    exp_rw = bool(expected.get("has_rework", False))
    rw_match = (act_rw == exp_rw)
    if rw_match:
        pts += 5
    details["has_rework"] = {"expected": exp_rw, "actual": act_rw, "pass": rw_match}

    # 3. n_parallel_branches (5 pts)
    act_br = topology_descriptor.get("n_parallel_branches", 0)
    exp_br = expected.get("n_parallel_branches", 0)
    br_match = (act_br == exp_br)
    if br_match:
        pts += 5
    details["n_parallel_branches"] = {"expected": exp_br, "actual": act_br, "pass": br_match}

    # 4. Lane completeness (5 pts)
    lanes = topology_descriptor.get("lanes", [])
    known_stage_ids = {s["stage_id"] for s in stages}
    all_lane_ids = {sid for lane in lanes if isinstance(lane, dict) for sid in lane.get("stage_ids", [])}
    missing_ids = known_stage_ids - all_lane_ids
    lane_ok = len(missing_ids) == 0 and len(lanes) > 0
    if lane_ok:
        pts += 5
    details["lane_partitioning"] = {
        "missing_stage_ids": list(missing_ids),
        "total_lanes": len(lanes),
        "pass": lane_ok,
    }

    return pts, details


def _score_collision(
    tc: dict,
    df: Optional[pd.DataFrame],
    icon_w: float = 30.0,
    icon_h: float = 30.0,
) -> Tuple[int, dict]:
    """Score collision-free placement and clearances."""
    if df is None or not isinstance(df, pd.DataFrame) or len(df) == 0:
        return 0, {"ok": False, "reason": "event_position_df empty or missing"}

    details = {}
    pts = 25

    service_rows = df[df["event_type"] == "resource_use"].to_dict("records")
    queue_rows   = df[df["event_type"] == "queue"].to_dict("records")

    # 1. Station-to-station collision (10 pts)
    station_overlaps = []
    for i in range(len(service_rows)):
        for j in range(i + 1, len(service_rows)):
            s1 = service_rows[i]
            s2 = service_rows[j]
            if _bboxes_overlap(s1["x"], s1["y"], icon_w, icon_h,
                               s2["x"], s2["y"], icon_w, icon_h):
                station_overlaps.append((s1["event"], s2["event"]))

    if station_overlaps:
        pts -= 10
        details["station_overlaps"] = station_overlaps
    else:
        details["station_overlaps"] = []

    # 2. Queue-to-station overlap (5 pts)
    queue_station_overlaps = []
    for q in queue_rows:
        for s in service_rows:
            # Skip the queue's own service station
            if q["event"].replace("_queue", "") == s["event"].replace("_service", ""):
                continue
            if _bboxes_overlap(q["x"], q["y"], icon_w, icon_h,
                               s["x"], s["y"], icon_w, icon_h):
                queue_station_overlaps.append((q["event"], s["event"]))

    if queue_station_overlaps:
        pts -= 5
        details["queue_station_overlaps"] = queue_station_overlaps
    else:
        details["queue_station_overlaps"] = []

    # 3. Minimum clearance checks (10 pts)
    # Check horizontal clearances among stations that share near-identical y
    clearance_violations = []
    for i in range(len(service_rows)):
        for j in range(i + 1, len(service_rows)):
            s1 = service_rows[i]
            s2 = service_rows[j]
            # If roughly on the same lane (|dy| < 20)
            if abs(s1["y"] - s2["y"]) < 20:
                dx = abs(s1["x"] - s2["x"])
                if dx < icon_w:
                    clearance_violations.append(f"{s1['event']} and {s2['event']} too close (dx={dx})")

    if clearance_violations:
        pts -= 10
        details["clearance_violations"] = clearance_violations
    else:
        details["clearance_violations"] = []

    pts = max(0, pts)
    details["ok"] = (pts == 25)
    return pts, details


def _score_flow(
    tc: dict,
    df: Optional[pd.DataFrame],
) -> Tuple[int, dict]:
    """Score flow monotonicity and queue upstream positioning."""
    if df is None or not isinstance(df, pd.DataFrame) or len(df) == 0:
        return 0, {"ok": False, "reason": "event_position_df empty or missing"}

    details = {}
    pts = 20

    coord_map = {r["event"]: (r["x"], r["y"]) for r in df.to_dict("records")}

    # 1. Flow monotonicity (10 pts)
    expected_geom = tc.get("expected_geometry", {})
    flow_order = expected_geom.get("flow_order", [])
    monotonicity_violations = []

    for from_id, to_id in flow_order:
        # Resolve stage_id to service event name
        from_evt = f"{from_id.replace('stage_', '').title()}_service"
        to_evt   = f"{to_id.replace('stage_', '').title()}_service"

        # Search fuzzy in coord_map
        x_from = next((coord[0] for ev, coord in coord_map.items()
                       if from_id.lower() in ev.lower() or from_id.replace("stage_", "").lower() in ev.lower() and "service" in ev), None)
        x_to   = next((coord[0] for ev, coord in coord_map.items()
                       if to_id.lower() in ev.lower() or to_id.replace("stage_", "").lower() in ev.lower() and "service" in ev), None)

        if x_from is not None and x_to is not None:
            if x_to <= x_from:
                monotonicity_violations.append(f"{from_id} (x={x_from}) -> {to_id} (x={x_to}) violates left-to-right flow")

    if monotonicity_violations:
        pts -= 10
        details["monotonicity_violations"] = monotonicity_violations
    else:
        details["monotonicity_violations"] = []

    # 2. Queue placed upstream of its service station (5 pts)
    queue_placement_violations = []
    service_events = [ev for ev in coord_map if ev.endswith("_service")]
    for s_ev in service_events:
        q_ev = s_ev.replace("_service", "_queue")
        if q_ev in coord_map:
            x_s, y_s = coord_map[s_ev]
            x_q, y_q = coord_map[q_ev]
            if x_q >= x_s:
                queue_placement_violations.append(f"{q_ev} (x={x_q}) is not upstream of {s_ev} (x={x_s})")

    if queue_placement_violations:
        pts -= 5
        details["queue_placement_violations"] = queue_placement_violations
    else:
        details["queue_placement_violations"] = []

    # 3. Parallel distinct y coordinates (5 pts)
    distinct_y_pairs = expected_geom.get("distinct_y_pairs", [])
    parallel_overlap_violations = []
    for s1_id, s2_id in distinct_y_pairs:
        y1 = next((coord[1] for ev, coord in coord_map.items()
                   if s1_id.lower() in ev.lower() and "service" in ev), None)
        y2 = next((coord[1] for ev, coord in coord_map.items()
                   if s2_id.lower() in ev.lower() and "service" in ev), None)
        if y1 is not None and y2 is not None:
            if abs(y1 - y2) < 25:
                parallel_overlap_violations.append(f"Parallel stages {s1_id} (y={y1}) and {s2_id} (y={y2}) lack vertical separation")

    if parallel_overlap_violations:
        pts -= 5
        details["parallel_overlap_violations"] = parallel_overlap_violations
    else:
        details["parallel_overlap_violations"] = []

    pts = max(0, pts)
    details["ok"] = (pts == 20)
    return pts, details


def _score_canvas_bounds(
    tc: dict,
    df: Optional[pd.DataFrame],
    canvas_w: float = 1100.0,
    canvas_h: float = 300.0,
) -> Tuple[int, dict]:
    """Score whether all coordinates remain within canvas limits."""
    if df is None or not isinstance(df, pd.DataFrame) or len(df) == 0:
        return 0, {"ok": False, "reason": "event_position_df empty or missing"}

    violations = []
    for row in df.to_dict("records"):
        x = row.get("x", 0)
        y = row.get("y", 0)
        evt = row.get("event", "unknown")
        if not (0 <= x <= canvas_w and 0 <= y <= canvas_h):
            violations.append(f"{evt} at ({x}, {y}) outside [0..{canvas_w}] x [0..{canvas_h}]")

    pts = 15
    if violations:
        # Pro-rated deduction: -3 pts per clipped element up to max 15
        deduction = min(15, len(violations) * 3)
        pts -= deduction

    details = {"out_of_bounds_count": len(violations), "violations": violations[:5], "pass": len(violations) == 0}
    return pts, details


def _score_schema_and_fallback(
    tc: dict,
    df: Optional[pd.DataFrame],
    topology_descriptor: Optional[Dict[str, Any]],
    stages: List[Dict],
) -> Tuple[int, dict]:
    """Score DataFrame structure, required columns, and fallback avoidance."""
    details = {}
    pts = 0

    # 1. Required DataFrame columns (5 pts)
    if df is not None and isinstance(df, pd.DataFrame) and len(df) > 0:
        actual_cols = set(df.columns)
        missing_cols = REQUIRED_DF_COLUMNS - actual_cols
        if not missing_cols:
            pts += 5
            details["columns"] = {"pass": True}
        else:
            details["columns"] = {"missing": list(missing_cols), "pass": False}

        # 2. Exactly 2 rows per stage (5 pts)
        expected_rows = len(stages) * 2
        actual_rows = len(df)
        rows_ok = (actual_rows == expected_rows)
        if rows_ok:
            pts += 5
        details["row_count"] = {"expected": expected_rows, "actual": actual_rows, "pass": rows_ok}
    else:
        details["columns"] = {"pass": False, "reason": "DataFrame missing or empty"}
        details["row_count"] = {"pass": False, "reason": "DataFrame missing or empty"}

    # 3. No fallback (5 pts)
    is_fallback = bool(topology_descriptor.get("_is_fallback", False)) if topology_descriptor else True
    # If the test case is specifically testing fallback detection
    checks = tc.get("checks", {})
    if not checks.get("no_fallback", True):
        # Fallback expected/allowed
        pts += 5
        details["no_fallback"] = {"pass": True, "note": "fallback allowed by test case"}
    else:
        if not is_fallback:
            pts += 5
            details["no_fallback"] = {"pass": True, "source": topology_descriptor.get("_source", "llm")}
        else:
            details["no_fallback"] = {"pass": False, "source": "rule_based_fallback"}

    details["ok"] = (pts == 15)
    return pts, details


# ── Main Scorer ──────────────────────────────────────────────────────────────

class SpatialScorer:
    """
    Scores SpatialAgent output against a spatial test case.

    Usage:
        scorer = SpatialScorer()
        result = scorer.score(test_case, agent_output)
    """

    def score(
        self,
        tc: dict,
        output: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Score SpatialAgent result.

        Args:
            tc:     Test case dict from eval/test_cases/spatial/...
            output: Dict returned by SpatialAgent.run():
                    {"event_position_df": pd.DataFrame, "topology_descriptor": dict}

        Returns:
            {
                "total_score": int,
                "pass": bool,
                "dim_scores": {dim: pts},
                "score_details": {dim: details},
            }
        """
        df = output.get("event_position_df")
        td = output.get("topology_descriptor")
        stages = tc.get("simulation_ir", {}).get("stages", [])

        dim_scores = {}
        details = {}

        # 1. Topology Classification (25 pts)
        pts1, det1 = _score_topology(tc, td, stages)
        dim_scores["topology_classification"] = pts1
        details["topology_classification"]    = det1

        # 2. Collision and Clearance (25 pts)
        pts2, det2 = _score_collision(tc, df)
        dim_scores["collision_and_clearance"] = pts2
        details["collision_and_clearance"]    = det2

        # 3. Flow Direction and Ordering (20 pts)
        pts3, det3 = _score_flow(tc, df)
        dim_scores["flow_direction_and_ordering"] = pts3
        details["flow_direction_and_ordering"]    = det3

        # 4. Canvas Boundaries (15 pts)
        pts4, det4 = _score_canvas_bounds(tc, df)
        dim_scores["canvas_boundaries"] = pts4
        details["canvas_boundaries"]    = det4

        # 5. Schema and No Fallback (15 pts)
        pts5, det5 = _score_schema_and_fallback(tc, df, td, stages)
        dim_scores["event_position_df_schema"] = pts5
        details["event_position_df_schema"]    = det5

        total = sum(dim_scores.values())

        return {
            "total_score":   total,
            "pass":          total >= PASS_THRESHOLD,
            "dim_scores":    dim_scores,
            "score_details": details,
        }
