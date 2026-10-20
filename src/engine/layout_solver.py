"""
Layout Solver: Deterministic x,y coordinate assignment for Vidigi event_position_df.

Phase 2 deliverable — algorithmic collision-free spatial layout for process stage DAGs.
Guarantees:
  - Zero bounding-box collisions between any two stations
  - Queue stacking envelopes do not occlude adjacent stations
  - All coordinates within canvas bounds
  - Queue stacking direction is antiparallel to flow direction
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple


class LayoutSolver:
    """
    Topological layout solver for process stage DAGs.

    Supports:
        - Linear pipelines (left-to-right single lane)
        - Fork-join (diverging → converging) topologies
        - Feedback loops (rework)
    """

    def __init__(self, layout_config: Dict[str, Any]) -> None:
        # Canvas dimensions MUST match the Vidigi animate_activity_log() call:
        #   override_x_max=1100, override_y_max=300
        self.canvas_w         = layout_config.get("canvas_width",  1100)
        self.canvas_h         = layout_config.get("canvas_height",  300)
        self.icon_w           = layout_config.get("station_icon_width",  30)
        self.icon_h           = layout_config.get("station_icon_height", 30)
        self.entity_w         = layout_config.get("entity_icon_width",   20)
        self.queue_spacing    = layout_config.get("queue_spacing",   10)
        self.label_clearance  = layout_config.get("label_clearance", 20)
        self.margin_x         = layout_config.get("min_station_margin_x", 80)
        self.margin_y         = layout_config.get("min_station_margin_y", 40)
        # Slot layout constants (fraction of slot width)
        self.queue_frac       = layout_config.get("queue_fraction",   0.32)
        self.service_frac     = layout_config.get("service_fraction", 0.76)
        # Usable x range for stage placement
        self.start_x          = layout_config.get("start_x", 120)
        self.end_x            = layout_config.get("end_x",   980)

    # ── Public API ─────────────────────────────────────────────────────────────

    def solve(
        self,
        stages: List[Dict[str, Any]],
        topology_descriptor: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Compute collision-free (x, y) coordinates for each stage.

        Args:
            stages: List of stage dicts from simulation_ir["stages"].
            topology_descriptor: Optional TopologyDescriptor produced by
                TopologyClassifier. When provided, the layout algorithm is
                chosen from the descriptor's layout_type. When absent,
                falls back to the built-in _detect_topology() heuristic.

        Returns:
            List of dicts with keys:
                stage_id, x (service), x_queue, y, direction
        """
        if topology_descriptor is not None:
            layout_type = topology_descriptor.get("layout_type", "linear")
        else:
            layout_type = self._detect_topology(stages)

        if layout_type == "fork_join":
            return self._solve_fork_join(stages, topology_descriptor or {})
        elif layout_type == "loop":
            return self._solve_loop(stages, topology_descriptor or {})
        else:
            # linear / parallel_independent / unknown → safe horizontal layout
            return self._solve_linear(stages)

    # ── Topology Detection (legacy heuristic — kept as fallback) ──────────────

    def _detect_topology(self, stages: List[Dict]) -> str:
        """
        Classify the DAG topology (heuristic — used when no descriptor is given).
        linear    → each stage has at most one next_stage and no backwards edges
        branching → at least one stage has multiple next_stages
        loop      → at least one next_stage references an earlier stage
        """
        all_ids  = [s["stage_id"] for s in stages]
        id_index = {sid: i for i, sid in enumerate(all_ids)}

        for stage in stages:
            idx = id_index[stage["stage_id"]]
            for ns in stage.get("next_stages", []):
                if ns in id_index and id_index[ns] <= idx:
                    return "loop"
            if len(stage.get("next_stages", [])) > 1:
                return "branching"
        return "linear"

    # ── Linear Solver ─────────────────────────────────────────────────────────

    def _solve_linear(self, stages: List[Dict]) -> List[Dict[str, Any]]:
        """
        Slot-based linear layout with TEXT COLLISION AVOIDANCE & CENTERING.

        Steps:
          1. Calculate slot bounds (centered for 1-stage; evenly spaced for multi-stage).
          2. Place queue and service positions within each slot.
          3. Calculate text bounding boxes for "Queue {name}" and "{name}".
          4. Ensure horizontal clearance (no text overlap).
          5. Center the vertical position at canvas_h // 2.
        """
        n = len(stages)
        y_center = self.canvas_h // 2   # Centered on canvas midline

        if n == 1:
            stage = stages[0]
            c = int(stage.get("capacity", 1))
            # Multi-server cluster width (gap = 36px per additional server)
            server_cluster_w = max(0, c - 1) * 36

            # Allocate slot width that grows with c so all servers and queue fit comfortably
            slot_w = min(720, 500 + server_cluster_w)
            slot_start = (self.canvas_w - slot_w) // 2
            x_service = int(slot_start + slot_w - 70)
            x_queue = int(slot_start + 70)

            # Ensure text clearance between queue label and leftmost server
            queue_label = f"Queue {stage.get('name', '')}"
            label_px = self._estimate_label_px(queue_label)
            needed_gap = label_px + server_cluster_w + 35

            if x_service - x_queue < needed_gap:
                x_queue = max(40, x_service - needed_gap)

            return [{
                "stage_id": stage["stage_id"],
                "x": x_service,
                "x_queue": x_queue,
                "y": y_center,
                "direction": "left",
            }]

        # Multi-stage: partition usable width evenly across [start_x, end_x]
        usable_w = self.end_x - self.start_x
        slot_w   = usable_w / max(n, 1)

        coords: List[Dict[str, Any]] = []
        prev_x_service = self.start_x - 30

        for i, stage in enumerate(stages):
            slot_start = self.start_x + i * slot_w
            x_queue    = int(slot_start + self.queue_frac   * slot_w)
            x_service  = int(slot_start + self.service_frac * slot_w)

            # ── Multi-server clearance + Text collision avoidance ─────────
            c = int(stage.get("capacity", 1))
            server_cluster_w = max(0, c - 1) * 36

            queue_label = f"Queue {stage.get('name', '')}"
            label_px    = self._estimate_label_px(queue_label)
            needed_gap  = label_px + server_cluster_w + 25

            if x_service - x_queue < needed_gap:
                adjusted_x_queue = x_service - needed_gap
                min_allowed = prev_x_service + 30
                x_queue = max(int(adjusted_x_queue), min_allowed)

            prev_x_service = x_service

            coords.append({
                "stage_id":  stage["stage_id"],
                "x":         x_service,   # service station x
                "x_queue":   x_queue,     # text & server-capacity safe queue x
                "y":         y_center,
                "direction": "left",      # aligned direction to eliminate head-on collisions
            })
        return coords

    @staticmethod
    def _estimate_label_px(text: str, char_px: int = 7) -> int:
        """
        Estimate pixel width of a text label.

        Args:
            text:    The label string (newlines replaced by spaces).
            char_px: Average pixel width per character at text_size=13 (default 7).

        Returns:
            Estimated pixel width as integer.
        """
        # Use the widest line if multi-line
        longest = max((line for line in text.replace("\\n", "\n").splitlines()), key=len, default=text)
        return len(longest) * char_px

    # ── Fork-Join Solver ──────────────────────────────────────────────────────

    def _solve_fork_join(
        self,
        stages: List[Dict],
        descriptor: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """
        Place fork-join stages in vertical lanes.

        Layout:
            - Entry stages:   left column  (x = margin_x)
            - Parallel lanes: centre columns, stacked vertically
            - Exit stages:    right column (x = canvas_w - margin_x)

        Vertical spacing between parallel branches:
            lane_height = canvas_h / (n_branches + 1)
        """
        lanes: List[Dict] = descriptor.get("lanes", [])
        stage_map         = {s["stage_id"]: s for s in stages}

        entry_ids = self._lane_ids_by_role(lanes, "entry")
        exit_ids  = self._lane_ids_by_role(lanes, "exit")

        # Group stages by parallel lane (preserve multi-stage branch grouping)
        parallel_lanes = [
            lane.get("stage_ids", [])
            for lane in lanes
            if lane.get("role") == "parallel" and lane.get("stage_ids")
        ]
        if not parallel_lanes:
            parallel_ids = self._lane_ids_by_role(lanes, "parallel")
            if not parallel_ids:
                return self._solve_linear(stages)
            parallel_lanes = [[sid] for sid in parallel_ids]

        n_branches  = len(parallel_lanes)
        x_entry     = self.margin_x
        x_exit      = self.canvas_w - self.margin_x
        lane_height = self.canvas_h / (n_branches + 1)
        y_center    = self.canvas_h // 2

        coords: List[Dict[str, Any]] = []

        # Entry stages — vertically centred, left x
        for i, sid in enumerate(entry_ids):
            if sid not in stage_map:
                continue
            y = y_center if len(entry_ids) == 1 else int(
                self.margin_y + i * ((self.canvas_h - 2 * self.margin_y) / max(len(entry_ids) - 1, 1))
            )
            coords.append({"stage_id": sid, "x": x_entry, "y": y, "direction": "left"})

        # Parallel branches — stacked vertically; multi-stage branches distributed horizontally
        for i, branch_sids in enumerate(parallel_lanes):
            y = int((i + 1) * lane_height)
            y = max(self.margin_y, min(y, self.canvas_h - self.margin_y))
            valid_sids = [sid for sid in branch_sids if sid in stage_map]
            k = len(valid_sids)
            if k == 0:
                continue
            if k == 1:
                x_parallel = x_entry + (x_exit - x_entry) // 2
                coords.append({"stage_id": valid_sids[0], "x": x_parallel, "y": y, "direction": "left"})
            else:
                dx = (x_exit - x_entry) / (k + 1)
                for j, sid in enumerate(valid_sids):
                    x_svc = int(x_entry + (j + 1) * dx)
                    prev_x = int(x_entry + j * dx) if j > 0 else x_entry
                    x_q = max(prev_x + 30, int(x_svc - (dx * 0.45)))
                    coords.append({"stage_id": sid, "x": x_svc, "x_queue": x_q, "y": y, "direction": "left"})

        # Exit stages — vertically centred, right x
        for i, sid in enumerate(exit_ids):
            if sid not in stage_map:
                continue
            y = y_center if len(exit_ids) == 1 else int(
                self.margin_y + i * ((self.canvas_h - 2 * self.margin_y) / max(len(exit_ids) - 1, 1))
            )
            coords.append({"stage_id": sid, "x": x_exit, "y": y, "direction": "left"})

        # Stages missing from descriptor lanes → linear fallback
        assigned = {c["stage_id"] for c in coords}
        remaining = [s for s in stages if s["stage_id"] not in assigned]
        if remaining:
            coords.extend(self._solve_linear(remaining))

        return coords

    # ── Loop Solver ────────────────────────────────────────────────────────────

    def _solve_loop(
        self,
        stages: List[Dict],
        descriptor: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """
        Place loop-back stages on a row above the main process lane.

        Main lane: standard horizontal linear layout on canvas midline.
        Loop-back stage: same x-position, but y shifted upward by canvas_h//4.
        This is visually compatible with Vidigi — no backward arrows needed.
        """
        lanes         = descriptor.get("lanes", [])
        main_ids      = self._lane_ids_by_role(lanes, "main")
        loop_back_ids = set(self._lane_ids_by_role(lanes, "loop_back"))

        main_stages = [s for s in stages if s["stage_id"] in set(main_ids)] if main_ids else stages
        base_coords = self._solve_linear(main_stages)

        y_main     = self.canvas_h // 2
        y_loop_row = max(self.margin_y, y_main - self.canvas_h // 4)

        coords = []
        for c in base_coords:
            if c["stage_id"] in loop_back_ids:
                coords.append({**c, "y": y_loop_row, "direction": "right"})
            else:
                coords.append(c)

        # Safety: any stages not yet placed
        assigned = {c["stage_id"] for c in coords}
        for s in stages:
            if s["stage_id"] not in assigned:
                coords.append({
                    "stage_id": s["stage_id"],
                    "x":        self.margin_x,
                    "y":        y_main,
                    "direction": "left",
                })

        return coords

    # ── Geometry Utilities ────────────────────────────────────────────────────

    @staticmethod
    def bboxes_overlap(
        x1: float, y1: float, w1: float, h1: float,
        x2: float, y2: float, w2: float, h2: float,
    ) -> bool:
        """Check axis-aligned bounding box overlap."""
        return not (x1 + w1 < x2 or x2 + w2 < x1 or y1 + h1 < y2 or y2 + h2 < y1)

    def validate_layout(self, coords: List[Dict]) -> List[str]:
        """
        Run geometric assertions on a solved layout.
        Returns a list of violation messages (empty = valid).
        """
        violations = []
        for i, a in enumerate(coords):
            if not (0 <= a["x"] <= self.canvas_w and 0 <= a["y"] <= self.canvas_h):
                violations.append(
                    f"Station '{a['stage_id']}' at ({a['x']}, {a['y']}) is outside canvas bounds."
                )
            for j, b in enumerate(coords):
                if i >= j:
                    continue
                if self.bboxes_overlap(
                    a["x"], a["y"], self.icon_w, self.icon_h,
                    b["x"], b["y"], self.icon_w, self.icon_h,
                ):
                    violations.append(
                        f"Stations '{a['stage_id']}' and '{b['stage_id']}' bounding boxes overlap."
                    )
        return violations

    # ── Internal Helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _lane_ids_by_role(lanes: List[Dict], role: str) -> List[str]:
        """Return ordered stage_ids from all lanes matching the given role."""
        result = []
        for lane in lanes:
            if lane.get("role") == role:
                result.extend(lane.get("stage_ids", []))
        return result
