"""
Agent 2: Spatial Architect Agent
Responsibility: Simulation IR → event_position_df (x, y coordinates for Vidigi)

Tier 2 implementation:
  1. TopologyClassifier (LLM) identifies the layout type from the stage DAG.
  2. LayoutSolver places stations with the appropriate topology-aware algorithm.
  3. _build_df() converts stage coordinates to Vidigi's event_position_df format.

Falls back to the original mock linear layout if either stage fails.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.engine.layout_solver import LayoutSolver
from src.engine.llm_client import get_llm_client
from src.engine.topology_classifier import TopologyClassifier

logger = logging.getLogger(__name__)


class SpatialAgent:
    """
    Translates the process stage DAG into a collision-free 2D spatial layout
    for Vidigi animation, emitting a programmatic `event_position_df`.

    Input:  dict — simulation_ir
    Output: dict with keys:
              "event_position_df"   — pd.DataFrame ready for Vidigi
              "topology_descriptor" — TopologyDescriptor dict for pipeline state
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config        = config
        layout_cfg         = config.get("layout", {})
        self.canvas_w      = layout_cfg.get("canvas_width", 900)
        self.canvas_h      = layout_cfg.get("canvas_height", 600)
        self.layout_solver = LayoutSolver(layout_cfg)
        self.llm           = get_llm_client(config)

    # ── Public API ─────────────────────────────────────────────────────────────

    def run(self, simulation_ir: Dict[str, Any]) -> Dict[str, Any]:
        """
        Compute the spatial layout for all stages in the simulation IR.

        Args:
            simulation_ir: Validated SimulationSpecificationIR dict from Agent 1.

        Returns:
            dict with keys:
                "event_position_df":   pd.DataFrame ready for Vidigi
                "topology_descriptor": TopologyDescriptor dict for state/debug
        """
        stages = simulation_ir.get("stages", [])
        if not stages:
            raise ValueError("simulation_ir has no stages — cannot build layout.")

        # ── Step 1: Classify topology (LLM → rule-based fallback) ──────────────
        topology_descriptor: Optional[Dict[str, Any]] = None
        try:
            classifier          = TopologyClassifier(self.config, self.llm)
            topology_descriptor = classifier.classify(simulation_ir)
            logger.info(
                "[SpatialAgent] Topology classified as '%s' "
                "(has_rework=%s, n_parallel=%d).",
                topology_descriptor.get("layout_type"),
                topology_descriptor.get("has_rework"),
                topology_descriptor.get("n_parallel_branches", 0),
            )
        except Exception as exc:
            logger.warning(
                "[SpatialAgent] TopologyClassifier raised: %s — using LayoutSolver default.", exc
            )

        # Attach capacity from resources to stages for multi-server spacing calculation
        res_caps = {r.get("name"): r.get("capacity", 1) for r in simulation_ir.get("resources", [])}
        for s in stages:
            s.setdefault("capacity", res_caps.get(s.get("resource"), 1))

        # ── Step 2: Compute coordinates + build DataFrame ──────────────────────
        try:
            coords     = self.layout_solver.solve(stages, topology_descriptor)
            df         = self._build_df(stages, coords, simulation_ir)
            violations = self.layout_solver.validate_layout(coords)
            if violations:
                logger.warning("[SpatialAgent] Layout violations: %s", violations)
        except Exception as exc:
            logger.warning(
                "[SpatialAgent] LayoutSolver raised: %s — using mock layout.", exc
            )
            df                  = self._mock_layout(stages, simulation_ir)
            topology_descriptor = topology_descriptor or {"layout_type": "linear"}

        return {
            "event_position_df":   df,
            "topology_descriptor": topology_descriptor or {"layout_type": "linear"},
        }

    # ── Private: DataFrame Builder ─────────────────────────────────────────────

    def _build_df(
        self,
        stages: List[Dict],
        coords: List[Dict],
        ir: Dict[str, Any],
    ) -> pd.DataFrame:
        """
        Build event_position_df from computed stage coordinates.

        Queue positions are placed 220px to the LEFT of the service station.
        For fork-join / loop layouts the y-coordinate from coords is preserved
        so parallel lanes appear correctly offset vertically.
        """
        # Map resource names to their emojis if defined in IR
        resource_icons = {
            r.get("name"): r.get("icon")
            for r in ir.get("resources", [])
            if r.get("icon")
        }

        coord_by_id = {c["stage_id"]: c for c in coords}
        rows: List[Dict] = []

        for stage in stages:
            stage_id = stage["stage_id"]
            coord    = coord_by_id.get(stage_id)

            if coord is None:
                logger.warning(
                    "[SpatialAgent] No coordinate for stage '%s' — skipping.", stage_id
                )
                continue

            x_service = coord["x"]
            y         = coord["y"]
            direction = coord.get("direction", "left")
            x_queue   = coord.get("x_queue", max(10, x_service - 220))
            stage_res = stage.get("resource", "servers")
            res_icon  = resource_icons.get(stage_res, None)

            rows.append({
                "event":         f"{stage['name']}_queue",
                "x":             x_queue,
                "y":             y,
                "label":         f"Queue\n{stage['name']}",
                "resource":      None,
                "event_type":    "queue",
                "direction":     "left",
                "resource_icon": None,
            })
            rows.append({
                "event":         f"{stage['name']}_service",
                "x":             x_service,
                "y":             y,
                "label":         stage["name"],
                "resource":      stage_res,
                "event_type":    "resource_use",
                "direction":     "left",   # Aligned with queue so labels flow in the same direction!
                "resource_icon": res_icon,
            })

        return pd.DataFrame(rows)

    # ── Private: Legacy Mock Layout (last-resort fallback) ────────────────────

    def _mock_layout(
        self,
        stages: List[Dict],
        ir: Dict[str, Any],
    ) -> pd.DataFrame:
        """
        Original rule-based linear layout kept as last-resort fallback.
        Evenly distributes stages across [100, 920] on y=150.
        """
        n        = len(stages)
        start_x  = 100
        end_x    = 920
        slot_w   = (end_x - start_x) / max(n, 1)
        y        = 150

        rows = []
        for i, stage in enumerate(stages):
            slot_start = start_x + i * slot_w
            x_queue    = int(slot_start + 0.35 * slot_w)
            x_service  = int(slot_start + 0.78 * slot_w)

            rows.append({
                "event":      f"{stage['name']}_queue",
                "x":          x_queue,
                "y":          y,
                "label":      f"Queue\n{stage['name']}",
                "resource":   stage.get("resource", "servers"),
                "event_type": "queue",
                "direction":  stage.get("queue_direction", "left"),
            })
            rows.append({
                "event":      f"{stage['name']}_service",
                "x":          x_service,
                "y":          y,
                "label":      stage["name"],
                "resource":   stage.get("resource", "servers"),
                "event_type": "resource_use",
                "direction":  "right",
            })
        return pd.DataFrame(rows)
