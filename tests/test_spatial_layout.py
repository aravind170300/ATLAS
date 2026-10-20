"""
Tests for Agent 2 (Spatial Architect): Geometric Layout + Topology Classification
"""

import json
import pytest
import pandas as pd
from pathlib import Path

from src.agents.spatial_agent import SpatialAgent
from src.engine.layout_solver import LayoutSolver
from src.engine.topology_classifier import TopologyClassifier

EXAMPLES_DIR = Path(__file__).parent.parent / "examples"

MOCK_CONFIG = {
    "layout": {
        "canvas_width":  1020,   # matches Vidigi override_x_max=1020
        "canvas_height":  300,   # matches Vidigi override_y_max=300
        "station_icon_width": 30,
        "station_icon_height": 30,
        "entity_icon_width": 20,
        "queue_spacing": 10,
        "label_clearance": 20,
        "min_station_margin_x": 80,
        "min_station_margin_y": 40,
        "start_x": 100,
        "end_x":   920,
        "queue_fraction":   0.35,
        "service_fraction": 0.78,
    },
    "ollama": {
        "default_model": "qwen2.5:7b",
        "base_url": "http://localhost:11434",
    },
}


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def spatial_agent():
    return SpatialAgent(MOCK_CONFIG)


@pytest.fixture
def layout_solver():
    return LayoutSolver(MOCK_CONFIG["layout"])


@pytest.fixture(params=["mm1_queue.json", "hospital_er.json", "tandem_factory.json"])
def example_ir(request):
    with open(EXAMPLES_DIR / request.param) as f:
        return json.load(f)


class _StubLLM:
    """Offline stub for TopologyClassifier — always reports unavailable."""
    def is_available(self):
        return False


# ── SpatialAgent Tests ────────────────────────────────────────────────────────

class TestSpatialAgent:
    """
    Regression tests for SpatialAgent.run().
    run() now returns a dict with 'event_position_df' and 'topology_descriptor'.
    """

    def test_returns_dict(self, spatial_agent, example_ir):
        result = spatial_agent.run(example_ir)
        assert isinstance(result, dict), "run() must return a dict"

    def test_dict_has_required_keys(self, spatial_agent, example_ir):
        result = spatial_agent.run(example_ir)
        assert "event_position_df" in result
        assert "topology_descriptor" in result

    def test_event_position_df_is_dataframe(self, spatial_agent, example_ir):
        result = spatial_agent.run(example_ir)
        assert isinstance(result["event_position_df"], pd.DataFrame)

    def test_required_columns(self, spatial_agent, example_ir):
        df = spatial_agent.run(example_ir)["event_position_df"]
        required_cols = {"event", "x", "y", "label", "resource", "event_type", "direction"}
        missing = required_cols - set(df.columns)
        assert not missing, f"event_position_df missing columns: {missing}"

    def test_event_count_matches_stages(self, spatial_agent, example_ir):
        """Each stage generates at least one queue and one service event."""
        n_stages = len(example_ir.get("stages", []))
        df = spatial_agent.run(example_ir)["event_position_df"]
        assert len(df) >= n_stages, "Fewer events than stages in layout"

    def test_event_names_not_empty(self, spatial_agent, example_ir):
        df = spatial_agent.run(example_ir)["event_position_df"]
        assert df["event"].notna().all(), "All event names must be non-null"
        assert (df["event"].str.len() > 0).all(), "All event names must be non-empty"

    def test_direction_valid_values(self, spatial_agent, example_ir):
        df = spatial_agent.run(example_ir)["event_position_df"]
        invalid = df[~df["direction"].isin(["left", "right", "up", "down"])]
        assert invalid.empty, f"Invalid direction values: {invalid['direction'].unique()}"

    def test_no_stage_raises_error(self, spatial_agent):
        bad_ir = {"system_name": "Empty", "stages": []}
        with pytest.raises(ValueError, match="no stages"):
            spatial_agent.run(bad_ir)

    def test_topology_descriptor_layout_type_valid(self, spatial_agent, example_ir):
        """topology_descriptor must contain a valid layout_type string."""
        result = spatial_agent.run(example_ir)
        td = result["topology_descriptor"]
        valid = {"linear", "fork_join", "loop", "parallel_independent"}
        assert td.get("layout_type") in valid, (
            f"topology_descriptor has invalid layout_type: {td.get('layout_type')}"
        )


# ── LayoutSolver Tests ────────────────────────────────────────────────────────

class TestLayoutSolver:

    def _make_stages(self, n: int):
        return [
            {
                "stage_id":   f"s{i}",
                "name":       f"Stage {i}",
                "next_stages": [f"s{i+1}"] if i < n - 1 else [],
            }
            for i in range(n)
        ]

    def test_linear_layout_correct_count(self, layout_solver):
        stages = self._make_stages(3)
        coords = layout_solver.solve(stages)
        assert len(coords) == 3

    def test_all_stations_within_canvas(self, layout_solver):
        for n in [1, 3, 5, 8]:
            stages = self._make_stages(n)
            coords = layout_solver.solve(stages)
            violations = layout_solver.validate_layout(coords)
            canvas_violations = [v for v in violations if "outside canvas" in v]
            assert not canvas_violations, (
                f"Canvas boundary violation for n={n}: {canvas_violations}"
            )

    def test_no_bounding_box_collisions(self, layout_solver):
        for n in [2, 3, 4, 5]:
            stages = self._make_stages(n)
            coords = layout_solver.solve(stages)
            violations = layout_solver.validate_layout(coords)
            overlap_violations = [v for v in violations if "overlap" in v.lower()]
            assert not overlap_violations, (
                f"Bounding box collision for n={n}: {overlap_violations}"
            )

    def test_single_stage_layout(self, layout_solver):
        stages = self._make_stages(1)
        coords = layout_solver.solve(stages)
        assert len(coords) == 1

    def test_coords_have_required_keys(self, layout_solver):
        stages = self._make_stages(3)
        coords = layout_solver.solve(stages)
        for c in coords:
            assert "x" in c and "y" in c and "stage_id" in c

    def test_solve_with_descriptor_returns_all_stages(self, layout_solver):
        """Providing a topology_descriptor must not drop any stages."""
        stages = self._make_stages(3)
        descriptor = {
            "layout_type": "linear",
            "lanes": [{"role": "main", "stage_ids": ["s0", "s1", "s2"]}],
            "flow_direction": "left_to_right",
            "has_rework": False,
            "n_parallel_branches": 0,
        }
        coords = layout_solver.solve(stages, topology_descriptor=descriptor)
        assert len(coords) == 3

    def test_fork_join_no_y_overlap(self, layout_solver):
        """
        Parallel lanes must be separated vertically by at least 60px.
        Uses fork A → {B1, B2} → C.
        """
        stages = [
            {"stage_id": "A",  "name": "Entry",     "next_stages": ["B1", "B2"]},
            {"stage_id": "B1", "name": "Branch One", "next_stages": ["C"]},
            {"stage_id": "B2", "name": "Branch Two", "next_stages": ["C"]},
            {"stage_id": "C",  "name": "Exit",       "next_stages": []},
        ]
        descriptor = {
            "layout_type": "fork_join",
            "lanes": [
                {"role": "entry",    "stage_ids": ["A"]},
                {"role": "parallel", "stage_ids": ["B1"]},
                {"role": "parallel", "stage_ids": ["B2"]},
                {"role": "exit",     "stage_ids": ["C"]},
            ],
            "flow_direction": "left_to_right",
            "has_rework": False,
            "n_parallel_branches": 2,
        }
        coords = layout_solver.solve(stages, topology_descriptor=descriptor)
        coord_map = {c["stage_id"]: c for c in coords}

        y_b1 = coord_map["B1"]["y"]
        y_b2 = coord_map["B2"]["y"]
        assert abs(y_b1 - y_b2) >= 60, (
            f"Parallel branches B1 (y={y_b1}) and B2 (y={y_b2}) are too close."
        )

    def test_fork_join_x_ordering(self, layout_solver):
        """Entry x < parallel x < exit x for fork-join layout."""
        stages = [
            {"stage_id": "A",  "name": "Entry",     "next_stages": ["B1", "B2"]},
            {"stage_id": "B1", "name": "Branch One", "next_stages": ["C"]},
            {"stage_id": "B2", "name": "Branch Two", "next_stages": ["C"]},
            {"stage_id": "C",  "name": "Exit",       "next_stages": []},
        ]
        descriptor = {
            "layout_type": "fork_join",
            "lanes": [
                {"role": "entry",    "stage_ids": ["A"]},
                {"role": "parallel", "stage_ids": ["B1"]},
                {"role": "parallel", "stage_ids": ["B2"]},
                {"role": "exit",     "stage_ids": ["C"]},
            ],
            "flow_direction": "left_to_right",
            "has_rework": False,
            "n_parallel_branches": 2,
        }
        coords = layout_solver.solve(stages, topology_descriptor=descriptor)
        coord_map = {c["stage_id"]: c for c in coords}

        assert coord_map["A"]["x"] < coord_map["B1"]["x"], "Entry must be left of parallel"
        assert coord_map["A"]["x"] < coord_map["B2"]["x"], "Entry must be left of parallel"
        assert coord_map["B1"]["x"] < coord_map["C"]["x"], "Parallel must be left of exit"
        assert coord_map["B2"]["x"] < coord_map["C"]["x"], "Parallel must be left of exit"

    def test_loop_back_stage_above_main(self, layout_solver):
        """Loop-back stage must have a smaller y value than the main lane stages."""
        stages = [
            {"stage_id": "A", "name": "Stage A", "next_stages": ["B"]},
            {"stage_id": "B", "name": "Stage B", "next_stages": ["C"]},
            {"stage_id": "C", "name": "Stage C", "next_stages": ["B"]},  # rework back to B
        ]
        descriptor = {
            "layout_type": "loop",
            "lanes": [
                {"role": "main",      "stage_ids": ["A", "B", "C"]},
                {"role": "loop_back", "stage_ids": ["B"]},
            ],
            "flow_direction": "left_to_right",
            "has_rework": True,
            "n_parallel_branches": 0,
        }
        coords = layout_solver.solve(stages, topology_descriptor=descriptor)
        coord_map = {c["stage_id"]: c for c in coords}

        # B appears twice (main row and loop-back row) — get the loop-back one
        # In our implementation, B is shifted up; C and A remain on main lane y
        y_B = coord_map["B"]["y"]
        y_A = coord_map["A"]["y"]
        assert y_B < y_A, (
            f"Loop-back stage B (y={y_B}) should be above main lane A (y={y_A})."
        )


# ── TopologyClassifier Rule-Based Tests ──────────────────────────────────────

class TestTopologyClassifier:
    """
    Tests for the rule-based fallback in TopologyClassifier
    (LLM unavailable — uses _classify_rule_based exclusively).
    """

    def _make_classifier(self):
        return TopologyClassifier(MOCK_CONFIG, _StubLLM())

    def _make_ir(self, stages):
        return {"stages": stages, "system_name": "Test"}

    def test_linear_chain_classified(self):
        stages = [
            {"stage_id": "A", "name": "A", "next_stages": ["B"], "routing_probabilities": [1.0]},
            {"stage_id": "B", "name": "B", "next_stages": ["C"], "routing_probabilities": [1.0]},
            {"stage_id": "C", "name": "C", "next_stages": [],     "routing_probabilities": []},
        ]
        clf = self._make_classifier()
        td  = clf.classify(self._make_ir(stages))
        assert td["layout_type"] == "linear"
        assert not td["has_rework"]

    def test_fork_join_classified(self):
        stages = [
            {"stage_id": "A",  "name": "A",  "next_stages": ["B1", "B2"], "routing_probabilities": [0.5, 0.5]},
            {"stage_id": "B1", "name": "B1", "next_stages": ["C"],         "routing_probabilities": [1.0]},
            {"stage_id": "B2", "name": "B2", "next_stages": ["C"],         "routing_probabilities": [1.0]},
            {"stage_id": "C",  "name": "C",  "next_stages": [],            "routing_probabilities": []},
        ]
        clf = self._make_classifier()
        td  = clf.classify(self._make_ir(stages))
        assert td["layout_type"] == "fork_join"

    def test_loop_classified(self):
        stages = [
            {"stage_id": "A", "name": "A", "next_stages": ["B"],        "routing_probabilities": [1.0]},
            {"stage_id": "B", "name": "B", "next_stages": ["C"],        "routing_probabilities": [1.0]},
            {"stage_id": "C", "name": "C", "next_stages": ["B"],        "routing_probabilities": [0.3]},  # rework
        ]
        clf = self._make_classifier()
        td  = clf.classify(self._make_ir(stages))
        assert td["layout_type"] == "loop"
        assert td["has_rework"] is True

    def test_empty_stages_returns_linear(self):
        clf = self._make_classifier()
        td  = clf.classify({"stages": [], "system_name": "Empty"})
        assert td["layout_type"] == "linear"

    def test_single_stage_returns_linear(self):
        stages = [{"stage_id": "A", "name": "A", "next_stages": [], "routing_probabilities": []}]
        clf = self._make_classifier()
        td  = clf.classify(self._make_ir(stages))
        assert td["layout_type"] == "linear"

    def test_all_stage_ids_present_in_descriptor(self):
        stages = [
            {"stage_id": "A",  "name": "A",  "next_stages": ["B1", "B2"], "routing_probabilities": [0.5, 0.5]},
            {"stage_id": "B1", "name": "B1", "next_stages": ["C"],         "routing_probabilities": [1.0]},
            {"stage_id": "B2", "name": "B2", "next_stages": ["C"],         "routing_probabilities": [1.0]},
            {"stage_id": "C",  "name": "C",  "next_stages": [],            "routing_probabilities": []},
        ]
        clf = self._make_classifier()
        td  = clf.classify(self._make_ir(stages))

        all_ids_in_lanes = {sid for lane in td["lanes"] for sid in lane["stage_ids"]}
        known_ids = {s["stage_id"] for s in stages}
        # All known stage_ids must appear in at least one lane
        assert known_ids.issubset(all_ids_in_lanes), (
            f"Missing stage_ids in descriptor lanes: {known_ids - all_ids_in_lanes}"
        )
