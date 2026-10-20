"""
Tests for Agent 1 (System Analyst): IR Schema Conformance & Parameter Extraction
"""

import json
import pytest
from pathlib import Path

SCHEMA_PATH = Path(__file__).parent.parent / "schema" / "simulation_ir.json"
EXAMPLES_DIR = Path(__file__).parent.parent / "examples"


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def schema():
    with open(SCHEMA_PATH) as f:
        return json.load(f)


@pytest.fixture(params=["mm1_queue.json", "hospital_er.json", "tandem_factory.json"])
def example_ir(request):
    with open(EXAMPLES_DIR / request.param) as f:
        return json.load(f)


# ── Schema Validation Tests ───────────────────────────────────────────────────

class TestIRSchemaConformance:
    """Validate that all example IRs conform to the JSON Schema."""

    def test_examples_are_valid_json(self, example_ir):
        """All example IR files must be valid JSON."""
        assert isinstance(example_ir, dict)

    def test_required_fields_present(self, example_ir):
        """All required top-level fields must be present."""
        required = ["system_name", "entities", "resources", "stages", "simulation_config"]
        for field in required:
            assert field in example_ir, f"Missing required field: {field}"

    def test_jsonschema_validation(self, schema, example_ir):
        """IR must pass jsonschema validation."""
        jsonschema = pytest.importorskip("jsonschema")
        try:
            jsonschema.validate(example_ir, schema)
        except jsonschema.ValidationError as e:
            pytest.fail(f"IR failed schema validation: {e.message}")

    def test_entities_has_required_fields(self, example_ir):
        entities = example_ir.get("entities", {})
        assert "name" in entities
        assert "arrival_distribution" in entities
        assert entities["arrival_distribution"] in ["exponential", "uniform", "constant", "normal"]

    def test_stages_have_required_fields(self, example_ir):
        for stage in example_ir.get("stages", []):
            assert "stage_id" in stage
            assert "name" in stage
            assert "resource" in stage
            assert "service_distribution" in stage
            assert "service_params" in stage

    def test_resources_capacity_positive(self, example_ir):
        for res in example_ir.get("resources", []):
            assert res.get("capacity", 0) >= 1, f"Resource '{res.get('name')}' must have capacity >= 1"

    def test_routing_probabilities_sum_to_one(self, example_ir):
        for stage in example_ir.get("stages", []):
            probs = stage.get("routing_probabilities", [])
            if probs:
                total = sum(probs)
                assert abs(total - 1.0) < 1e-6, (
                    f"Stage '{stage['name']}' routing probabilities sum to {total}, expected 1.0"
                )

    def test_simulation_config_valid(self, example_ir):
        cfg = example_ir.get("simulation_config", {})
        assert cfg.get("duration", 0) > 0
        assert cfg.get("time_unit") in ["seconds", "minutes", "hours", "days"]


# ── Stability Check Tests ─────────────────────────────────────────────────────

class TestStabilityCheck:
    """Test that utilisation ρ < 1.0 for all example IRs."""

    def test_mm1_stability(self):
        with open(EXAMPLES_DIR / "mm1_queue.json") as f:
            ir = json.load(f)
        lam = 1.0 / ir["entities"]["arrival_params"]["mean_interarrival"]
        for stage in ir["stages"]:
            mu = 1.0 / stage["service_params"]["mean"]
            c  = next(r["capacity"] for r in ir["resources"] if r["name"] == stage["resource"])
            rho = lam / (c * mu)
            assert rho < 1.0, f"Stage '{stage['name']}' is unstable: ρ = {rho:.3f}"

    def test_all_examples_stable(self, example_ir):
        """All example IRs should have stable queues (ρ < 1.0)."""
        entities = example_ir.get("entities", {})
        arr_params = entities.get("arrival_params", {})
        mean_iat = arr_params.get("mean_interarrival")
        if mean_iat is None:
            pytest.skip("No mean_interarrival in IR — cannot compute ρ")

        lam = 1.0 / mean_iat
        resources_map = {r["name"]: r.get("capacity", 1) for r in example_ir.get("resources", [])}

        for stage in example_ir.get("stages", []):
            svc = stage.get("service_params", {})
            mean_svc = svc.get("mean") or svc.get("value")
            if not mean_svc:
                continue
            mu  = 1.0 / mean_svc
            c   = resources_map.get(stage.get("resource", ""), 1)
            rho = lam / (c * mu)
            assert rho < 1.0, f"Stage '{stage['name']}' is unstable: ρ = {rho:.4f} ≥ 1.0"
