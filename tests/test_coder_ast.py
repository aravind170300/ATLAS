"""
Tests for Agent 3 (SimPy Coder): Code Generation & AST Validation
"""

import ast
import json
import pytest
from pathlib import Path

from src.agents.coder_agent import CoderAgent
from src.agents.spatial_agent import SpatialAgent
from src.engine.template_manager import TemplateManager

EXAMPLES_DIR = Path(__file__).parent.parent / "examples"
MOCK_CONFIG = {
    "gemini": {"coder_model": "gemini-2.5-pro", "temperatures": {"coder": 0.2}},
    "layout": {"canvas_width": 900, "canvas_height": 600, "station_icon_width": 30,
                "station_icon_height": 30, "entity_icon_width": 20, "queue_spacing": 10,
                "label_clearance": 20, "min_station_margin_x": 80, "min_station_margin_y": 60},
}


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def coder_agent():
    return CoderAgent(MOCK_CONFIG)


@pytest.fixture
def template_manager():
    return TemplateManager()


@pytest.fixture
def mm1_ir():
    with open(EXAMPLES_DIR / "mm1_queue.json") as f:
        return json.load(f)


@pytest.fixture
def mm1_layout(mm1_ir):
    return SpatialAgent(MOCK_CONFIG).run(mm1_ir)


@pytest.fixture(params=["mm1_queue.json", "hospital_er.json", "tandem_factory.json"])
def example_ir(request):
    with open(EXAMPLES_DIR / request.param) as f:
        return json.load(f)


# ── CoderAgent Tests ──────────────────────────────────────────────────────────

class TestCoderAgent:

    def test_returns_dict_with_code_key(self, coder_agent, mm1_ir, mm1_layout):
        result = coder_agent.run(mm1_ir, mm1_layout)
        assert isinstance(result, dict)
        assert "code" in result
        assert isinstance(result["code"], str)

    def test_returns_filename(self, coder_agent, mm1_ir, mm1_layout):
        result = coder_agent.run(mm1_ir, mm1_layout)
        assert "filename" in result
        assert result["filename"].endswith(".py")

    def test_generated_code_parses(self, coder_agent, example_ir):
        layout = SpatialAgent(MOCK_CONFIG).run(example_ir)
        result = coder_agent.run(example_ir, layout)
        try:
            ast.parse(result["code"])
        except SyntaxError as e:
            pytest.fail(f"Generated code has SyntaxError: {e}")

    def test_generated_code_has_simpy_import(self, coder_agent, mm1_ir, mm1_layout):
        code = coder_agent.run(mm1_ir, mm1_layout)["code"]
        assert "import simpy" in code

    def test_generated_code_has_pandas_import(self, coder_agent, mm1_ir, mm1_layout):
        code = coder_agent.run(mm1_ir, mm1_layout)["code"]
        assert "import pandas" in code or "import pandas as pd" in code

    def test_generated_code_has_yield_env_timeout(self, coder_agent, mm1_ir, mm1_layout):
        code = coder_agent.run(mm1_ir, mm1_layout)["code"]
        assert "yield env.timeout" in code, "Code must use 'yield env.timeout(...)' for SimPy timing"

    def test_no_time_sleep_in_code(self, coder_agent, mm1_ir, mm1_layout):
        code = coder_agent.run(mm1_ir, mm1_layout)["code"]
        assert "time.sleep" not in code, "Simulation code must NOT use time.sleep()"


# ── Template Manager Tests ────────────────────────────────────────────────────

class TestTemplateManager:

    def test_mm1_template_renders(self, template_manager, mm1_ir):
        code = template_manager.render_mm1_template(mm1_ir)
        assert isinstance(code, str)
        assert len(code) > 100

    def test_mm1_template_valid_python(self, template_manager, mm1_ir):
        code = template_manager.render_mm1_template(mm1_ir)
        try:
            ast.parse(code)
        except SyntaxError as e:
            pytest.fail(f"MM1 template SyntaxError: {e}")

    def test_mm1_template_contains_system_name(self, template_manager, mm1_ir):
        code = template_manager.render_mm1_template(mm1_ir)
        system_name = mm1_ir.get("system_name", "")
        assert system_name in code

    def test_distribution_mapping_exponential(self, template_manager):
        call = template_manager._service_call("exponential", {"mean": 5.0})
        assert "expovariate" in call
        assert "5.0" in call

    def test_distribution_mapping_triangular(self, template_manager):
        call = template_manager._service_call("triangular", {"min": 3.0, "max": 10.0, "mode": 6.0})
        assert "triangular" in call

    def test_distribution_mapping_uniform(self, template_manager):
        call = template_manager._service_call("uniform", {"min": 2.0, "max": 8.0})
        assert "uniform" in call
