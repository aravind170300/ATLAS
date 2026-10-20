"""
Tests for Agent 4 (Sandboxed Verifier): Self-Healing & Fault Injection
"""

import json
import pytest
import pandas as pd
from pathlib import Path

from src.agents.verifier_agent import VerifierAgent
from src.agents.coder_agent import CoderAgent
from src.agents.spatial_agent import SpatialAgent

EXAMPLES_DIR = Path(__file__).parent.parent / "examples"
MOCK_CONFIG = {
    "pipeline": {"test_duration": 20.0},
    "layout": {"canvas_width": 900, "canvas_height": 600, "station_icon_width": 30,
                "station_icon_height": 30, "entity_icon_width": 20, "queue_spacing": 10,
                "label_clearance": 20, "min_station_margin_x": 80, "min_station_margin_y": 60},
}

# ── Valid SimPy code for testing ──────────────────────────────────────────────

VALID_CODE = '''
import simpy
import pandas as pd
import random

event_log_rows = []
def log_event(eid, etype, ev, t, rid=None):
    event_log_rows.append({"entity_id": eid, "event_type": etype, "event": ev, "time": t, "resource_id": rid})

def service_process(env, eid, res):
    log_event(eid, "arrival", "Customer_arrival", env.now)
    log_event(eid, "queue", "Service_queue", env.now)
    req = res.request()
    yield req
    log_event(eid, "resource_use_start", "Service_service", env.now, 1)
    yield env.timeout(random.expovariate(1/1.5))
    log_event(eid, "resource_use_end", "Service_service", env.now, 1)
    res.release(req)
    log_event(eid, "departure", "Customer_departure", env.now)

def arrivals(env, res):
    eid = 0
    while True:
        yield env.timeout(random.expovariate(1/2.0))
        eid += 1
        env.process(service_process(env, eid, res))

random.seed(42)
env = simpy.Environment()
r = simpy.Resource(env, capacity=1)
env.process(arrivals(env, r))
env.run(until=50)
event_log = pd.DataFrame(event_log_rows)
'''

# Faulty code variants for fault injection
MISSING_YIELD_CODE = VALID_CODE.replace("yield req", "req")
MISSING_EVENT_LOG_CODE = VALID_CODE.replace("event_log = pd.DataFrame(event_log_rows)", "")
SYNTAX_ERROR_CODE = "def broken_func(:\n    pass"
DEADLOCK_CODE = '''
import simpy
env = simpy.Environment()
def proc(env):
    while True:
        pass  # No yield — deadlock
env.process(proc(env))
env.run(until=1)
import pandas as pd
event_log = pd.DataFrame()
'''


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def verifier():
    return VerifierAgent(MOCK_CONFIG)


@pytest.fixture
def mm1_ir():
    with open(EXAMPLES_DIR / "mm1_queue.json") as f:
        return json.load(f)


@pytest.fixture
def mock_epdf():
    """Minimal event_position_df matching the valid code's events."""
    return pd.DataFrame([
        {"event": "Service_queue",      "x": 200, "y": 300, "label": "Queue", "resource": "servers", "event_type": "queue",        "direction": "left"},
        {"event": "Service_service",    "x": 350, "y": 300, "label": "Service", "resource": "servers", "event_type": "resource_use", "direction": "right"},
    ])


# ── Verification Tests ────────────────────────────────────────────────────────

class TestVerifierAgent:

    def test_valid_code_passes(self, verifier, mm1_ir, mock_epdf):
        result = verifier.run(VALID_CODE, mock_epdf, mm1_ir)
        assert result["success"] is True

    def test_valid_code_produces_event_log(self, verifier, mm1_ir, mock_epdf):
        result = verifier.run(VALID_CODE, mock_epdf, mm1_ir)
        assert result["event_log_df"] is not None
        assert isinstance(result["event_log_df"], pd.DataFrame)
        assert len(result["event_log_df"]) > 0

    def test_valid_code_has_required_columns(self, verifier, mm1_ir, mock_epdf):
        result = verifier.run(VALID_CODE, mock_epdf, mm1_ir)
        df = result["event_log_df"]
        required = {"entity_id", "event_type", "event", "time", "resource_id"}
        assert required.issubset(set(df.columns))


class TestFaultInjection:
    """Verify that faulty code is correctly detected."""

    def test_syntax_error_detected(self, verifier, mm1_ir, mock_epdf):
        result = verifier.run(SYNTAX_ERROR_CODE, mock_epdf, mm1_ir)
        assert result["success"] is False
        assert "SyntaxError" in result.get("error", "")

    def test_missing_event_log_detected(self, verifier, mm1_ir, mock_epdf):
        result = verifier.run(MISSING_EVENT_LOG_CODE, mock_epdf, mm1_ir)
        assert result["success"] is False

    def test_success_false_has_error_message(self, verifier, mm1_ir, mock_epdf):
        result = verifier.run(SYNTAX_ERROR_CODE, mock_epdf, mm1_ir)
        assert result.get("error") is not None
        assert len(result["error"]) > 0


class TestSyntaxCheck:
    """Unit tests for the internal AST syntax checker."""

    def test_valid_python_passes_syntax_check(self, verifier):
        ok, err = verifier._check_syntax("x = 1 + 2\nprint(x)")
        assert ok is True
        assert err is None

    def test_invalid_python_fails_syntax_check(self, verifier):
        ok, err = verifier._check_syntax("def broken(:\n    pass")
        assert ok is False
        assert err is not None

    def test_empty_string_passes_syntax_check(self, verifier):
        ok, err = verifier._check_syntax("")
        assert ok is True


class TestEventLogValidation:
    """Test that event log schema validation works correctly."""

    def test_missing_columns_detected(self, verifier, mm1_ir, mock_epdf):
        """Code that produces a DataFrame without required columns should fail."""
        bad_code = '''
import pandas as pd
event_log = pd.DataFrame([{"wrong_col": 1}])
'''
        result = verifier.run(bad_code, mock_epdf, mm1_ir)
        assert result["success"] is False
        assert "missing columns" in result.get("error", "").lower() or "Missing" in result.get("error", "")
