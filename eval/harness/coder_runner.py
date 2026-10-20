"""
eval/harness/coder_runner.py
Runs the CoderAgent against a list of test cases, records generated code + scores.

Key design decisions:
  - event_position_df is synthesised deterministically from the IR stage names.
    This isolates coder eval from Spatial Agent (Agent 2) errors.
  - One model at a time: unloads other models before running (same VRAM logic as analyst runner).
  - Per-case output records: generated code, system prompt content, event log preview,
    dimension scores, latency.
"""

from __future__ import annotations

import copy
import glob
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

# -- Path setup ---------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TEST_CASES_DIR = PROJECT_ROOT / "eval" / "test_cases" / "coder"
CONFIG_PATH    = PROJECT_ROOT / "config" / "model_config.yaml"


# -- Ollama VRAM management ---------------------------------------------------

def _ollama_list_running() -> List[str]:
    """Return list of currently loaded model names."""
    try:
        result = subprocess.run(
            ["ollama", "ps"], capture_output=True, text=True, timeout=10
        )
        lines  = result.stdout.strip().splitlines()
        models = []
        for line in lines[1:]:  # skip header
            parts = line.split()
            if parts:
                models.append(parts[0])
        return models
    except Exception:
        return []


def _ollama_stop(model: str) -> None:
    try:
        subprocess.run(["ollama", "stop", model], timeout=30, check=False)
        print(f"  [vram] Stopped {model}")
    except Exception:
        pass


def _ollama_pull(model: str) -> None:
    print(f"  [vram] Pulling {model} (if not present)...")
    try:
        subprocess.run(["ollama", "pull", model], timeout=300, check=False)
    except Exception:
        pass


# -- event_position_df synthesis ----------------------------------------------

def _build_epdf_from_ir(ir: dict):
    """Build a synthetic event_position_df from IR stage names. No Spatial Agent needed."""
    try:
        import pandas as pd
    except ImportError:
        raise RuntimeError("pandas is required: pip install pandas")

    rows   = []
    stages = ir.get("stages", [])
    for i, stage in enumerate(stages):
        name = stage.get("name", f"Stage_{i}")
        x    = 200 + i * 250
        rows.append({"event": f"{name}_queue",   "x": x, "y": 400, "direction": "left"})
        rows.append({"event": f"{name}_service", "x": x, "y": 250, "direction": "left"})

    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["event", "x", "y", "direction"]
    )


# -- Test case loading --------------------------------------------------------

def _load_test_cases(
    category: Optional[str] = None,
    ids: Optional[List[str]] = None,
) -> List[dict]:
    """Load coder test case JSON files from eval/test_cases/coder/ (excludes ir/ subdir)."""
    pattern = str(TEST_CASES_DIR / "**" / "*.json")
    files   = sorted(glob.glob(pattern, recursive=True))
    # Exclude ir/ sub-directory (those are input IRs, not test cases)
    sep = os.sep
    files = [f for f in files if f"{sep}ir{sep}" not in f]

    cases = []
    for fpath in files:
        try:
            with open(fpath) as f:
                tc = json.load(f)
            cases.append(tc)
        except Exception as e:
            print(f"  [loader] Failed to load {fpath}: {e}")

    if category:
        cases = [c for c in cases if c.get("category") == category]
    if ids:
        cases = [c for c in cases if c.get("id") in ids]

    return cases


def _load_ir(ir_file: str) -> dict:
    """Load the IR JSON for a test case. ir_file is relative to PROJECT_ROOT."""
    path = PROJECT_ROOT / ir_file
    with open(path) as f:
        return json.load(f)


# -- Main runner --------------------------------------------------------------

class CoderEvalRunner:
    """
    Runs CoderAgent against coder test cases and returns per-case result dicts.

    Usage:
        runner  = CoderEvalRunner(model="qwen2.5:7b")
        results = runner.run(category="basic")
    """

    def __init__(self, model: str, stop_others: bool = True) -> None:
        self.model                            = model
        self.stop_others                      = stop_others
        self.system_prompt_content: Optional[str] = None

    def run(
        self,
        category: Optional[str] = None,
        ids: Optional[List[str]] = None,
    ) -> List[dict]:
        """Run all (or filtered) coder test cases. Returns list of result dicts."""

        # -- VRAM management --------------------------------------------------
        if self.stop_others:
            running = _ollama_list_running()
            for m in running:
                if m != self.model:
                    _ollama_stop(m)
        _ollama_pull(self.model)

        # -- Load config and patch model in memory ----------------------------
        import yaml
        with open(CONFIG_PATH) as f:
            config = yaml.safe_load(f)
        config = copy.deepcopy(config)
        config["ollama"]["default_model"] = self.model

        # -- Read coder system prompt -----------------------------------------
        prompt_path = PROJECT_ROOT / "prompts" / "coder_system.md"
        if prompt_path.exists():
            self.system_prompt_content = prompt_path.read_text(encoding="utf-8")
            print(f"  [runner] Coder system prompt loaded ({len(self.system_prompt_content)} chars)")
        else:
            print(f"  [runner] WARNING: coder_system.md not found at {prompt_path}")

        # -- Build agent and scorer -------------------------------------------
        from src.agents.coder_agent import CoderAgent
        from eval.harness.coder_scorer import CoderScorer

        agent  = CoderAgent(config)
        scorer = CoderScorer()

        # -- Load test cases --------------------------------------------------
        test_cases = _load_test_cases(category=category, ids=ids)
        if not test_cases:
            print("  [runner] No test cases found with the given filters.")
            return []

        print(f"  [runner] Running {len(test_cases)} test cases with model={self.model}\n")

        results = []
        for i, tc in enumerate(test_cases, 1):
            tc_id = tc.get("id", f"tc_{i:02d}")
            print(f"  [{i:2d}/{len(test_cases)}] {tc_id} ...", end=" ", flush=True)

            result_base = {
                "test_id":    tc_id,
                "category":   tc.get("category", "unknown"),
                "difficulty": tc.get("difficulty", "unknown"),
                "source":     tc.get("source", ""),
                "ir_file":    tc.get("ir_file", ""),
                "model":      self.model,
            }

            # Handle stub injection (tc12)
            if tc.get("stub_inject", False):
                latency     = 0.0
                code_output = {
                    "code": (
                        "# stub template\n"
                        "import simpy\n"
                        "import pandas as pd\n"
                        "event_log_rows = []\n"
                        "def run_simulation(): pass\n"
                        "run_simulation()\n"
                        "event_log = pd.DataFrame(event_log_rows)\n"
                    ),
                    "filename": "stub.py",
                    "_stub": True,
                }
            else:
                try:
                    ir          = _load_ir(tc["ir_file"])
                    epdf        = _build_epdf_from_ir(ir)
                    t0          = time.perf_counter()
                    code_output = agent.run(simulation_ir=ir, event_position_df=epdf)
                    latency     = time.perf_counter() - t0
                except Exception as exc:
                    tb = traceback.format_exc()
                    print(f"ERROR ({exc})")
                    results.append({
                        **result_base,
                        "generated_code":    "",
                        "total_score":       0,
                        "pass":              False,
                        "dim_scores":        {d: 0 for d in DIMS_ZERO},
                        "score_details":     {},
                        "event_log_preview": [],
                        "exec_stdout":       "",
                        "is_stub":           False,
                        "latency_sec":       0.0,
                        "error":             str(exc),
                        "traceback":         tb[:1000],
                    })
                    continue

            # Score the output
            scored = scorer.score(tc, code_output)
            status = "PASS" if scored["pass"] else "FAIL"
            print(f"{scored['total_score']:3d}/100  {status}  ({latency:.1f}s)")

            results.append({
                **result_base,
                "generated_code": code_output.get("code", ""),
                "latency_sec":    round(latency, 2),
                "error":          None,
                **scored,
            })

        # Summary
        passed  = sum(1 for r in results if r["pass"])
        avg     = sum(r["total_score"] for r in results) / len(results) if results else 0
        avg_lat = sum(r["latency_sec"] for r in results) / len(results) if results else 0
        print(f"\n  Pass@1 = {passed}/{len(results)}  |  Mean = {avg:.1f}/100  |  Avg latency = {avg_lat:.1f}s")

        return results


# Zero-score dim dict used in error fallback
DIMS_ZERO = ["syntax_valid", "runs_without_error", "event_log_schema", "event_coverage", "statistical_sanity"]
