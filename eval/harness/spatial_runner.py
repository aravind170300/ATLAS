"""
eval/harness/spatial_runner.py
Runs the SpatialAgent against evaluation test cases, records generated layouts + scores.

Key design decisions:
  - One model at a time: unloads other models from VRAM before running.
  - Per-case output records: layout_type, topology_descriptor, event_position_df preview,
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TEST_CASES_DIR = PROJECT_ROOT / "eval" / "test_cases" / "spatial"
CONFIG_PATH    = PROJECT_ROOT / "config" / "model_config.yaml"


# ── Ollama VRAM Management ───────────────────────────────────────────────────

def _ollama_list_running() -> List[str]:
    """Return list of currently loaded model names."""
    try:
        result = subprocess.run(
            ["ollama", "ps"], capture_output=True, text=True, timeout=10
        )
        lines  = result.stdout.strip().splitlines()
        models = []
        for line in lines[1:]:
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


# ── Test Case Loading ────────────────────────────────────────────────────────

def _load_test_cases(
    category: Optional[str] = None,
    ids: Optional[List[str]] = None,
) -> List[dict]:
    """Load spatial test case JSON files from eval/test_cases/spatial/."""
    pattern = str(TEST_CASES_DIR / "**" / "*.json")
    files   = sorted(glob.glob(pattern, recursive=True))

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


# ── Main Runner ──────────────────────────────────────────────────────────────

class SpatialEvalRunner:
    """
    Runs SpatialAgent against spatial test cases and returns per-case result dicts.

    Usage:
        runner  = SpatialEvalRunner(model="qwen2.5:7b")
        results = runner.run(category="linear")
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
        """Run all (or filtered) spatial test cases. Returns list of result dicts."""

        # ── VRAM management ──────────────────────────────────────────────────
        if self.stop_others:
            running = _ollama_list_running()
            for m in running:
                if m != self.model:
                    _ollama_stop(m)
        _ollama_pull(self.model)

        # ── Load config and patch model in memory ────────────────────────────
        import yaml
        with open(CONFIG_PATH) as f:
            config = yaml.safe_load(f)
        config = copy.deepcopy(config)
        config["ollama"]["default_model"] = self.model

        # ── Read spatial system prompt ───────────────────────────────────────
        prompt_path = PROJECT_ROOT / "prompts" / "spatial_system.md"
        if prompt_path.exists():
            self.system_prompt_content = prompt_path.read_text(encoding="utf-8")
            print(f"  [runner] Spatial system prompt loaded ({len(self.system_prompt_content)} chars)")
        else:
            print(f"  [runner] WARNING: spatial_system.md not found at {prompt_path}")

        # ── Build agent and scorer ───────────────────────────────────────────
        from src.agents.spatial_agent import SpatialAgent
        from eval.harness.spatial_scorer import SpatialScorer

        agent  = SpatialAgent(config)
        scorer = SpatialScorer()

        # ── Load test cases ──────────────────────────────────────────────────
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
                "description": tc.get("description", ""),
                "model":      self.model,
            }

            # Handle forced fallback test (tc15)
            if tc.get("force_fallback_inject", False):
                latency = 0.0
                ir = tc["simulation_ir"]
                stages = ir.get("stages", [])
                mock_df = agent._mock_layout(stages, ir)
                output = {
                    "event_position_df": mock_df,
                    "topology_descriptor": {
                        "layout_type": "linear",
                        "lanes": [{"role": "main", "stage_ids": [s["stage_id"] for s in stages]}],
                        "flow_direction": "left_to_right",
                        "has_rework": False,
                        "n_parallel_branches": 0,
                        "_source": "rule_based",
                        "_is_fallback": True,
                    }
                }
            else:
                try:
                    ir = tc["simulation_ir"]
                    t0 = time.perf_counter()
                    output = agent.run(simulation_ir=ir)
                    latency = time.perf_counter() - t0
                except Exception as exc:
                    tb = traceback.format_exc()
                    print(f"ERROR ({exc})")
                    results.append({
                        **result_base,
                        "total_score":       0,
                        "pass":              False,
                        "dim_scores":        {d: 0 for d in DIMS_ZERO},
                        "score_details":     {},
                        "event_position_df": [],
                        "topology_descriptor": {},
                        "latency_sec":       0.0,
                        "error":             str(exc),
                        "traceback":         tb[:1000],
                    })
                    continue

            # Score the output
            scored = scorer.score(tc, output)
            status = "PASS" if scored["pass"] else "FAIL"
            print(f"{scored['total_score']:3d}/100  {status}  ({latency:.1f}s)")

            df = output.get("event_position_df")
            df_records = df.to_dict("records") if df is not None else []

            results.append({
                **result_base,
                "latency_sec":        round(latency, 2),
                "topology_descriptor": output.get("topology_descriptor", {}),
                "event_position_df":  df_records,
                "error":              None,
                **scored,
            })

        # Summary
        passed  = sum(1 for r in results if r["pass"])
        avg     = sum(r["total_score"] for r in results) / len(results) if results else 0
        avg_lat = sum(r["latency_sec"] for r in results) / len(results) if results else 0
        print(f"\n  Pass@1 = {passed}/{len(results)}  |  Mean = {avg:.1f}/100  |  Avg latency = {avg_lat:.1f}s")

        return results


DIMS_ZERO = [
    "topology_classification",
    "collision_and_clearance",
    "flow_direction_and_ordering",
    "canvas_boundaries",
    "event_position_df_schema",
]
