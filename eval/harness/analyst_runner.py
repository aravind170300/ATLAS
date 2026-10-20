"""
eval/harness/analyst_runner.py
Runs the AnalystAgent against a list of test cases, records every prompt + response.

Model management:
  - Accepts model name at construction time.
  - Calls `ollama stop <other_models>` before starting to free VRAM.
  - The OllamaClient is built by overriding config["ollama"]["default_model"]
    in memory (no file writes, original config.yaml untouched).

Per-case output:
  - nl_prompt            : the NL string sent to the agent
  - system_prompt_path   : path to prompts/analyst_system.md (recorded, not repeated)
  - actual_ir            : the dict returned by agent.run()
  - raw_llm_response     : the raw string from the LLM (if accessible)
  - scores               : dimension scores from IRScorer
  - total_score          : 0–100
  - pass                 : bool (total >= 80)
  - latency_sec          : wall-clock seconds for agent.run()
  - error                : None or exception string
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

from eval.harness.analyst_scorer import IRScorer

# ── Path setup ────────────────────────────────────────────────────────────────
# Allow imports from project root regardless of where the script is run from.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TEST_CASES_DIR = PROJECT_ROOT / "eval" / "test_cases" / "analyst"
CONFIG_PATH    = PROJECT_ROOT / "config" / "model_config.yaml"


# ── Ollama VRAM management ─────────────────────────────────────────────────────

def _ollama_list_running() -> List[str]:
    """Return list of model names currently loaded in VRAM (via `ollama ps`)."""
    try:
        result = subprocess.run(
            ["ollama", "ps"],
            capture_output=True, text=True, timeout=10
        )
        lines = result.stdout.strip().splitlines()
        running = []
        for line in lines[1:]:   # skip header
            parts = line.split()
            if parts:
                running.append(parts[0])   # first column = model name
        return running
    except Exception:
        return []


def _ollama_stop(model: str) -> None:
    """Unload a model from VRAM."""
    try:
        subprocess.run(
            ["ollama", "stop", model],
            capture_output=True, text=True, timeout=15
        )
        print(f"  [vram] Stopped '{model}' from VRAM.")
    except Exception as e:
        print(f"  [vram] Warning: could not stop '{model}': {e}")


def _ollama_pull_if_needed(model: str) -> bool:
    """Pull model if not available locally. Returns True on success."""
    try:
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True, text=True, timeout=15
        )
        if model.split(":")[0] in result.stdout or model in result.stdout:
            print(f"  [vram] '{model}' already available locally.")
            return True
        print(f"  [vram] Pulling '{model}'...")
        pull = subprocess.run(
            ["ollama", "pull", model],
            timeout=600   # 10 min for large models
        )
        return pull.returncode == 0
    except Exception as e:
        print(f"  [vram] Warning: pull check failed for '{model}': {e}")
        return False


def prepare_model(model: str, stop_others: bool = True) -> None:
    """
    Ensure the target model is ready and optionally unload all other models
    from VRAM to avoid OOM when switching between 7b and 14b.
    """
    print(f"\n{'─'*55}")
    print(f"  Preparing model: {model}")

    if stop_others:
        running = _ollama_list_running()
        for m in running:
            if m != model and m.strip():
                _ollama_stop(m)

    _ollama_pull_if_needed(model)
    print(f"  Model '{model}' is ready.")
    print(f"{'─'*55}\n")


# ── Agent factory ─────────────────────────────────────────────────────────────

def _build_analyst_agent(model: str):
    """
    Construct AnalystAgent with the given model without touching model_config.yaml.
    Overrides config["ollama"]["default_model"] in memory only.
    """
    import yaml
    from src.agents.analyst_agent import AnalystAgent

    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    # In-memory override — file on disk is never modified
    config.setdefault("ollama", {})["default_model"] = model

    return AnalystAgent(config), config


# ── Test case loader ───────────────────────────────────────────────────────────

def load_test_cases(
    category: Optional[str] = None,
    ids: Optional[List[str]] = None,
) -> List[dict]:
    """
    Load all test case JSON files from eval/test_cases/analyst/.
    Optionally filter by category or list of IDs.
    Returns list sorted by category then ID.
    """
    pattern = str(TEST_CASES_DIR / "**" / "*.json")
    files   = sorted(glob.glob(pattern, recursive=True))

    test_cases = []
    for fp in files:
        with open(fp) as f:
            tc = json.load(f)
        tc["_file"] = fp   # internal tracking
        test_cases.append(tc)

    if category:
        test_cases = [tc for tc in test_cases if tc.get("category") == category]

    if ids:
        test_cases = [tc for tc in test_cases if tc.get("id") in ids]

    return test_cases


# ── Single-case runner ────────────────────────────────────────────────────────

def _run_single(
    agent,
    test_case: dict,
    model: str,
    scorer: IRScorer,
    system_prompt_path: str,
) -> dict:
    """
    Run one test case through the analyst agent and return a full result record.
    """
    tc_id      = test_case["id"]
    nl_prompt  = test_case["nl_prompt"]
    actual_ir  = None
    error      = None
    latency    = 0.0
    raw_resp   = None

    print(f"  [{tc_id}] Running...", end=" ", flush=True)
    t0 = time.perf_counter()
    try:
        actual_ir = agent.run(nl_prompt)
        # Try to capture raw response if agent exposes it
        raw_resp  = getattr(agent, "_last_raw_response", None)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        print(f"ERROR")
    latency = time.perf_counter() - t0

    score_result = scorer.score(test_case, actual_ir, error)

    status = "✅ PASS" if score_result["pass"] else "❌ FAIL"
    print(f"{score_result['total']:3d}/100  {status}  ({latency:.1f}s)")

    return {
        # Identification
        "test_id":           tc_id,
        "category":          test_case.get("category"),
        "difficulty":        test_case.get("difficulty"),
        "source":            test_case.get("source"),
        "source_url":        test_case.get("source_url"),
        # Prompt (recorded for analysis/tuning)
        "nl_prompt":         nl_prompt,
        "system_prompt_path": system_prompt_path,
        # Model
        "model":             model,
        # Results
        "actual_ir":         actual_ir,
        "raw_llm_response":  raw_resp,
        # Scores
        "total_score":       score_result["total"],
        "dim_scores":        score_result["dims"],
        "dim_fracs":         score_result["fracs"],
        "score_details":     score_result["details"],
        "pass":              score_result["pass"],
        # Meta
        "latency_sec":       round(latency, 3),
        "error":             error,
    }


# ── Public runner class ────────────────────────────────────────────────────────

class EvalRunner:
    """
    Orchestrates the full evaluation run for one model.

    Usage:
        runner  = EvalRunner(model="qwen2.5:7b", stop_others=True)
        results = runner.run(category="basic")
        runner.save(results, out_dir="eval/reports/")
    """

    def __init__(self, model: str, stop_others: bool = True) -> None:
        self.model        = model
        self.stop_others  = stop_others
        self.scorer       = IRScorer()
        self._agent       = None
        self._config      = None

    def _ensure_agent(self) -> None:
        if self._agent is None:
            prepare_model(self.model, self.stop_others)
            self._agent, self._config = _build_analyst_agent(self.model)

    def run(
        self,
        category: Optional[str] = None,
        ids: Optional[List[str]] = None,
    ) -> List[dict]:
        """
        Run all (optionally filtered) test cases and return results list.
        After calling run(), access self.system_prompt_content for the full
        prompt text that was active during this evaluation.
        """
        self._ensure_agent()

        test_cases = load_test_cases(category=category, ids=ids)
        if not test_cases:
            print("⚠ No test cases found for the given filters.")
            return []

        system_prompt_path = PROJECT_ROOT / "prompts" / "analyst_system.md"

        # Read and store the actual prompt content — so the reporter can embed
        # the exact prompt that was used, not just a path reference.
        try:
            self.system_prompt_content = system_prompt_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            self.system_prompt_content = f"[File not found: {system_prompt_path}]"

        print(f"\n{'='*55}")
        print(f"  Model   : {self.model}")
        print(f"  Cases   : {len(test_cases)}")
        print(f"  System prompt: {system_prompt_path.name} ({len(self.system_prompt_content)} chars)")
        if category:
            print(f"  Category: {category}")
        print(f"{'='*55}")

        results = []
        for tc in test_cases:
            result = _run_single(
                self._agent, tc, self.model, self.scorer, str(system_prompt_path)
            )
            results.append(result)

        self._print_summary(results)
        return results

    @staticmethod
    def _print_summary(results: List[dict]) -> None:
        total   = len(results)
        passed  = sum(1 for r in results if r["pass"])
        avg     = sum(r["total_score"] for r in results) / total if total else 0
        avg_lat = sum(r["latency_sec"] for r in results) / total if total else 0

        print(f"\n{'='*55}")
        print(f"  Summary")
        print(f"  Pass@1  : {passed}/{total} ({100*passed/total:.0f}%)")
        print(f"  Avg score: {avg:.1f}/100")
        print(f"  Avg latency: {avg_lat:.1f}s")
        print()

        # Per-category breakdown
        cats: Dict[str, List[dict]] = {}
        for r in results:
            cats.setdefault(r["category"], []).append(r)
        for cat, rs in sorted(cats.items()):
            p = sum(1 for r in rs if r["pass"])
            a = sum(r["total_score"] for r in rs) / len(rs)
            print(f"    {cat:<15} {p}/{len(rs)} pass  avg={a:.0f}/100")
        print(f"{'='*55}\n")
