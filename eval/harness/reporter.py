"""
eval/harness/reporter.py
Writes evaluation results to disk in two formats:
  1. JSON  — full detail for programmatic analysis / diff across runs
  2. Markdown — human-readable score table + per-case prompt/IR/code snippet

File naming:  <out_dir>/<YYYYMMDD_HHMMSS>_<model_safe>.{json,md}
              e.g.  eval/reports/analyst/20261001_143022_qwen2.5_7b.json
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


def _safe_model_name(model: str) -> str:
    """Convert 'qwen2.5:7b' -> 'qwen2.5_7b' for use in filenames."""
    return model.replace(":", "_").replace("/", "_").replace(" ", "_")


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ── JSON writer ───────────────────────────────────────────────────────────────

def write_json(
    results: List[dict],
    out_dir: str,
    model: str,
    agent_name: str = "analyst",
    system_prompt_content: Optional[str] = None,
) -> str:
    """Write full results to a JSON file. Returns the file path."""
    os.makedirs(out_dir, exist_ok=True)
    ts   = _timestamp()
    name = f"{ts}_{_safe_model_name(model)}.json"
    path = os.path.join(out_dir, name)

    prompt_key = f"{agent_name}_system_prompt"
    payload = {
        "run_timestamp": ts,
        "agent": agent_name,
        "model": model,
        "total_cases": len(results),
        "passed": sum(1 for r in results if r.get("pass", False)),
        "avg_score": round(sum(r.get("total_score", 0) for r in results) / len(results), 2) if results else 0,
        # Full system prompt stored once at run level — not repeated per case.
        prompt_key: system_prompt_content or "[not recorded]",
        "results": results,
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)

    print(f"  [report] JSON saved: {path}")
    return path


# ── Markdown writer ───────────────────────────────────────────────────────────

def _dim_bar(score: int, max_score: int) -> str:
    """Small ASCII bar for a dimension score."""
    filled = round(10 * score / max_score) if max_score else 0
    return "█" * filled + "░" * (10 - filled)


def write_markdown(
    results: List[dict],
    out_dir: str,
    model: str,
    agent_name: str = "analyst",
    system_prompt_path: Optional[str] = None,
    system_prompt_content: Optional[str] = None,
) -> str:
    """Write a human-readable markdown report. Returns the file path."""
    # Import the correct DIMS dict for this agent
    if agent_name == "coder":
        from eval.harness.coder_scorer import DIMS
    elif agent_name == "spatial":
        from eval.harness.spatial_scorer import DIMS
    else:
        from eval.harness.analyst_scorer import DIMS

    os.makedirs(out_dir, exist_ok=True)
    ts   = _timestamp()
    name = f"{ts}_{_safe_model_name(model)}_report.md"
    path = os.path.join(out_dir, name)

    total_cases = len(results)
    passed      = sum(1 for r in results if r.get("pass", False))
    avg_score   = sum(r.get("total_score", 0) for r in results) / total_cases if total_cases else 0
    avg_latency = sum(r.get("latency_sec", 0.0) for r in results) / total_cases if total_cases else 0
    pass_thresh = 75 if agent_name == "spatial" else 80

    agent_title = agent_name.capitalize()
    default_prompt_path = f"prompts/{agent_name}_system.md"

    lines: List[str] = []
    lines += [
        f"# {agent_title} Agent Evaluation Report",
        f"",
        f"**Model:** `{model}`  ",
        f"**Run:** {ts}  ",
        f"**System prompt file:** `{system_prompt_path or default_prompt_path}`  ",
        f"",
        f"---",
        f"",
        f"## Summary",
        f"",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Total cases | {total_cases} |",
        f"| Pass@1 (>={pass_thresh}/100) | **{passed}/{total_cases}** ({100*passed/total_cases:.0f}%) |",
        f"| Mean score | **{avg_score:.1f} / 100** |",
        f"| Mean latency | {avg_latency:.1f} s |",
        f"",
    ]

    # Per-category summary
    cats: Dict[str, List[dict]] = {}
    for r in results:
        cats.setdefault(r.get("category", "unknown"), []).append(r)

    lines += ["## Category Breakdown", "", "| Category | Pass | Avg Score |", "|----------|------|-----------|"]
    for cat, rs in sorted(cats.items()):
        p = sum(1 for r in rs if r.get("pass", False))
        a = sum(r.get("total_score", 0) for r in rs) / len(rs)
        lines.append(f"| {cat} | {p}/{len(rs)} | {a:.1f} |")
    lines += [""]

    # System prompt (full content, once at run level)
    prompt_file = f"prompts/{agent_name}_system.md"
    lines += [
        "---",
        "",
        f"## {agent_title} System Prompt",
        "",
        f"> This is the exact `{prompt_file}` that was active during this run.",
        "> Changing this file and re-running is how you tune the agent.",
        "",
    ]
    if system_prompt_content:
        lines += [
            "```markdown",
            system_prompt_content.rstrip(),
            "```",
            "",
        ]
    else:
        lines += [
            f"*Content not captured. Read manually from `{system_prompt_path or prompt_file}`.*",
            "",
        ]
    lines += [""]

    # Score table — dynamic columns from DIMS
    dim_names = list(DIMS.keys())
    short_names = [d[:8] for d in dim_names]  # abbreviated headers
    header = "| # | ID | Category | Diff | Score | Pass | Latency | " + " | ".join(short_names) + " |"
    sep    = "|---|-----|---------|------|-------|------|---------|" + "|".join(["------"] * len(dim_names)) + "|"
    lines += ["## Score Table", "", header, sep]
    for i, r in enumerate(results, 1):
        ds = r.get("dim_scores", {})
        status = "OK" if r.get("pass", False) else "--"
        dim_vals = " | ".join(str(ds.get(d, 0)) for d in dim_names)
        lines.append(
            f"| {i} | `{r['test_id']}` | {r.get('category', '-')} | {r.get('difficulty', '-')} "
            f"| **{r.get('total_score', 0)}** | {status} | {r.get('latency_sec', 0.0):.1f}s "
            f"| {dim_vals} |"
        )
    lines += [""]

    # Per-case detail
    lines += ["---", "", "## Per-Case Details", ""]

    for r in results:
        status = "✅ PASS" if r.get("pass", False) else "❌ FAIL"
        lines += [
            f"### `{r['test_id']}` — {r.get('total_score', 0)}/100 {status}",
            f"",
            f"**Difficulty:** {r.get('difficulty', '—')}  ",
            f"**Latency:** {r.get('latency_sec', 0.0):.2f}s  ",
        ]

        if agent_name == "spatial":
            desc = r.get("topology_descriptor", {})
            lines += [
                f"**Description:** {r.get('description', '—')}  ",
                f"**Detected Layout:** `{desc.get('layout_type', 'unknown')}`  ",
                f"**Flow Direction:** `{desc.get('flow_direction', 'unknown')}`  ",
                f"**Source:** `{desc.get('_source', 'unknown')}` (Fallback: `{desc.get('_is_fallback', False)}`)  ",
                f"",
            ]
        elif agent_name == "coder":
            lines += [
                f"**Description:** {r.get('description', '—')}  ",
                f"",
            ]
        else:
            if r.get("nl_prompt"):
                lines += [
                    f"**NL Prompt sent to agent:**",
                    f"```",
                    r.get("nl_prompt", ""),
                    f"```",
                    f"",
                ]

        # Score bar
        ds = r.get("dim_scores", {})
        lines += ["**Dimension scores:**", ""]
        lines += ["| Dimension | Score | Max | Bar |", "|-----------|-------|-----|-----|"]
        for dim, max_pts in DIMS.items():
            pts = ds.get(dim, 0)
            bar = _dim_bar(pts, max_pts)
            lines.append(f"| {dim} | {pts} | {max_pts} | `{bar}` |")
        lines += [""]

        if r.get("error"):
            lines += [f"**Error:** `{r['error'][:300]}`", ""]

        # Output snippet
        if agent_name == "spatial":
            desc = r.get("topology_descriptor")
            if desc:
                lines += [
                    "**Topology Descriptor:**",
                    "```json",
                    json.dumps(desc, indent=2),
                    "```",
                    "",
                ]
            df_records = r.get("event_position_df", [])
            if df_records:
                snippet = json.dumps(df_records[:8], indent=2)
                if len(df_records) > 8:
                    snippet += f"\n... ({len(df_records) - 8} more rows truncated)"
                lines += [
                    f"**Event Position DF ({len(df_records)} events):**",
                    "```json",
                    snippet,
                    "```",
                    "",
                ]
        elif agent_name == "coder":
            code = r.get("code") or r.get("actual_code")
            if code:
                snippet = code
                if len(snippet) > 2000:
                    snippet = snippet[:2000] + "\n... (truncated)"
                lines += [
                    "**SimPy Code generated:**",
                    "```python",
                    snippet,
                    "```",
                    "",
                ]
        else:
            actual = r.get("actual_ir")
            if actual:
                snippet = json.dumps(actual, indent=2)
                if len(snippet) > 2000:
                    snippet = snippet[:2000] + "\n... (truncated)"
                lines += [
                    "**Actual IR returned:**",
                    "```json",
                    snippet,
                    "```",
                    "",
                ]

        # Score details (failures only)
        details = r.get("score_details", {})
        failures = []
        for dim, detail in details.items():
            if isinstance(detail, dict):
                for k, v in detail.items():
                    if isinstance(v, dict) and v.get("pass") is False:
                        failures.append(f"  - `{dim}.{k}`: expected `{v.get('expected')}`, got `{v.get('actual')}`")
        if failures:
            lines += ["**Failed checks:**", ""] + failures + [""]

        lines += ["---", ""]

    content = "\n".join(lines)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"  [report] Markdown saved: {path}")
    return path
