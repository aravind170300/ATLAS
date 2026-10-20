"""
eval/run_eval.py
CLI entry point for the evaluation harness — supports Analyst, Coder, and Spatial agents.

Usage:
  # Run analyst agent (default behaviour):
  python eval/run_eval.py --agent analyst --model qwen2.5:7b

  # Run coder agent:
  python eval/run_eval.py --agent coder --model qwen2.5:7b

  # Run spatial agent:
  python eval/run_eval.py --agent spatial --model qwen2.5:7b

  # Run specific test IDs:
  python eval/run_eval.py --agent spatial --model qwen2.5:7b --ids tc01_single_stage tc02_tandem_2stage

  # Keep other models in VRAM:
  python eval/run_eval.py --agent spatial --model qwen2.5:7b --no-stop-others

The script will:
  1. Stop any OTHER models from VRAM (so models don't compete for GPU memory).
  2. Pull the requested model if not already available locally.
  3. Run all test cases (or filtered subset) through the selected agent.
  4. Score each result according to agent-specific dimensions.
  5. Write two files to eval/reports/<agent>/:
       <timestamp>_<model>.json        -- full results for programmatic use
       <timestamp>_<model>_report.md  -- human-readable report with prompts + scores
"""

import argparse
import os
import sys
from pathlib import Path

# -- Ensure project root is in path -------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from eval.harness.reporter import write_json, write_markdown


# -- Argument parsing ----------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the SimPy agent evaluation harness.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--agent", "-a",
        choices=["analyst", "coder", "spatial"],
        default="analyst",
        help="Which agent to evaluate: 'analyst' (NL->IR), 'coder' (IR->SimPy code), or 'spatial' (IR->2D layout). Default: analyst.",
    )
    parser.add_argument(
        "--model", "-m",
        required=True,
        help="Ollama model tag to evaluate. E.g. qwen2.5:7b or qwen2.5:14b",
    )
    parser.add_argument(
        "--category", "-c",
        default=None,
        help="Run only test cases in this category (default: all).",
    )
    parser.add_argument(
        "--ids", "-i",
        nargs="+",
        default=None,
        metavar="TC_ID",
        help="Run only specific test case IDs.",
    )
    parser.add_argument(
        "--out", "-o",
        default=None,
        help="Output directory for report files. Default: eval/reports/<agent>/",
    )
    parser.add_argument(
        "--no-stop-others",
        action="store_true",
        default=False,
        help="Skip unloading other models from VRAM before running.",
    )
    return parser.parse_args()


# -- Main ----------------------------------------------------------------------

def main():
    args = parse_args()

    agent       = args.agent
    model       = args.model
    category    = args.category
    ids         = args.ids
    stop_others = not args.no_stop_others

    # Default output dir is agent-specific subfolder
    out_dir = args.out or str(PROJECT_ROOT / "eval" / "reports" / agent)

    print(f"\n{'=' * 55}")
    print(f"  Evaluation Harness -- {agent.capitalize()} Agent")
    print(f"  Model    : {model}")
    print(f"  Category : {category or 'all'}")
    print(f"  IDs      : {ids or 'all'}")
    print(f"  Output   : {out_dir}")
    print(f"  Stop others from VRAM: {stop_others}")
    print(f"{'=' * 55}\n")

    # -- Dispatch --------------------------------------------------------------
    if agent == "analyst":
        from eval.harness.analyst_runner import EvalRunner
        runner  = EvalRunner(model=model, stop_others=stop_others)
        results = runner.run(category=category, ids=ids)

        if not results:
            print("No results to save.")
            sys.exit(0)

        system_prompt_path    = str(PROJECT_ROOT / "prompts" / "analyst_system.md")
        system_prompt_content = getattr(runner, "system_prompt_content", None)

        json_path = write_json(
            results, out_dir, model, agent_name="analyst",
            system_prompt_content=system_prompt_content,
        )
        md_path = write_markdown(
            results, out_dir, model, agent_name="analyst",
            system_prompt_path=system_prompt_path,
            system_prompt_content=system_prompt_content,
        )

    elif agent == "coder":
        from eval.harness.coder_runner import CoderEvalRunner
        runner  = CoderEvalRunner(model=model, stop_others=stop_others)
        results = runner.run(category=category, ids=ids)

        if not results:
            print("No results to save.")
            sys.exit(0)

        system_prompt_path    = str(PROJECT_ROOT / "prompts" / "coder_system.md")
        system_prompt_content = getattr(runner, "system_prompt_content", None)

        json_path = write_json(
            results, out_dir, model, agent_name="coder",
            system_prompt_content=system_prompt_content,
        )
        md_path = write_markdown(
            results, out_dir, model, agent_name="coder",
            system_prompt_path=system_prompt_path,
            system_prompt_content=system_prompt_content,
        )

    elif agent == "spatial":
        from eval.harness.spatial_runner import SpatialEvalRunner
        runner  = SpatialEvalRunner(model=model, stop_others=stop_others)
        results = runner.run(category=category, ids=ids)

        if not results:
            print("No results to save.")
            sys.exit(0)

        system_prompt_path    = str(PROJECT_ROOT / "prompts" / "spatial_system.md")
        system_prompt_content = getattr(runner, "system_prompt_content", None)

        json_path = write_json(
            results, out_dir, model, agent_name="spatial",
            system_prompt_content=system_prompt_content,
        )
        md_path = write_markdown(
            results, out_dir, model, agent_name="spatial",
            system_prompt_path=system_prompt_path,
            system_prompt_content=system_prompt_content,
        )

    # -- Summary ---------------------------------------------------------------
    passed = sum(1 for r in results if r.get("pass", False))
    avg    = sum(r.get("total_score", 0) for r in results) / len(results)
    thresh = 75 if agent == "spatial" else 80
    print(f"\n  Done.  Pass@1 = {passed}/{len(results)}  |  Mean = {avg:.1f}/100  (pass >= {thresh})")
    print(f"  Report : {md_path}")
    print(f"  Data   : {json_path}")
    print()
    print("  To compare with another model, run:")
    other = "qwen2.5:14b" if "7b" in model else "qwen2.5:7b"
    print(f"    python eval/run_eval.py --agent {agent} --model {other}")
    print()


if __name__ == "__main__":
    main()
