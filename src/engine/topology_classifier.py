"""
Topology Classifier — Tier 2 Spatial Agent component.

Classifies a simulation IR's stage DAG into a structured TopologyDescriptor
using the LLM. Falls back to pure rule-based detection if the LLM is
unavailable or returns unparseable output.

TopologyDescriptor schema:
    {
        "layout_type": "linear" | "fork_join" | "loop" | "parallel_independent",
        "lanes": [
            {"role": "entry"|"parallel"|"exit"|"loop_back"|"main",
             "stage_ids": ["stage_id_1", ...]}
        ],
        "flow_direction": "left_to_right",
        "has_rework": bool,
        "n_parallel_branches": int
    }
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
#  Constants                                                                   #
# --------------------------------------------------------------------------- #

_SYSTEM_PROMPT_PATH = Path(__file__).parent.parent.parent / "prompts" / "spatial_system.md"

_VALID_LAYOUT_TYPES = {"linear", "fork_join", "loop", "parallel_independent"}
_VALID_ROLES        = {"entry", "parallel", "exit", "loop_back", "main"}


# --------------------------------------------------------------------------- #
#  TopologyClassifier                                                          #
# --------------------------------------------------------------------------- #

class TopologyClassifier:
    """
    Classifies a stage routing DAG into a TopologyDescriptor.

    Strategy:
        1. Try the LLM (qwen2.5:7b via OllamaClient).
        2. Validate the JSON output against the TopologyDescriptor schema.
        3. On any failure (LLM offline, bad JSON, schema mismatch),
           fall back to the rule-based classifier.

    Usage::

        classifier = TopologyClassifier(config, llm_client)
        descriptor = classifier.classify(simulation_ir)
    """

    def __init__(self, config: Dict[str, Any], llm_client: Any) -> None:
        self.config = config
        self.llm    = llm_client
        self._system_prompt: Optional[str] = None

    # ── Public API ──────────────────────────────────────────────────────────

    def classify(self, simulation_ir: Dict[str, Any]) -> Dict[str, Any]:
        """
        Classify stage routing topology.

        Args:
            simulation_ir: Full simulation IR dict (must contain "stages").

        Returns:
            A validated TopologyDescriptor dict. Always succeeds — falls
            back to rule-based classification on any LLM error.
        """
        stages: List[Dict] = simulation_ir.get("stages", [])

        if not stages:
            return self._minimal_descriptor("linear", stages)

        # Fast-path: single stage is always linear
        if len(stages) == 1:
            return self._minimal_descriptor("linear", stages)

        # Try LLM classification first
        descriptor = self._classify_via_llm(stages)
        if descriptor is not None:
            logger.info(
                "[TopologyClassifier] LLM classified topology as '%s'.",
                descriptor.get("layout_type"),
            )
            return descriptor

        # Fall back to rule-based
        logger.warning(
            "[TopologyClassifier] LLM classification failed; using rule-based fallback."
        )
        return self._classify_rule_based(stages)

    # ── LLM Classification ──────────────────────────────────────────────────

    def _classify_via_llm(self, stages: List[Dict]) -> Optional[Dict[str, Any]]:
        """Call the LLM and parse the TopologyDescriptor JSON. Returns None on failure."""
        if not self.llm.is_available():
            logger.warning("[TopologyClassifier] LLM unavailable; skipping LLM classification.")
            return None

        system_prompt = self._get_system_prompt()
        if system_prompt is None:
            return None

        user_message = self._build_user_message(stages)

        try:
            raw = self.llm.chat(system_prompt, user_message, temperature=0.1)
            descriptor = self.llm.extract_json(raw)
            return self._validate_descriptor(descriptor, stages)
        except Exception as exc:
            logger.warning("[TopologyClassifier] LLM path failed: %s", exc)
            return None

    def _get_system_prompt(self) -> Optional[str]:
        """Load spatial_system.md from disk (cached after first load)."""
        if self._system_prompt is not None:
            return self._system_prompt
        try:
            self._system_prompt = _SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
            return self._system_prompt
        except FileNotFoundError:
            logger.warning(
                "[TopologyClassifier] spatial_system.md not found at %s.",
                _SYSTEM_PROMPT_PATH,
            )
            return None

    def _build_user_message(self, stages: List[Dict]) -> str:
        """Serialize the stage routing graph as a compact summary for the LLM."""
        lines = ["Classify the topology of this simulation's stage routing graph.", ""]
        lines.append("Stages:")
        for s in stages:
            nexts = s.get("next_stages", [])
            probs = s.get("routing_probabilities", [])
            if nexts:
                routing_parts = []
                for ns, p in zip(nexts, probs if probs else [1.0] * len(nexts)):
                    routing_parts.append(f"{ns} ({int(p*100)}%)")
                lines.append(
                    f"  - {s['stage_id']} (\"{s.get('name','')}\") → {', '.join(routing_parts)}"
                )
            else:
                lines.append(f"  - {s['stage_id']} (\"{s.get('name','')}\") → EXIT")
        lines.append("")
        lines.append("Output ONLY the TopologyDescriptor JSON. No explanation.")
        return "\n".join(lines)

    # ── Descriptor Validation ───────────────────────────────────────────────

    def _validate_descriptor(
        self, descriptor: Dict[str, Any], stages: List[Dict]
    ) -> Optional[Dict[str, Any]]:
        """
        Ensure the LLM's output is a valid TopologyDescriptor.
        Returns None if it fails any structural check.
        """
        # Required top-level fields
        if "layout_type" not in descriptor or "lanes" not in descriptor:
            logger.warning("[TopologyClassifier] Descriptor missing required fields.")
            return None

        # Valid layout type
        if descriptor["layout_type"] not in _VALID_LAYOUT_TYPES:
            logger.warning(
                "[TopologyClassifier] Unknown layout_type '%s'.", descriptor["layout_type"]
            )
            return None

        # All lanes must be dicts with 'role' and 'stage_ids'
        all_classified_ids: List[str] = []
        for lane in descriptor["lanes"]:
            if not isinstance(lane, dict):
                return None
            if "role" not in lane or "stage_ids" not in lane:
                return None
            if lane["role"] not in _VALID_ROLES:
                logger.warning("[TopologyClassifier] Unknown lane role '%s'.", lane["role"])
                return None
            all_classified_ids.extend(lane["stage_ids"])

        # All stage_ids from the IR must appear in at least one lane
        known_ids = {s["stage_id"] for s in stages}
        # Allow loop_back lanes to reference stage_ids already in main lane
        unique_classified = set(all_classified_ids)
        missing = known_ids - unique_classified
        if missing:
            logger.warning(
                "[TopologyClassifier] Descriptor missing stage_ids: %s.", missing
            )
            return None

        # Ensure required default fields are present
        descriptor.setdefault("flow_direction", "left_to_right")
        descriptor.setdefault("has_rework", False)
        descriptor.setdefault("n_parallel_branches", 0)
        descriptor["_source"] = "llm"
        descriptor["_is_fallback"] = False

        return descriptor

    # ── Rule-Based Fallback ─────────────────────────────────────────────────

    def _classify_rule_based(self, stages: List[Dict]) -> Dict[str, Any]:
        """
        Deterministic topology detection without LLM.

        Priority:
            1. Loop detection (any next_stage references an earlier stage_id)
            2. Fork detection (any stage has > 1 next_stage)
            3. Default to linear
        """
        all_ids = [s["stage_id"] for s in stages]
        id_to_index = {sid: i for i, sid in enumerate(all_ids)}

        # Check for loops (any forward reference to an earlier stage)
        has_loop = False
        loop_back_ids: List[str] = []
        for s in stages:
            idx = id_to_index[s["stage_id"]]
            for ns in s.get("next_stages", []):
                if ns in id_to_index and id_to_index[ns] <= idx:
                    has_loop = True
                    if ns not in loop_back_ids:
                        loop_back_ids.append(ns)

        if has_loop:
            main_ids = all_ids  # include all stages in the main path
            lanes = [{"role": "main", "stage_ids": main_ids}]
            if loop_back_ids:
                lanes.append({"role": "loop_back", "stage_ids": loop_back_ids})
            return {
                "layout_type": "loop",
                "lanes": lanes,
                "flow_direction": "left_to_right",
                "has_rework": True,
                "n_parallel_branches": 0,
                "_source": "rule_based",
                "_is_fallback": True,
            }

        # Check for fork (any stage has >1 next_stage)
        fork_stages  = [s for s in stages if len(s.get("next_stages", [])) > 1]
        has_fork = bool(fork_stages)

        if has_fork:
            return self._build_fork_join_descriptor(stages, id_to_index)

        # Default: linear
        return self._minimal_descriptor("linear", stages)

    def _build_fork_join_descriptor(
        self, stages: List[Dict], id_to_index: Dict[str, int]
    ) -> Dict[str, Any]:
        """
        Build a fork_join descriptor by identifying entry, parallel, and exit stages.
        """
        all_ids = [s["stage_id"] for s in stages]
        stage_map = {s["stage_id"]: s for s in stages}

        # Stages with >1 outgoing edge → fork points
        fork_ids = {s["stage_id"] for s in stages if len(s.get("next_stages", [])) > 1}

        # Stages that are the target of multiple incoming edges → join points
        incoming_count: Dict[str, int] = {sid: 0 for sid in all_ids}
        for s in stages:
            for ns in s.get("next_stages", []):
                if ns in incoming_count:
                    incoming_count[ns] += 1
        join_ids = {sid for sid, cnt in incoming_count.items() if cnt > 1}

        # Entry stages: before any fork
        entry_ids   = [sid for sid in all_ids if sid in fork_ids or (
                        incoming_count.get(sid, 0) < 1 and sid not in join_ids
                        and all(sid not in s.get("next_stages", []) for s in stages))]

        # Parallel stages: directly reached from a fork point
        parallel_ids_sets: Dict[str, List[str]] = {}
        for fid in fork_ids:
            for ns in stage_map[fid].get("next_stages", []):
                if ns not in join_ids:
                    parallel_ids_sets.setdefault(fid, []).append(ns)

        all_parallel_ids = [sid for group in parallel_ids_sets.values() for sid in group]

        # Exit stages: at or after any join point
        exit_ids = [sid for sid in all_ids if sid in join_ids]

        # Any stage not categorised goes into the main entry group
        categorised = set(all_parallel_ids + exit_ids + list(fork_ids))
        uncategorised = [sid for sid in all_ids if sid not in categorised]

        lanes = []
        # Entry + fork point
        entry_group = uncategorised + list(fork_ids)
        entry_group_ordered = [sid for sid in all_ids if sid in set(entry_group)]
        if entry_group_ordered:
            lanes.append({"role": "entry", "stage_ids": entry_group_ordered})

        # Parallel branches (one lane per branch)
        for sid in all_parallel_ids:
            lanes.append({"role": "parallel", "stage_ids": [sid]})

        # Exit/join stages
        if exit_ids:
            exit_ordered = [sid for sid in all_ids if sid in set(exit_ids)]
            lanes.append({"role": "exit", "stage_ids": exit_ordered})

        n_parallel = len(all_parallel_ids)

        return {
            "layout_type": "fork_join",
            "lanes": lanes,
            "flow_direction": "left_to_right",
            "has_rework": False,
            "n_parallel_branches": n_parallel,
            "_source": "rule_based",
            "_is_fallback": True,
        }

    # ── Helpers ─────────────────────────────────────────────────────────────

    def _minimal_descriptor(
        self, layout_type: str, stages: List[Dict]
    ) -> Dict[str, Any]:
        """Build the simplest valid descriptor for linear topologies."""
        all_ids = [s["stage_id"] for s in stages]
        return {
            "layout_type": layout_type,
            "lanes": [{"role": "main", "stage_ids": all_ids}],
            "flow_direction": "left_to_right",
            "has_rework": False,
            "n_parallel_branches": 0,
            "_source": "deterministic_single_stage" if len(stages) <= 1 else "rule_based",
            "_is_fallback": False if len(stages) <= 1 else True,
        }
