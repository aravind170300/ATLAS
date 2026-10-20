"""
Agent 1: System Analyst Agent
Responsibility: Natural Language → Simulation Intermediate Representation (IR JSON)

Designed for small local models (qwen2.5:7b) that need an explicit JSON template
in the user message — not just system-prompt instructions.

Retry strategy (3 attempts):
  1. Template injection: embed a fill-in JSON skeleton in the user message
  2. Minimal schema: ask for bare-minimum fields only
  3. Fallback: return a warning-labelled mock IR rather than crashing the pipeline
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict

from src.engine.prompt_loader import PromptLoader
from src.engine.llm_client import get_llm_client


# ── JSON Template the model fills in ─────────────────────────────────────────
# Shown verbatim in the user message so the model can't miss the structure.
_IR_TEMPLATE = {
    "system_name": "<concise system name>",
    "description": "<one sentence description>",
    "entities": {
        "name": "<entity type e.g. Customer / Patient / Part>",
        "icon": "<single emoji e.g. 🤒 for patient, 👤 for customer, 📦 for part>",
        "arrival_distribution": "<exponential|uniform|constant|triangular|normal>",
        "arrival_params": {"mean_interarrival": 2.0}
    },
    "resources": [
        {
            "name": "<resource_name e.g. servers or machines>",
            "label": "<singular label e.g. server or machine>",
            "icon": "<single emoji e.g. 👩‍⚕️, 👨‍⚕️, 🤖, ⚙️, 💳, 👨‍🏭>",
            "capacity": "<integer number of parallel servers e.g. 1 or 2>",
            "type": "standard"
        }
    ],
    "stages": [
        {
            "stage_id": "<unique_id e.g. stage_service or stage_drilling>",
            "name": "<stage name e.g. Service or Drilling>",
            "resource": "<resource name from resources list>",
            "queue_direction": "left",
            "service_distribution": "<exponential|uniform|constant|triangular|normal>",
            "service_params": {"mean": "<service_mean_from_prompt>"},
            "next_stages": [],
            "routing_probabilities": []
        }
    ],
    "simulation_config": {
        "duration": 500.0,
        "time_unit": "minutes",
        "warm_up_period": 50.0,
        "random_seed": 42
    }
}


class AnalystAgent:
    """
    Ingests natural-language industrial descriptions and produces a validated
    SimulationSpecificationIR JSON object.

    Input:  str  — raw user prompt
    Output: dict — simulation_ir conforming to schema/simulation_ir.json
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.llm    = get_llm_client(config)
        self.temperature = (
            config.get("ollama", {}).get("temperatures", {}).get("analyst", 0.1)
        )
        self.prompt_loader  = PromptLoader()
        self._system_prompt = self.prompt_loader.load("analyst_system")

    # ── Public API ─────────────────────────────────────────────────────────────

    def run(self, user_prompt: str) -> Dict[str, Any]:
        """
        Extract a SimulationSpecificationIR from the user prompt.

        Retries up to 3 times with progressively simpler prompts.
        Returns a mock IR (rather than crashing) if all attempts fail.
        """
        if not self.llm.is_available():
            return self._mock_ir(user_prompt, reason="Ollama not running — start with: ollama serve")

        last_error = ""
        raw_output = ""
        self._last_raw_response = ""

        # ── Attempt 1: Template-injection prompt ──────────────────────────────
        try:
            raw_output = self._call_llm_template(user_prompt)
            self._last_raw_response = raw_output
            ir = self.llm.extract_json(raw_output)
            ir = self._repair_ir(ir, user_prompt)   # fill in missing defaults
            self._validate_ir(ir)
            return ir
        except Exception as e:
            last_error = str(e)

        # ── Attempt 2: Minimal prompt (bare essentials only) ──────────────────
        try:
            raw_output = self._call_llm_minimal(user_prompt)
            self._last_raw_response = raw_output
            ir = self.llm.extract_json(raw_output)
            ir = self._repair_ir(ir, user_prompt)
            self._validate_ir(ir)
            return ir
        except Exception as e:
            last_error = str(e)

        # ── Attempt 3: Direct template fill (model just replaces placeholders) ─
        try:
            raw_output = self._call_llm_direct_fill(user_prompt)
            self._last_raw_response = raw_output
            ir = self.llm.extract_json(raw_output)
            ir = self._repair_ir(ir, user_prompt)
            self._validate_ir(ir)
            return ir
        except Exception as e:
            last_error = str(e)

        # ── All attempts failed — return labelled fallback IR ─────────────────
        fallback = self._mock_ir(
            user_prompt,
            reason=f"LLM failed after 3 attempts. Last error: {last_error[:200]}"
        )
        fallback["_llm_raw_output"] = raw_output[:500]  # capture for debug
        return fallback

    # ── Prompt Strategies ─────────────────────────────────────────────────────

    def _call_llm_template(self, user_prompt: str) -> str:
        """
        Strategy 1 (best): Embed the full JSON template so the model fills it in.
        Works well for qwen2.5:7b because it sees the exact output structure.
        """
        template_str = json.dumps(_IR_TEMPLATE, indent=2)
        user_message = f"""Fill in this JSON template based on the system description below.
Replace every value in angle brackets <...> with the correct value.
Keep ALL keys exactly as shown. Output ONLY the completed JSON. No prose.

## System Description
{user_prompt}

## JSON Template to Fill In
{template_str}"""
        return self.llm.chat(
            system_prompt=self._system_prompt,
            user_message=user_message,
            temperature=self.temperature,
        )

    def _call_llm_minimal(self, user_prompt: str) -> str:
        """
        Strategy 2: Ask for only the 5 essential fields to maximize compliance.
        """
        user_message = f"""Extract simulation parameters from this description and return a JSON object.

Description: {user_prompt}

Required JSON structure (output ONLY this JSON, nothing else):
{{
  "system_name": "...",
  "description": "...",
  "entities": {{
    "name": "...",
    "arrival_distribution": "exponential",
    "arrival_params": {{"mean_interarrival": 2.0}}
  }},
  "resources": [
    {{"name": "servers", "label": "server", "capacity": 1, "type": "standard"}}
  ],
  "stages": [
    {{
      "stage_id": "stage_1",
      "name": "Service",
      "resource": "servers",
      "queue_direction": "left",
      "service_distribution": "exponential",
      "service_params": {{"mean": 1.5}},
      "next_stages": [],
      "routing_probabilities": []
    }}
  ],
  "simulation_config": {{
    "duration": 500.0,
    "time_unit": "minutes",
    "warm_up_period": 50.0,
    "random_seed": 42
  }}
}}"""
        return self.llm.chat(
            system_prompt="You extract JSON from system descriptions. Output only valid JSON.",
            user_message=user_message,
            temperature=0.0,   # zero temp for deterministic extraction
        )

    def _call_llm_direct_fill(self, user_prompt: str) -> str:
        """
        Strategy 3 (last resort): Give model a pre-filled template and ask for
        only the values that need changing. This almost always produces valid JSON.
        """
        # Build a sensible default and ask model to correct the values
        default = self._mock_ir(user_prompt)
        default.pop("_stub", None)
        default.pop("_stub_reason", None)
        default["system_name"] = "System"
        default["description"] = user_prompt[:100]
        default_str = json.dumps(default, indent=2)

        user_message = f"""Here is a JSON template for a simulation system.
Correct the values to match this description: "{user_prompt}"

Update system_name, description, entity name, arrival rate, resource capacities,
stage names, and service times. Keep the JSON structure exactly as shown.
Output ONLY the corrected JSON.

{default_str}"""
        return self.llm.chat(
            system_prompt="You are a JSON editor. Output only valid JSON.",
            user_message=user_message,
            temperature=0.0,
        )

    # ── IR Repair: Fill Missing Fields with Defaults ──────────────────────────

    def _repair_ir(self, ir: Dict[str, Any], user_prompt: str) -> Dict[str, Any]:
        """
        Lenient repair: fill in any missing required fields with sensible defaults
        rather than immediately rejecting the response.
        """
        ir.setdefault("system_name", self._infer_system_name(user_prompt))
        ir.setdefault("description", user_prompt[:120])

        # Infer contextual emojis for domain
        default_entity_icon, default_res_map = self._infer_contextual_emojis(ir, user_prompt)

        # Repair entities
        if "entities" not in ir:
            ir["entities"] = {
                "name": "Customer",
                "icon": default_entity_icon,
                "arrival_distribution": "exponential",
                "arrival_params": {"mean_interarrival": 2.0},
            }
        else:
            e = ir["entities"]
            e.setdefault("name", "Customer")
            e.setdefault("icon", default_entity_icon)
            e.setdefault("arrival_distribution", "exponential")
            e.setdefault("arrival_params", {"mean_interarrival": 2.0})

        # Repair resources
        if not ir.get("resources"):
            ir["resources"] = [
                {"name": "servers", "label": "server", "icon": default_res_map.get("servers", "⚙️"), "capacity": 1, "type": "standard"}
            ]
        else:
            for r in ir["resources"]:
                r.setdefault("label", r.get("name", "server"))
                cap = r.get("capacity", 1)
                try:
                    r["capacity"] = max(1, int(cap))
                except (ValueError, TypeError):
                    r["capacity"] = 1
                r.setdefault("type", "standard")
                if "icon" not in r or not r["icon"]:
                    r_name_lower = r.get("name", "").lower()
                    matched_icon = next((v for k, v in default_res_map.items() if k in r_name_lower), default_res_map.get("servers", "⚙️"))
                    r["icon"] = matched_icon

        # Check if user prompt explicitly specifies parallel server count (e.g. M/M/2, 2 parallel servers)
        prompt_lower = user_prompt.lower()
        mm_match = re.search(r'\bm/m/(\d+)\b', prompt_lower)
        if mm_match:
            explicit_cap = int(mm_match.group(1))
            if ir.get("resources") and len(ir["resources"]) == 1:
                ir["resources"][0]["capacity"] = explicit_cap
        elif re.search(r'\b2\s+(?:parallel\s+)?(?:servers|workstations|nurses|tellers|physicians|doctors|machines)\b', prompt_lower):
            if ir.get("resources") and len(ir["resources"]) == 1 and ir["resources"][0].get("capacity", 1) == 1:
                ir["resources"][0]["capacity"] = 2
        elif re.search(r'\b3\s+(?:parallel\s+)?(?:servers|workstations|nurses|tellers|physicians|doctors|machines)\b', prompt_lower):
            if ir.get("resources") and len(ir["resources"]) == 1 and ir["resources"][0].get("capacity", 1) == 1:
                ir["resources"][0]["capacity"] = 3

        # Check if user prompt mentions machine breakdowns and repair
        if any(w in prompt_lower for w in ["break down", "breakdown", "failures of", "repairman", "mttf"]):
            for r in ir.get("resources", []):
                if any(k in r.get("name", "").lower() for k in ["machine", "cnc", "lathe", "station", "workstation"]):
                    r["type"] = "preemptive"
                    if "breakdown" not in r or not isinstance(r.get("breakdown"), dict):
                        mttf_match = re.search(r'(?:mttf|failures|between failures)\s*(?:of)?\s*(\d+(?:\.\d+)?)', prompt_lower)
                        mttf = float(mttf_match.group(1)) if mttf_match else 300.0
                        repair_match = re.search(r'(?:fix|repair)\s*(?:each broken machine in|takes|in)?\s*(?:exactly)?\s*(\d+(?:\.\d+)?)', prompt_lower)
                        rep_time = float(repair_match.group(1)) if repair_match else 30.0
                        r["breakdown"] = {
                            "mean_time_to_failure": mttf,
                            "repair_distribution": "constant",
                            "repair_time": rep_time,
                            "repairman_capacity": 1
                        }

        # Repair stages
        if not ir.get("stages"):
            ir["stages"] = [
                {
                    "stage_id": "stage_service",
                    "name": "Service",
                    "resource": ir["resources"][0]["name"],
                    "queue_direction": "left",
                    "service_distribution": "exponential",
                    "service_params": {"mean": 1.5},
                    "next_stages": [],
                    "routing_probabilities": [],
                }
            ]
        else:
            for i, s in enumerate(ir["stages"]):
                s.setdefault("stage_id", f"stage_{i+1}")
                s.setdefault("resource", ir["resources"][0]["name"] if ir["resources"] else "servers")
                s.setdefault("queue_direction", "left")
                s.setdefault("service_distribution", "exponential")
                s.setdefault("service_params", {"mean": 1.5})
                s.setdefault("next_stages", [])
                s.setdefault("routing_probabilities", [])
                # If stage has 1 next stage and routing_probabilities is empty, default to [1.0]
                if s["next_stages"] and (not s.get("routing_probabilities") or len(s["routing_probabilities"]) != len(s["next_stages"])):
                    if len(s["next_stages"]) == 1:
                        s["routing_probabilities"] = [1.0]

        # Repair simulation_config
        if "simulation_config" not in ir:
            ir["simulation_config"] = {
                "duration": 500.0, "time_unit": "minutes",
                "warm_up_period": 50.0, "random_seed": 42,
            }
        else:
            cfg = ir["simulation_config"]
            cfg.setdefault("duration", 500.0)
            cfg.setdefault("time_unit", "minutes")
            cfg.setdefault("warm_up_period", 50.0)
            cfg.setdefault("random_seed", 42)

        # Stability warnings
        self._add_stability_warnings(ir)

        return ir

    # ── Validation (post-repair) ──────────────────────────────────────────────

    def _validate_ir(self, ir: Dict[str, Any]) -> None:
        """
        Validate after repair. Only hard-fails on things repair can't fix.
        """
        required = ["system_name", "entities", "resources", "stages", "simulation_config"]
        missing = [k for k in required if k not in ir]
        if missing:
            raise ValueError(f"IR still missing after repair: {missing}")

        if not ir.get("stages"):
            raise ValueError("IR has no stages — cannot build simulation.")

        for stage in ir["stages"]:
            for field in ["stage_id", "name", "resource"]:
                if not stage.get(field):
                    raise ValueError(f"Stage missing required field: '{field}'")

    def _add_stability_warnings(self, ir: Dict[str, Any]) -> None:
        """Add ρ ≥ 1.0 stability warnings to the IR (non-fatal)."""
        try:
            arr = ir.get("entities", {}).get("arrival_params", {})
            mean_iat = arr.get("mean_interarrival")
            if not mean_iat and "min" in arr and "max" in arr:
                try:
                    mean_iat = (float(arr["min"]) + float(arr["max"])) / 2.0
                except (ValueError, TypeError):
                    pass
            if not mean_iat:
                return
            lam = 1.0 / mean_iat
            res_map = {r["name"]: r.get("capacity", 1) for r in ir.get("resources", [])}
            for stage in ir.get("stages", []):
                svc = stage.get("service_params", {})
                mean_svc = svc.get("mean") or svc.get("value")
                if not mean_svc and "min" in svc and "max" in svc:
                    try:
                        mean_svc = (float(svc["min"]) + float(svc["max"])) / 2.0
                    except (ValueError, TypeError):
                        pass
                if mean_svc:
                    mu  = 1.0 / float(mean_svc)
                    c   = res_map.get(stage.get("resource", ""), 1)
                    rho = lam / (c * mu)
                    if rho >= 1.0:
                        ir.setdefault("warnings", []).append(
                            f"Stage '{stage['name']}' is unstable: ρ = {rho:.3f} ≥ 1.0"
                        )
        except Exception:
            pass

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _infer_system_name(self, prompt: str) -> str:
        """Extract a plausible system name from the first sentence of the prompt."""
        first_sentence = prompt.split(".")[0][:60]
        return first_sentence.strip().title() if first_sentence else "Simulation System"

    def _mock_ir(self, user_prompt: str, reason: str = "") -> Dict[str, Any]:
        """Return a labelled fallback IR — never crashes the pipeline."""
        return {
            "system_name": "Fallback M/M/1 Queue",
            "description": f"Auto-generated fallback. {reason}",
            "entities": {
                "name": "Customer",
                "arrival_distribution": "exponential",
                "arrival_params": {"mean_interarrival": 2.0},
            },
            "resources": [
                {"name": "servers", "label": "server", "capacity": 1, "type": "standard"}
            ],
            "stages": [
                {
                    "stage_id": "stage_service",
                    "name": "Service",
                    "resource": "servers",
                    "queue_direction": "left",
                    "service_distribution": "exponential",
                    "service_params": {"mean": 1.5},
                    "next_stages": [],
                    "routing_probabilities": [],
                }
            ],
            "simulation_config": {
                "duration": 500.0,
                "time_unit": "minutes",
                "warm_up_period": 50.0,
                "random_seed": 42,
            },
            "_stub": True,
            "_stub_reason": reason,
        }

    def _infer_contextual_emojis(self, ir: Dict[str, Any], user_prompt: str) -> tuple[str, Dict[str, str]]:
        """Infer domain-specific emojis for entities and resources based on context."""
        text = (ir.get("system_name", "") + " " + ir.get("description", "") + " " + user_prompt).lower()

        # Healthcare / Hospital
        if any(k in text for k in ["hospital", "clinic", "patient", "triage", "doctor", "nurse", "er", "emergency", "health", "medical", "physician"]):
            return "🤒", {
                "nurse": "👩‍⚕️", "triage": "👩‍⚕️", "doctor": "👨‍⚕️",
                "physician": "👨‍⚕️", "specialist": "🩺", "servers": "👩‍⚕️"
            }
        # Manufacturing / Factory / Assembly
        elif any(k in text for k in ["manufacturing", "factory", "machining", "cnc", "workpiece", "assembly", "inspection", "conveyor", "part", "drill", "lathe", "tool", "production"]):
            return "📦", {
                "machine": "⚙️", "cnc": "⚙️", "operator": "👨‍🏭",
                "robot": "🤖", "inspection": "🔍", "servers": "⚙️"
            }
        # Bank / Financial / Retail / Service
        elif any(k in text for k in ["bank", "teller", "atm", "cashier", "checkout", "store", "shop", "retail", "customer"]):
            return "👤", {
                "teller": "💳", "cashier": "💳", "clerk": "🛎️",
                "advisor": "💼", "servers": "💳"
            }
        # Transport / Airport / Port
        elif any(k in text for k in ["airport", "flight", "plane", "passenger", "cargo", "security", "gate", "luggage", "port", "ship"]):
            return "🧳", {
                "security": "👮", "gate": "✈️", "agent": "🧑‍✈️",
                "berth": "🚢", "servers": "👮"
            }
        # Restaurant / Food
        elif any(k in text for k in ["restaurant", "cafe", "kitchen", "chef", "food", "barista", "cook", "order", "table"]):
            return "🍽️", {
                "chef": "🧑‍🍳", "cook": "🧑‍🍳", "barista": "☕",
                "waiter": "💁", "servers": "🧑‍🍳"
            }
        else:
            return "👤", {"servers": "⚙️"}
