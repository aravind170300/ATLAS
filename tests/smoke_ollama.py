"""
Smoke test for Ollama LLM integration — run directly with: python test_ollama_smoke.py
"""
import sys
sys.path.insert(0, ".")

import yaml
from src.engine.llm_client import get_llm_client

# Load config
with open("config/model_config.yaml") as f:
    cfg = yaml.safe_load(f)

print("Provider:", cfg.get("provider"))
print("Model:", cfg.get("ollama", {}).get("default_model"))

# Client factory
from src.engine.llm_client import OllamaClient
client = get_llm_client(cfg)
print(f"Client type: {type(client).__name__}")
print(f"Client model: {client.model}")

# Availability
status = client.get_status()
print(f"Ollama available: {status['available']}")
if not status["available"]:
    print(f"Expected offline message: {str(status.get('error',''))[:60]}")

# JSON extraction — clean
parsed = client.extract_json('{"system_name": "Test", "stages": []}')
assert parsed["system_name"] == "Test", "Clean JSON extraction failed"
print("Clean JSON extraction: OK")

# JSON extraction — fenced
parsed2 = client.extract_json('```json\n{"system_name": "Fenced", "stages": []}\n```')
assert parsed2["system_name"] == "Fenced", "Fenced JSON extraction failed"
print("Fenced JSON extraction: OK")

# JSON extraction — embedded in prose
parsed3 = client.extract_json('Here is the result:\n{"system_name": "Prose", "stages": []}\nEnd of output.')
assert parsed3["system_name"] == "Prose", "Prose-embedded JSON extraction failed"
print("Prose-embedded JSON extraction: OK")

# Python code extraction
raw_code = "```python\nimport simpy\nprint('hello')\n```"
code = client.extract_python_code(raw_code)
assert "import simpy" in code, "Python code extraction failed"
print("Python code extraction: OK")

# Agent imports
from src.agents.analyst_agent import AnalystAgent
from src.agents.coder_agent import CoderAgent
from src.agents.verifier_agent import VerifierAgent
from src.agents.analytics_agent import AnalyticsAgent
a1 = AnalystAgent(cfg)
a3 = CoderAgent(cfg)
a4 = VerifierAgent(cfg)
a5 = AnalyticsAgent(cfg)
print("All 4 LLM agents instantiated: OK")

# Offline fallback
ir = a1.run("single server queue test")
assert ir.get("_stub") is True, "Expected stub IR when Ollama offline"
print(f"Analyst offline fallback: stub=True, name={ir['system_name'][:40]}")

# Verifier heuristic repair
repair = a4._heuristic_repair("SyntaxError: missing yield before timeout()")
assert "MISSING_YIELD" in repair or "yield" in repair.lower()
print(f"Verifier heuristic repair: {repair[:60]}")

print()
print("All Ollama integration smoke tests passed")
