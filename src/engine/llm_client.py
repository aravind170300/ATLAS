"""
LLM Client — Unified Ollama wrapper for local offline inference.

All 5 agents share this single client. Uses qwen2.5:7b by default.
Provides robust JSON and code extraction helpers since small local models
sometimes wrap output in markdown fences or add prose around the target content.
"""

from __future__ import annotations

import json
import re
import textwrap
from typing import Any, Dict, Optional


class OllamaClient:
    """
    Thin wrapper around the `ollama` Python package.

    Features:
      - Single model across all agents (qwen2.5:7b)
      - Per-call temperature override
      - Graceful availability check (no crash if Ollama isn't running)
      - JSON extraction from noisy LLM output
      - Python code block extraction from markdown-wrapped responses
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        ollama_cfg       = config.get("ollama", {})
        self.model       = ollama_cfg.get("default_model", "qwen2.5:7b")
        self.base_url    = ollama_cfg.get("base_url", "http://localhost:11434")
        self.gen_options = ollama_cfg.get("options", {})
        self._available: Optional[bool] = None   # cached after first check

    # ── Availability ───────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """Return True if Ollama server is reachable and model is loaded."""
        if self._available is not None:
            return self._available
        try:
            import ollama
            models = ollama.list()
            self._available = True
        except Exception:
            self._available = False
        return self._available

    def get_status(self) -> Dict[str, Any]:
        """Return a status dict for the sidebar UI indicator."""
        try:
            import ollama
            models_resp = ollama.list()
            model_names = [m.get("name", "") or m.get("model", "") for m in models_resp.get("models", [])]
            model_loaded = any(self.model in name for name in model_names)
            return {
                "available": True,
                "model": self.model,
                "model_loaded": model_loaded,
                "all_models": model_names,
                "error": None,
            }
        except Exception as e:
            return {
                "available": False,
                "model": self.model,
                "model_loaded": False,
                "all_models": [],
                "error": str(e),
            }

    def unload_other_models(self) -> None:
        """Evict any other active models from VRAM to optimize GPU memory."""
        try:
            import ollama
            ps_resp = ollama.ps()
            loaded = ps_resp.get("models", [])
            for m in loaded:
                name = m.get("name", "") or m.get("model", "")
                if name and self.model not in name and name not in self.model:
                    ollama.generate(model=name, keep_alive=0)
        except Exception:
            pass

    def ensure_model_pulled(self) -> None:
        """Pull model if not already available locally."""
        try:
            import ollama
            status = self.get_status()
            if not status["model_loaded"]:
                print(f"[OllamaClient] Pulling model '{self.model}'… (this may take a while)")
                ollama.pull(self.model)
                self._available = True
                print(f"[OllamaClient] Model '{self.model}' ready.")
        except Exception as e:
            raise RuntimeError(f"Failed to pull model '{self.model}': {e}")

    # ── Core Inference ─────────────────────────────────────────────────────────

    def chat(
        self,
        system_prompt: str,
        user_message: str,
        temperature: float = 0.2,
        stream: bool = False,
    ) -> str:
        """
        Send a chat request to Ollama and return the raw text response.

        Args:
            system_prompt: The agent's system instructions.
            user_message:  The user/task message.
            temperature:   Sampling temperature (0.0 = deterministic).
            stream:        Whether to stream tokens (False for agent use).

        Returns:
            Raw LLM response text.

        Raises:
            RuntimeError: If Ollama is unavailable or the request fails.
        """
        try:
            import ollama
        except ImportError:
            raise RuntimeError(
                "The `ollama` package is not installed. Run: pip install ollama"
            )

        options = {**self.gen_options, "temperature": temperature}

        try:
            response = ollama.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_message},
                ],
                options=options,
                stream=False,
            )
            return response["message"]["content"]
        except Exception as e:
            raise RuntimeError(
                f"Ollama inference failed (model='{self.model}', url='{self.base_url}'): {e}\n"
                "Make sure Ollama is running: `ollama serve`"
            )

    # ── Extraction Helpers ─────────────────────────────────────────────────────

    def extract_json(self, raw_text: str) -> Dict[str, Any]:
        """
        Robustly extract a JSON object from LLM output.

        Handles:
          - Clean JSON (no fences)
          - ```json ... ``` fenced blocks
          - ``` ... ``` fenced blocks
          - JSON embedded in prose text
        """
        stripped = raw_text.strip()

        # Strategy 1: Try direct parse of entire text
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass

        # Strategy 2: Extract content between ```json ... ``` or ``` ... ``` fences
        # Use re.DOTALL so . matches newlines; non-greedy .*? to avoid over-matching
        fence_match = re.search(r"```(?:json)?\s*\n?(.*?)```", stripped, re.DOTALL)
        if fence_match:
            candidate = fence_match.group(1).strip()
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

        # Strategy 3: Find the outermost { ... } block (greedy from first { to last })
        start = stripped.find("{")
        end   = stripped.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = stripped[start:end + 1]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

        raise ValueError(
            f"Could not extract valid JSON from LLM output.\n"
            f"Raw output (first 300 chars): {raw_text[:300]}"
        )

    def extract_python_code(self, raw_text: str) -> str:
        """
        Extract Python source code from LLM output.

        Handles:
          - ```python ... ``` fenced blocks (preferred)
          - ``` ... ``` fenced blocks
          - Raw Python if no fences present
        """
        # Strategy 1: ```python ... ``` fence
        py_fence = re.search(r"```python\s*(.*?)\s*```", raw_text, re.DOTALL)
        if py_fence:
            return py_fence.group(1).strip()

        # Strategy 2: Generic ``` ... ``` fence
        generic_fence = re.search(r"```\s*(.*?)\s*```", raw_text, re.DOTALL)
        if generic_fence:
            candidate = generic_fence.group(1).strip()
            if "import" in candidate or "def " in candidate:
                return candidate

        # Strategy 3: Assume entire output is code (strip any leading prose)
        lines = raw_text.splitlines()
        code_start = 0
        for i, line in enumerate(lines):
            if line.strip().startswith(("import ", "from ", "\"\"\"", "#", "def ", "class ")):
                code_start = i
                break
        return "\n".join(lines[code_start:]).strip()


# ── Module-level factory ────────────────────────────────────────────────────────

def get_llm_client(config: Dict[str, Any]) -> OllamaClient:
    """Factory — returns the appropriate LLM client based on config provider."""
    provider = config.get("provider", "ollama")
    if provider == "ollama":
        return OllamaClient(config)
    # Future: elif provider == "gemini": return GeminiClient(config)
    # Future: elif provider == "openai": return OpenAIClient(config)
    raise ValueError(f"Unknown LLM provider: '{provider}'. Supported: ['ollama']")
