"""
Prompt Loader: Loads agent system prompts from the prompts/ directory
and injects template variables using simple {key} substitution.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict


_PROMPTS_DIR = Path(__file__).parent.parent.parent / "prompts"


class PromptLoader:
    """Loads and renders agent system prompts from the prompts/ directory."""

    def __init__(self, prompts_dir: Path = _PROMPTS_DIR) -> None:
        self.prompts_dir = prompts_dir
        self._cache: Dict[str, str] = {}

    def load(self, prompt_name: str) -> str:
        """
        Load a prompt file by name (without extension).

        Args:
            prompt_name: e.g. "analyst_system" → loads prompts/analyst_system.md

        Returns:
            str: Raw prompt text.
        """
        if prompt_name in self._cache:
            return self._cache[prompt_name]

        path = self.prompts_dir / f"{prompt_name}.md"
        if not path.exists():
            raise FileNotFoundError(f"Prompt file not found: {path}")

        text = path.read_text(encoding="utf-8")
        self._cache[prompt_name] = text
        return text

    def render(self, prompt_name: str, variables: Dict[str, str]) -> str:
        """
        Load a prompt and inject variables using {key} substitution.

        Args:
            prompt_name: Prompt file name without extension.
            variables:   Dict of {placeholder: value} pairs.

        Returns:
            str: Rendered prompt with all variables substituted.
        """
        template = self.load(prompt_name)
        for key, value in variables.items():
            template = template.replace(f"{{{key}}}", str(value))
        return template

    def clear_cache(self) -> None:
        """Force re-read of prompt files (useful during development)."""
        self._cache.clear()

    def list_prompts(self) -> list:
        """List all available prompt files."""
        return [p.stem for p in self.prompts_dir.glob("*.md")]
