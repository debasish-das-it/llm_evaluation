from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import yaml
from jinja2 import Environment, StrictUndefined


@dataclass(frozen=True)
class LoadedInstruction:
    name: str
    system_prompt: str
    user_prompt_template: str
    output_labels: List[str]

    def render_user_prompt(self, **context: Any) -> str:
        env = Environment(undefined=StrictUndefined, autoescape=False, trim_blocks=True, lstrip_blocks=True)
        template = env.from_string(self.user_prompt_template)
        rendered = template.render(**context)
        return str(rendered).strip()


def load_instruction(path: Path) -> LoadedInstruction:
    obj = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"Instruction YAML must be a mapping, got: {type(obj)}")

    name = str(obj.get("name") or path.stem)
    system_prompt = obj.get("system_prompt")
    user_prompt = obj.get("user_prompt")
    if not isinstance(system_prompt, str) or not isinstance(user_prompt, str):
        raise ValueError("Instruction YAML must include string keys: system_prompt, user_prompt")

    labels = obj.get("output_labels") or ["positive", "negative", "neutral"]
    if not isinstance(labels, list) or not all(isinstance(x, str) for x in labels):
        raise ValueError("instruction.output_labels must be a list[str]")

    return LoadedInstruction(
        name=name,
        system_prompt=system_prompt.strip(),
        user_prompt_template=user_prompt,
        output_labels=[l.strip() for l in labels],
    )
