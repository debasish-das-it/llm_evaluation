from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class DatasetRow:
    id: str
    text: str
    label: str
    meta: Dict[str, Any]


@dataclass(frozen=True)
class Instruction:
    name: str
    system_prompt: str
    user_prompt_template: str
    output_labels: List[str]

    # Note: runtime rendering is implemented in llm_eval.prompts.LoadedInstruction.


@dataclass
class EvalRowResult:
    row_id: str
    text: str
    expected_label: str
    model: str
    raw_output: str
    predicted_label: Optional[str]
    correct: Optional[bool]
    error: Optional[str] = None

    def model_dump(self) -> Dict[str, Any]:
        return {
            "row_id": self.row_id,
            "text": self.text,
            "expected_label": self.expected_label,
            "model": self.model,
            "raw_output": self.raw_output,
            "predicted_label": self.predicted_label,
            "correct": self.correct,
            "error": self.error,
        }


@dataclass
class EvalResults:
    rows: List[EvalRowResult]
    summary: Dict[str, Any]
