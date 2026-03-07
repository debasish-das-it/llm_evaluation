from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from llm_eval.clients.ollama_client import OllamaChatClient
from llm_eval.datasets import load_jsonl_dataset
from llm_eval.evaluators.exact_label import ExactLabelEvaluator
from llm_eval.prompts import load_instruction
from llm_eval.types import EvalResults, EvalRowResult


def run_evaluation(
    dataset_path: Path,
    instruction_path: Path,
    model_names: List[str],
    ollama_host: Optional[str] = None,
    feedback: str = "",
) -> EvalResults:
    instruction = load_instruction(instruction_path)
    dataset = load_jsonl_dataset(dataset_path)
    evaluator = ExactLabelEvaluator(output_labels=instruction.output_labels)

    client = OllamaChatClient(host=ollama_host)

    rows: List[EvalRowResult] = []

    for row in dataset:
        for model_name in model_names:
            try:
                user_prompt = instruction.render_user_prompt(text=row.text, feedback=feedback)
                raw = client.chat(
                    model=model_name,
                    system_prompt=instruction.system_prompt,
                    user_prompt=user_prompt,
                )
                predicted = evaluator.parse_label(raw)
                correct = evaluator.is_correct(predicted=predicted, expected=row.label)

                rows.append(
                    EvalRowResult(
                        row_id=row.id,
                        text=row.text,
                        expected_label=row.label,
                        model=model_name,
                        raw_output=raw,
                        predicted_label=predicted,
                        correct=correct,
                    )
                )
            except Exception as exc:  # keep runner resilient
                rows.append(
                    EvalRowResult(
                        row_id=row.id,
                        text=row.text,
                        expected_label=row.label,
                        model=model_name,
                        raw_output="",
                        predicted_label=None,
                        correct=None,
                        error=str(exc),
                    )
                )

    summary = _summarize(rows)
    return EvalResults(rows=rows, summary=summary)


def _summarize(rows: List[EvalRowResult]) -> Dict[str, Any]:
    by_model: Dict[str, List[EvalRowResult]] = defaultdict(list)
    for r in rows:
        by_model[r.model].append(r)

    model_summaries: Dict[str, Any] = {}
    for model, items in by_model.items():
        valid = [i for i in items if i.correct is not None]
        correct = sum(1 for i in valid if i.correct)
        total = len(valid)
        acc = (correct / total) if total else None

        label_counts = Counter(i.predicted_label or "<none>" for i in items)
        error_count = sum(1 for i in items if i.error)

        model_summaries[model] = {
            "accuracy": acc,
            "n": total,
            "correct": correct,
            "errors": error_count,
            "predicted_label_counts": dict(label_counts),
        }

    return {
        "models": model_summaries,
        "total_rows": len(rows),
    }
