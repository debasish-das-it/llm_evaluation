from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import typer

from llm_eval.runner import run_evaluation

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def run(
    dataset: Path = typer.Option(..., exists=True, dir_okay=False, help="Path to a JSONL dataset with fields: id,text,label"),
    instruction: Path = typer.Option(..., exists=True, dir_okay=False, help="Path to a YAML instruction (system+user prompts)."),
    models: List[str] = typer.Option(..., help="One or more Ollama model names (e.g. llama3:8b)."),
    ollama_host: Optional[str] = typer.Option(None, help="Ollama host URL (e.g. http://localhost:11434 or remote)."),
    feedback: str = typer.Option("", help="Optional feedback string injected into the user prompt template."),
    out: Optional[Path] = typer.Option(None, dir_okay=False, help="Optional path to write results JSON."),
):
    """Run a sentiment evaluation over a dataset for one or more models."""

    results = run_evaluation(
        dataset_path=dataset,
        instruction_path=instruction,
        model_names=models,
        ollama_host=ollama_host,
        feedback=feedback,
    )

    payload = {
        "summary": results.summary,
        "rows": [r.model_dump() for r in results.rows],
    }

    if out:
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        typer.echo(f"Wrote: {out}")
    else:
        typer.echo(json.dumps(payload["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    app()
