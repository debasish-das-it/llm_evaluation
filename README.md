# LLM Sentiment Evaluation (Ollama)

A small, flexible Python project to evaluate sentiment-analysis outputs from different LLMs via **Ollama**.

## What you get

- Choose different **models** (local or remote Ollama host)
- Choose different **instructions/prompts** (YAML files with separate system + user prompts)
- Inject **dynamic feedback** into the user prompt (`{{ feedback }}`)
- Run from CLI or reuse the same functions from a notebook

## Setup

```powershell
# from this folder
python -m pip install -r requirements.txt
```

Make sure Ollama is running locally:

```powershell
ollama serve
```

## Quickstart

Run the included sample dataset against one or more models:

```powershell
python -m llm_eval.cli run `
  --dataset .\data\sample_sentiment.jsonl `
  --instruction .\prompts\sentiment_label_json.yaml `
  --models llama3:8b mistral `
  --feedback "If the text is mixed, prefer neutral."
```

To target a remote Ollama server:

```powershell
python -m llm_eval.cli run `
  --dataset .\data\sample_sentiment.jsonl `
  --instruction .\prompts\sentiment_label_text.yaml `
  --models llama3:8b `
  --ollama-host "http://YOUR_SERVER:11434"
```

## Prompt files

See:
- `prompts/sentiment_label_json.yaml`
- `prompts/sentiment_label_text.yaml`

They contain:
- `system_prompt`: system message
- `user_prompt`: Jinja2 template (you can use `{{ text }}` and `{{ feedback }}`)

## Notebook usage

You can import and call the runner inside a notebook:

```python
from pathlib import Path
from llm_eval.runner import run_evaluation

results = run_evaluation(
    dataset_path=Path("data/sample_sentiment.jsonl"),
    instruction_path=Path("prompts/sentiment_label_json.yaml"),
    model_names=["llama3:8b"],
    feedback="Prefer neutral for mixed sentiment.",
)
results.summary
```
