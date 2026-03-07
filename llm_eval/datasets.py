from __future__ import annotations

import json
from pathlib import Path
from typing import List

from llm_eval.types import DatasetRow


def load_jsonl_dataset(path: Path) -> List[DatasetRow]:
    rows: List[DatasetRow] = []

    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)

        text = obj.get("text")
        label = obj.get("label")
        if text is None or label is None:
            raise ValueError(f"Dataset row {idx} missing required keys 'text' and/or 'label': {obj}")

        row_id = str(obj.get("id") or idx)
        meta = {k: v for k, v in obj.items() if k not in {"id", "text", "label"}}
        rows.append(DatasetRow(id=row_id, text=str(text), label=str(label), meta=meta))

    return rows
