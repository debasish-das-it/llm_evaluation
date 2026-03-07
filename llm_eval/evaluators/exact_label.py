from __future__ import annotations

import json
import re
from typing import List, Optional


class ExactLabelEvaluator:
    def __init__(self, output_labels: List[str]):
        self.output_labels = [l.strip().lower() for l in output_labels]

    def parse_label(self, raw: str) -> Optional[str]:
        if not raw:
            return None

        # Try JSON first: {"label": "positive"} or {"sentiment": "negative"}
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                for key in ("label", "sentiment", "prediction"):
                    if key in obj and isinstance(obj[key], str):
                        return self._normalize(obj[key])
        except Exception:
            pass

        raw_norm = self._normalize(raw)

        # Prefer an explicit label match
        for label in self.output_labels:
            if re.search(rf"\b{re.escape(label)}\b", raw_norm, flags=re.IGNORECASE):
                return label

        return None

    def is_correct(self, *, predicted: Optional[str], expected: str) -> Optional[bool]:
        if predicted is None:
            return None
        return predicted == self._normalize(expected)

    @staticmethod
    def _normalize(s: str) -> str:
        return str(s).strip().lower()
