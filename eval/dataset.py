from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config import ROOT

DEFAULT_SUITE_PATH = ROOT / "eval" / "references" / "sample_suite.json"

TEST_CATEGORIES = (
    "pure_marathi",
    "pure_hindi",
    "pure_english",
    "marathi_english",
    "hindi_english",
    "natural_hinglish",
)


@dataclass
class EvalCase:
    id: str
    category: str
    language: str
    script_mode: str
    audio_path: str | None
    reference_text: str
    reference_roman: str | None = None
    notes: str = ""
    source: str = ""
    license: str = ""
    annotator_status: str = ""
    phrase_boundaries: list[str] = field(default_factory=list)
    word_timestamps_gold: list[dict[str, Any]] = field(default_factory=list)

    def resolved_audio_path(self) -> Path | None:
        if not self.audio_path:
            return None
        p = Path(self.audio_path)
        if not p.is_absolute():
            p = ROOT / p
        return p


def load_eval_suite(path: Path = DEFAULT_SUITE_PATH) -> list[EvalCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    allowed = set(EvalCase.__dataclass_fields__.keys())
    return [EvalCase(**{k: v for k, v in item.items() if k in allowed}) for item in raw.get("cases", [])]
