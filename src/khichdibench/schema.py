"""The one data model every case in KhichdiBench uses, whether it comes from an
imported dataset or from a community YAML file."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

TaskType = Literal["classification", "translation", "rating"]
Script = Literal["latin", "native", "mixed"]

# Language-pair codes are "<indic ISO 639-1>-en", e.g. "hi-en", "ml-en", "ta-en".
LANGUAGE_PAIRS: dict[str, str] = {
    "hi-en": "Hindi-English (Hinglish)",
    "bn-en": "Bengali-English (Benglish)",
    "mr-en": "Marathi-English",
    "gu-en": "Gujarati-English",
    "pa-en": "Punjabi-English",
    "ta-en": "Tamil-English (Tanglish)",
    "te-en": "Telugu-English",
    "kn-en": "Kannada-English (Kanglish)",
    "ml-en": "Malayalam-English",
    "or-en": "Odia-English",
    "as-en": "Assamese-English",
    "ur-en": "Urdu-English",
}

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._/-]*$")


class Case(BaseModel):
    """A single test item.

    * classification: the model must answer with one of ``choices``; scored by accuracy.
    * translation: the model must translate ``input``; scored by chrF++ against ``references``.
    * rating: the model outputs an integer in ``scale``; scored by Spearman correlation
      with ``gold_rating`` across the whole task.
    """

    id: str
    task: TaskType
    language: str
    script: Script
    instruction: str
    input: str
    choices: list[str] | None = None
    answer: str | None = None
    references: list[str] | None = None
    gold_rating: float | None = None
    scale: tuple[int, int] | None = None
    cmi: float | None = Field(default=None, description="Code-Mixing Index, 0-100, if known")
    tags: list[str] = Field(default_factory=list)
    source: str = "community"
    author: str | None = None
    validators: list[str] = Field(
        default_factory=list,
        description="GitHub handles of native speakers (not the author) who checked this case",
    )

    @field_validator("id")
    @classmethod
    def _id_format(cls, v: str) -> str:
        if not _ID_RE.match(v):
            raise ValueError(f"id {v!r} must be lowercase letters, digits, '.', '_', '-' or '/'")
        return v

    @field_validator("language")
    @classmethod
    def _known_language(cls, v: str) -> str:
        if v not in LANGUAGE_PAIRS:
            known = ", ".join(sorted(LANGUAGE_PAIRS))
            raise ValueError(f"unknown language pair {v!r}; known: {known}")
        return v

    @model_validator(mode="after")
    def _task_fields(self) -> Case:
        if not self.input.strip():
            raise ValueError("input must not be empty")
        if self.task == "classification":
            if not self.choices or len(self.choices) < 2:
                raise ValueError("classification cases need at least 2 choices")
            if len({c.lower() for c in self.choices}) != len(self.choices):
                raise ValueError("choices must be unique (case-insensitive)")
            if self.answer is None or self.answer not in self.choices:
                raise ValueError("classification answer must be one of the choices")
        elif self.task == "translation":
            if not self.references or not all(r.strip() for r in self.references):
                raise ValueError("translation cases need at least one non-empty reference")
        elif self.task == "rating":
            if self.gold_rating is None or self.scale is None:
                raise ValueError("rating cases need gold_rating and scale")
            lo, hi = self.scale
            if not lo < hi or not lo <= self.gold_rating <= hi:
                raise ValueError("gold_rating must lie inside scale")
        return self
