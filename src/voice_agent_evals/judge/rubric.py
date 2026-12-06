"""YAML rubric definition for LLM-as-judge scoring."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator


class Criterion(BaseModel):
    id: str
    description: str
    weight: float = Field(default=1.0, gt=0)


class Scale(BaseModel):
    min: int = 1
    max: int = 5


class Rubric(BaseModel):
    name: str
    description: str = ""
    scale: Scale = Scale()
    criteria: list[Criterion]

    @model_validator(mode="after")
    def _validate(self) -> Rubric:
        if not self.criteria:
            raise ValueError("rubric needs at least one criterion")
        ids = [c.id for c in self.criteria]
        if len(ids) != len(set(ids)):
            raise ValueError("criterion ids must be unique")
        if self.scale.max <= self.scale.min:
            raise ValueError("scale.max must be > scale.min")
        return self

    @property
    def max_total(self) -> int:
        return self.scale.max * len(self.criteria)


def load_rubric(path: str | Path) -> Rubric:
    return Rubric.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
