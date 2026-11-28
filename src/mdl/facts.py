"""Fact schema with validity intervals and supersession.

A fact is never deleted. Supersession closes its interval and links it forward,
which is what makes staleness a measurable failure instead of a missing row.
"""

from __future__ import annotations

from dataclasses import dataclass, field

PERMANENT = "permanent"
EPHEMERAL = "ephemeral"


class InvalidInterval(ValueError):
    """Raised when a fact's validity interval is inverted or unnamed."""


@dataclass(frozen=True)
class Fact:
    fact_id: int
    entity_id: int
    entity_name: str
    attribute: str
    value: str
    t_created: float
    t_valid_from: float
    t_valid_to: float | None
    superseded_by: int | None = None
    source: str = "generator"
    lifetime: str = EPHEMERAL
    tags: tuple[str, ...] = field(default_factory=tuple)

    def validate(self) -> "Fact":
        if self.t_valid_to is not None and self.t_valid_to < self.t_valid_from:
            raise InvalidInterval(
                f"fact {self.fact_id}: t_valid_to {self.t_valid_to} precedes t_valid_from {self.t_valid_from}")
        if not self.attribute or not self.value:
            raise InvalidInterval(f"fact {self.fact_id}: empty attribute or value")
        return self

    def valid_at(self, t_now: float) -> bool:
        if t_now < self.t_valid_from:
            return False
        return self.t_valid_to is None or t_now < self.t_valid_to

    def age(self, t_now: float) -> float:
        return max(0.0, t_now - self.t_valid_from)

    @property
    def text(self) -> str:
        return f"{self.entity_name} {self.attribute} {self.value}"


def build_fact(**kwargs) -> Fact:
    return Fact(**kwargs).validate()
