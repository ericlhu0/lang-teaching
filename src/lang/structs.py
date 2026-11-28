"""Data structures."""

from dataclasses import dataclass
from typing import Hashable, TypeAlias

State: TypeAlias = Hashable
Observation: TypeAlias = Hashable
Action: TypeAlias = int
Goal: TypeAlias = str


@dataclass(frozen=True)
class Task:
    """An initial state and goal."""

    init: State
    goal: Goal
