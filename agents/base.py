from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Protocol
from engine import State

class Agent(ABC):
    @abstractmethod
    def select_move(self, state: State, player: int) -> int:
        ...

# Optional protocol (helps with typing when swapping agents)
class SelectMove(Protocol):
    def select_move(self, state: State, player: int) -> int: ...
