import random
from typing import List
from engine import State, legal_moves

class RandomAgent:
    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def select_move(self, state: State, player: int) -> int:
        moves: List[int] = legal_moves(state)
        return self.rng.choice(moves)
