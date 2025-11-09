from __future__ import annotations
from typing import Dict, Tuple, List
from engine import State, X, O, EMPTY, legal_moves, apply_move, winner

# Tie-break preference for determinism: center -> corners -> edges
PREF_ORDER = [4, 0, 2, 6, 8, 1, 3, 5, 7]

class ExhaustiveAgent:
    """
    Brute-force perfect play via full DFS to terminal nodes (minimax without pruning).
    Returns a winning move if any; else a drawing move; else any (loss forced).
    With memoization for speed.
    """
    def __init__(self):
        self.memo: Dict[Tuple[State, int], int] = {}  # (state, player) -> outcome (+1/0/-1)

    def _evaluate(self, state: State, player: int) -> int:
        # outcome from `player` perspective: +1 win, 0 draw, -1 loss
        key = (state, player)
        if key in self.memo:
            return self.memo[key]

        w = winner(state)
        if w is not None:
            if w == 0:
                self.memo[key] = 0
            else:
                self.memo[key] = +1 if w == player else -1
            return self.memo[key]

        best = -2  # less than min possible
        for m in legal_moves(state):
            nxt = apply_move(state, m, player)
            # Other player's perspective flips sign
            score = -self._evaluate(nxt, -player)
            if score > best:
                best = score
                if best == +1:
                    break  # winning move found, no need to continue
        self.memo[key] = best
        return best

    def select_move(self, state: State, player: int) -> int:
        # Try preferred order among legal moves for deterministic choice
        lm = set(legal_moves(state))
        candidates: List[int] = [m for m in PREF_ORDER if m in lm]
        best_move, best_score = candidates[0], -2
        for m in candidates:
            nxt = apply_move(state, m, player)
            score = -self._evaluate(nxt, -player)
            if score > best_score:
                best_move, best_score = m, score
                if best_score == +1:
                    break  # immediate win
        return best_move
