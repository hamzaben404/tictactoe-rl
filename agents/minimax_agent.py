from __future__ import annotations
from typing import Dict, Tuple, List
from engine import State, X, O, legal_moves, apply_move, winner

PREF_ORDER = [4, 0, 2, 6, 8, 1, 3, 5, 7]

class MinimaxAgent:
    """
    Standard minimax + alpha-beta pruning + transposition table.
    On 3x3, searches to full depth instantly.
    """
    def __init__(self):
        self.ttable: Dict[Tuple[State, int], int] = {}  # (state, player) -> exact score

    def _search(self, state: State, player: int, alpha: int, beta: int) -> int:
        key = (state, player)
        if key in self.ttable:
            return self.ttable[key]

        w = winner(state)
        if w is not None:
            if w == 0:     # draw
                self.ttable[key] = 0
            else:
                self.ttable[key] = +1 if w == player else -1
            return self.ttable[key]

        value = -2
        # deterministic move ordering helps pruning
        lm = set(legal_moves(state))
        ordered: List[int] = [m for m in PREF_ORDER if m in lm]
        for m in ordered:
            nxt = apply_move(state, m, player)
            score = -self._search(nxt, -player, -beta, -alpha)
            if score > value:
                value = score
            if value > alpha:
                alpha = value
            if alpha >= beta:
                break  # beta cut
        self.ttable[key] = value
        return value

    def select_move(self, state: State, player: int) -> int:
        best_move, best_val = None, -2
        alpha, beta = -2, +2
        lm = set(legal_moves(state))
        ordered = [m for m in PREF_ORDER if m in lm]
        for m in ordered:
            nxt = apply_move(state, m, player)
            score = -self._search(nxt, -player, -beta, -alpha)
            if score > best_val:
                best_val, best_move = score, m
            if best_val > alpha:
                alpha = best_val
        assert best_move is not None
        return best_move
