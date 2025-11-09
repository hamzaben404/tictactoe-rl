from __future__ import annotations
from typing import List, Optional, Tuple

EMPTY, X, O = 0, 1, -1
ALL_LINES = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),       # rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),       # cols
    (0, 4, 8), (2, 4, 6),                  # diagonals
]

State = Tuple[int, ...]  # 9-tuple of {0, 1, -1}

def initial_state() -> State:
    return (EMPTY,) * 9

def legal_moves(state: State) -> List[int]:
    return [i for i, v in enumerate(state) if v == EMPTY]

def apply_move(state: State, move: int, player: int) -> State:
    assert state[move] == EMPTY, "Illegal move"
    lst = list(state)
    lst[move] = player
    return tuple(lst)

def winner(state: State) -> Optional[int]:
    """Return X(1) or O(-1) if that player has a line, 0 for draw, None if ongoing."""
    for a, b, c in ALL_LINES:
        s = state[a] + state[b] + state[c]
        if s == 3:  return X
        if s == -3: return O
    if EMPTY not in state:
        return 0  # draw
    return None

def is_terminal(state: State) -> bool:
    return winner(state) is not None

def next_player_from_state(state: State) -> int:
    """Useful for sanity checks: X goes first, then alternate."""
    x_cnt = sum(1 for v in state if v == X)
    o_cnt = sum(1 for v in state if v == O)
    return X if x_cnt == o_cnt else O

def render(state: State) -> str:
    sym = {X: "X", O: "O", EMPTY: " "}
    rows = []
    for r in range(3):
        row = " | ".join(sym[state[3*r + c]] for c in range(3))
        rows.append(row)
    return ("\n---------\n").join(rows)
