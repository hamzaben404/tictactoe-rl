import itertools, random
from typing import Dict, Tuple
from engine import State, X, O, EMPTY, legal_moves, apply_move, winner

GAMMA = 1.0
THETA = 1e-4  # convergence threshold

def reward(state: State, player: int) -> int:
    """Return immediate reward from this state for 'player'."""
    w = winner(state)
    if w == player:
        return +1
    elif w == -player:
        return -1
    else:
        return 0

def next_states(state: State, player: int):
    """Generate all possible next states assuming random opponent."""
    for move in legal_moves(state):
        yield apply_move(state, move, player)

def all_states():
    """Generate all reachable board configurations (simple DFS)."""
    start = (EMPTY,) * 9
    stack = [start]
    visited = set([start])
    while stack:
        s = stack.pop()
        if winner(s) is not None:
            continue
        player = X if sum(v != EMPTY for v in s) % 2 == 0 else O
        for m in legal_moves(s):
            nxt = apply_move(s, m, player)
            if nxt not in visited:
                visited.add(nxt)
                stack.append(nxt)
    return list(visited)

class ValueIterationAgent:
    """
    Solve Tic-Tac-Toe as an MDP by Value Iteration.
    Opponent assumed random (uniform policy).
    Precomputes optimal policy table π*(s).
    """
    def __init__(self):
        self.V: Dict[State, float] = {}
        self.policy: Dict[State, int] = {}
        self._train()

    def _train(self):
        states = all_states()
        V = {s: 0.0 for s in states}

        while True:
            delta = 0.0
            for s in states:
                if winner(s) is not None:
                    V[s] = reward(s, X)  # terminal reward from X perspective
                    continue

                # Determine whose turn
                x_cnt = sum(1 for v in s if v == X)
                o_cnt = sum(1 for v in s if v == O)
                player = X if x_cnt == o_cnt else O
                if player != X:
                    # value from X's perspective, skip O’s turns for now
                    continue

                best_val, best_move = -float("inf"), None
                for a in legal_moves(s):
                    s_after = apply_move(s, a, player)
                    # opponent moves randomly
                    if winner(s_after) is not None:
                        r = reward(s_after, player)
                        val = r
                    else:
                        opp_moves = legal_moves(s_after)
                        vals = []
                        for oa in opp_moves:
                            s2 = apply_move(s_after, oa, -player)
                            r = reward(s2, player)
                            vals.append(r + GAMMA * V.get(s2, 0))
                        # val = sum(vals) / len(vals)
                        val = min(vals)
                    if val > best_val:
                        best_val, best_move = val, a

                delta = max(delta, abs(V[s] - best_val))
                V[s] = best_val
                self.policy[s] = best_move

            if delta < THETA:
                break

        self.V = V

    def select_move(self, state: State, player: int) -> int:
        """Choose best move from learned policy."""
        if player == O:
            # mirror perspective: reuse by swapping X/O
            flipped = tuple(-x for x in state)
            move = self.policy.get(flipped)
            return move if move is not None else random.choice(legal_moves(state))
        move = self.policy.get(state)
        if move is None:
            return random.choice(legal_moves(state))
        return move
