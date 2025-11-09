from __future__ import annotations
import random
from typing import Dict, Optional, List
from engine import State, X, O, EMPTY, legal_moves, apply_move, winner

GAMMA = 1.0
ITERATIONS = 5000

def reward(state: State, player: int) -> int:
    w = winner(state)
    if w == player: return 1
    elif w == -player: return -1
    return 0

def is_x_turn(s: State):
    x_cnt = sum(1 for v in s if v == X)
    o_cnt = sum(1 for v in s if v == O)
    return x_cnt == o_cnt

def all_states():
    start = (EMPTY,) * 9
    stack = [start]; seen = {start}
    while stack:
        s = stack.pop()
        if winner(s) is not None: continue
        player = X if is_x_turn(s) else O
        for m in legal_moves(s):
            nxt = apply_move(s, m, player)
            if nxt not in seen:
                seen.add(nxt); stack.append(nxt)
    return list(seen)

class GeneralizedPolicyIterationAgent:
    """
    Asynchronous stochastic GPI for TicTacToe.
    Mixes evaluation and improvement randomly over states.
    """
    def __init__(self):
        self.V: Dict[State, float] = {}
        self.policy: Dict[State, Optional[int]] = {}
        self._train()

    def _train(self):
        S = all_states()
        V = {s: 0.0 for s in S}
        policy = {s: (random.choice(legal_moves(s)) if is_x_turn(s) and legal_moves(s) else None)
                  for s in S}

        for _ in range(ITERATIONS):
            s = random.choice(S)
            if winner(s) is not None or not is_x_turn(s):
                continue
            # evaluate/improve same step
            best_a, best_v = None, -float("inf")
            for a in legal_moves(s):
                s_after = apply_move(s, a, X)
                if winner(s_after) is not None:
                    val = reward(s_after, X)
                else:
                    opp_moves = legal_moves(s_after)
                    acc = 0.0
                    for oa in opp_moves:
                        s2 = apply_move(s_after, oa, O)
                        r = reward(s2, X)
                        acc += r + GAMMA * V[s2]
                    val = acc / len(opp_moves) if opp_moves else 0.0
                if val > best_v:
                    best_v, best_a = val, a
            # one-step update (mix evaluation + improvement)
            V[s] = V[s] + 0.5 * (best_v - V[s])
            policy[s] = best_a
        self.V, self.policy = V, policy

    def select_move(self, state: State, player: int) -> int:
        lm = legal_moves(state)
        if not lm: return 0
        if player == O:
            flipped = tuple(-v for v in state)
            a = self.policy.get(flipped)
            return a if (a in lm and a is not None) else random.choice(lm)
        a = self.policy.get(state)
        return a if (a in lm and a is not None) else random.choice(lm)
