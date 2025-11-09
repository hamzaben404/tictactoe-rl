from __future__ import annotations
import random
from typing import Dict, Optional, List
from engine import State, X, O, EMPTY, legal_moves, apply_move, winner

GAMMA = 1.0
THETA = 1e-4
K = 3  # number of evaluation sweeps per iteration

def reward(state: State, player: int) -> int:
    w = winner(state)
    if w == player:
        return +1
    elif w == -player:
        return -1
    else:
        return 0

def is_x_turn(s: State) -> bool:
    x_cnt = sum(1 for v in s if v == X)
    o_cnt = sum(1 for v in s if v == O)
    return x_cnt == o_cnt

def all_states() -> List[State]:
    start = (EMPTY,) * 9
    stack = [start]
    visited = {start}
    while stack:
        s = stack.pop()
        if winner(s) is not None:
            continue
        player = X if is_x_turn(s) else O
        for m in legal_moves(s):
            nxt = apply_move(s, m, player)
            if nxt not in visited:
                visited.add(nxt)
                stack.append(nxt)
    return list(visited)

class ModifiedPolicyIterationAgent:
    """
    Modified Policy Iteration (MPI) for TicTacToe.
    Like PI, but policy evaluation runs for limited K sweeps before improvement.
    """
    def __init__(self):
        self.V: Dict[State, float] = {}
        self.policy: Dict[State, Optional[int]] = {}
        self._train()

    def _train(self):
        S = all_states()
        V = {s: 0.0 for s in S}
        policy = {}
        for s in S:
            if winner(s) is not None or not is_x_turn(s):
                policy[s] = None
            else:
                moves = legal_moves(s)
                policy[s] = random.choice(moves) if moves else None

        # outer loop until stable
        while True:
            self._partial_policy_evaluation(S, V, policy)
            stable = self._policy_improvement(S, V, policy)
            if stable:
                break
        self.V, self.policy = V, policy

    def _partial_policy_evaluation(self, S, V, policy):
        """Do only K sweeps of iterative evaluation."""
        for _ in range(K):
            for s in S:
                term = winner(s)
                if term is not None:
                    V[s] = reward(s, X)
                elif is_x_turn(s):
                    a = policy[s]
                    if a is None: continue
                    s_after = apply_move(s, a, X)
                    if winner(s_after) is not None:
                        new_v = reward(s_after, X)
                    else:
                        opp_moves = legal_moves(s_after)
                        acc = 0.0
                        for oa in opp_moves:
                            s2 = apply_move(s_after, oa, O)
                            r = reward(s2, X)
                            acc += r + GAMMA * V[s2]
                        new_v = acc / len(opp_moves) if opp_moves else 0.0
                    V[s] = new_v
                else:
                    # opponent expectation
                    opp_moves = legal_moves(s)
                    if not opp_moves: continue
                    acc = 0.0
                    for oa in opp_moves:
                        s2 = apply_move(s, oa, O)
                        r = reward(s2, X)
                        acc += r + GAMMA * V[s2]
                    V[s] = acc / len(opp_moves)

    def _policy_improvement(self, S, V, policy):
        stable = True
        for s in S:
            if winner(s) is not None or not is_x_turn(s):
                continue
            old = policy[s]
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
            policy[s] = best_a
            if old != best_a:
                stable = False
        return stable

    def select_move(self, state: State, player: int) -> int:
        lm = legal_moves(state)
        if not lm: return 0
        if player == O:
            flipped = tuple(-v for v in state)
            a = self.policy.get(flipped)
            return a if (a in lm and a is not None) else random.choice(lm)
        a = self.policy.get(state)
        return a if (a in lm and a is not None) else random.choice(lm)
