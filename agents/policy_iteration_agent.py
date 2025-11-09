from __future__ import annotations
import random
from typing import Dict, Optional, List
from engine import State, X, O, EMPTY, legal_moves, apply_move, winner

GAMMA = 1.0
THETA = 1e-4  # convergence threshold for evaluation

# ---------- helpers ----------
def reward(state: State, player: int) -> int:
    """Immediate reward for `player` in this state (terminal only)."""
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
    """All reachable states via legal play (DFS from empty)."""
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

# ---------- Policy Iteration ----------
class PolicyIterationAgent:
    """
    Classic Policy Iteration for Tic-Tac-Toe (X’s perspective).
    - Opponent plays uniformly at random over legal moves.
    - Policy defined only on nonterminal states where it's X to move.
    - Evaluation: iterative policy evaluation (Bellman expectation).
    - Improvement: greedy w.r.t current V.
    """
    def __init__(self):
        self.V: Dict[State, float] = {}
        self.policy: Dict[State, Optional[int]] = {}  # state -> chosen action index (or None at terminal/O-turn)
        self._train()

    # ----- core loops -----
    def _train(self):
        S = all_states()
        # initialize V(s)=0
        V = {s: 0.0 for s in S}
        # initialize a random *valid* policy on X-turn states
        policy: Dict[State, Optional[int]] = {}
        for s in S:
            if winner(s) is not None or not is_x_turn(s):
                policy[s] = None
            else:
                moves = legal_moves(s)
                policy[s] = random.choice(moves) if moves else None

        # main PI loop
        while True:
            self._policy_evaluation(S, V, policy)
            stable = self._policy_improvement(S, V, policy)
            if stable:
                break

        self.V = V
        self.policy = policy

    def _policy_evaluation(self, S: List[State], V: Dict[State, float], policy: Dict[State, Optional[int]]):
        """Iterative policy evaluation under fixed policy and random opponent."""
        while True:
            delta = 0.0
            for s in S:
                term = winner(s)
                if term is not None:
                    new_v = reward(s, X)  # terminal payoff from X perspective
                elif is_x_turn(s):
                    a = policy[s]
                    if a is None:  # safety
                        new_v = 0.0
                    else:
                        s_after = apply_move(s, a, X)
                        if winner(s_after) is not None:
                            new_v = reward(s_after, X)
                        else:
                            opp_moves = legal_moves(s_after)
                            # opponent random: expectation over O's actions
                            acc = 0.0
                            for oa in opp_moves:
                                s2 = apply_move(s_after, oa, O)
                                r = reward(s2, X)
                                acc += r + GAMMA * V[s2]
                            new_v = acc / len(opp_moves) if opp_moves else 0.0
                else:
                    # O's turn: expectation over random O move
                    opp_moves = legal_moves(s)
                    if not opp_moves:
                        new_v = 0.0
                    else:
                        acc = 0.0
                        for oa in opp_moves:
                            s1 = apply_move(s, oa, O)
                            r = reward(s1, X)
                            acc += r + GAMMA * V[s1]
                        new_v = acc / len(opp_moves)

                delta = max(delta, abs(V[s] - new_v))
                V[s] = new_v
            if delta < THETA:
                break

    def _policy_improvement(self, S: List[State], V: Dict[State, float], policy: Dict[State, Optional[int]]) -> bool:
        """Greedy improvement; returns True if policy is unchanged."""
        policy_stable = True
        for s in S:
            if winner(s) is not None or not is_x_turn(s):
                continue
            old_a = policy[s]
            # choose a* = argmax_a Q(s,a) under random opponent
            best_a, best_val = None, -float("inf")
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
                if val > best_val:
                    best_val, best_a = val, a

            policy[s] = best_a
            if best_a != old_a:
                policy_stable = False
        return policy_stable

    # ----- playing interface -----
    def select_move(self, state: State, player: int) -> int:
        """
        Use the learned policy.
        If player is O, mirror perspective by negating the board (swap marks).
        """
        # Terminal or no moves fallback
        lm = legal_moves(state)
        if not lm:
            return 0  # shouldn't be called, but safe

        if player == O:
            # mirror state to reuse X policy
            flipped = tuple(-v for v in state)
            a = self.policy.get(flipped)
            return a if (a is not None and a in lm) else random.choice(lm)

        # X to move
        a = self.policy.get(state)
        return a if (a is not None and a in lm) else random.choice(lm)
