from __future__ import annotations
import random
from collections import defaultdict
from typing import Dict, List, Tuple

from engine import State, X, O, EMPTY, legal_moves, apply_move, winner

# ===== Hyperparameters (tweak freely) =====
GAMMA          = 1.0
EPISODES       = 15000
EPSILON        = 0.10     # exploration during training (ε-greedy)
EPSILON_EVAL   = 0.0      # exploration during evaluation
ALPHA          = 0.10     # learning rate
EVAL_INTERVAL  = 200      # evaluate/log every N episodes
EVAL_GAMES     = 200      # games per evaluation batch

def terminal_reward(s: State, player=X) -> int:
    """Terminal payoff from 'player' perspective. Non-terminal → 0."""
    w = winner(s)
    if w == player:   return +1
    if w == -player:  return -1
    if w == 0:        return 0
    return 0

class ExpectedSARSAAgent:
    """
    Expected SARSA (on-policy TD control) for Tic-Tac-Toe (X's perspective).
    Opponent model: O plays uniformly at random.
    Update target uses the expected next value under the current ε-greedy policy:
      target = r + γ * E_{a' ~ π(.|s')}[ Q(s', a') ]
    """

    def __init__(
        self,
        episodes: int = EPISODES,
        epsilon: float = EPSILON,
        epsilon_eval: float = EPSILON_EVAL,
        alpha: float = ALPHA,
        eval_interval: int = EVAL_INTERVAL,
        eval_games: int = EVAL_GAMES,
    ):
        self.episodes      = episodes
        self.epsilon       = epsilon
        self.epsilon_eval  = epsilon_eval
        self.alpha         = alpha
        self.eval_interval = eval_interval
        self.eval_games    = eval_games

        # Q(s)[a] table
        self.Q: Dict[State, Dict[int, float]] = defaultdict(lambda: defaultdict(float))

        # logging
        self.win_rates: List[float] = []   # fraction (0..1) every eval_interval
        self.eval_steps: List[int]  = []   # x-axis (episodes)

        self._train()

    # ---------- helpers: policy/value ----------
    def _greedy_action_and_value(self, s: State) -> Tuple[int, float]:
        moves = legal_moves(s)
        if not moves:
            return 0, 0.0
        best_a, best_q = None, -1e18
        table = self.Q[s]
        for a in moves:
            q = table.get(a, 0.0)
            if q > best_q:
                best_q, best_a = q, a
        return (best_a if best_a is not None else random.choice(moves)), (best_q if best_a is not None else 0.0)

    def _expected_q_next(self, s: State, epsilon: float) -> float:
        """E_{a'~ε-greedy}[Q(s,a')]: closed form for ε-greedy over legal moves."""
        moves = legal_moves(s)
        if not moves:
            return 0.0
        # compute best action/value and sum of Qs
        best_a, best_q = self._greedy_action_and_value(s)
        table = self.Q[s]
        q_sum = 0.0
        for a in moves:
            q_sum += table.get(a, 0.0)
        m = len(moves)
        # prob(best) = (1-ε) + ε/m ; prob(other) = ε/m
        # E[Q] = ((1-ε) + ε/m) * Q_best + Σ_{a≠best} (ε/m)*Q[a]
        #     = (1-ε)*Q_best + (ε/m) * Σ_all Q[a]
        return (1.0 - epsilon) * best_q + (epsilon / m) * q_sum

    def _epsilon_greedy(self, s: State, epsilon: float) -> int:
        moves = legal_moves(s)
        if not moves:
            return 0
        if random.random() < epsilon:
            return random.choice(moves)
        best_a, _ = self._greedy_action_and_value(s)
        return best_a

    # ------------- training loop (Expected SARSA) -------------
    def _train(self):
        for ep in range(1, self.episodes + 1):
            s: State = (EMPTY,) * 9

            while True:
                # X picks action by ε-greedy at current state
                a = self._epsilon_greedy(s, self.epsilon)

                # X acts → s1
                s1 = apply_move(s, a, X)

                # if terminal after X move: update & finish episode
                if winner(s1) is not None or not legal_moves(s1):
                    r = terminal_reward(s1, X)
                    self.Q[s][a] += self.alpha * (r - self.Q[s][a])
                    break

                # O plays random at s1 → s2
                oa = random.choice(legal_moves(s1))
                s2 = apply_move(s1, oa, O)

                # reward after O's move (could be loss/draw/ongoing)
                r = terminal_reward(s2, X)

                # target: Expected SARSA
                if winner(s2) is not None or not legal_moves(s2):
                    target = r
                else:
                    exp_next = self._expected_q_next(s2, self.epsilon)  # expectation under current ε-greedy policy
                    target = r + GAMMA * exp_next

                # TD update
                self.Q[s][a] += self.alpha * (target - self.Q[s][a])

                # advance to next decision state for X
                s = s2

            # periodic evaluation logging
            if ep % self.eval_interval == 0:
                wins = self.evaluate_policy(self.eval_games)
                wr = wins / float(self.eval_games)
                self.win_rates.append(wr)
                self.eval_steps.append(ep)
                print(f"[ExpectedSARSA] Episode {ep}/{self.episodes}  |  WinRate vs random: {wr:.3f}")

    # ------------- inference (play move) -------------
    def select_move(self, state: State, player: int) -> int:
        lm = legal_moves(state)
        if not lm:
            return 0

        if player == O:
            # reuse X's policy on the negated board (indices line up in Tic-Tac-Toe)
            flipped = tuple(-v for v in state)
            table = self.Q.get(flipped, {})
            best_a, best_q = None, -1e18
            for a in lm:
                q = table.get(a, 0.0)
                if q > best_q:
                    best_q, best_a = q, a
            return best_a if best_a is not None else random.choice(lm)

        # player == X
        if random.random() < self.epsilon_eval:
            return random.choice(lm)
        best_a, _ = self._greedy_action_and_value(state)
        return best_a

    # ------------- evaluation (greedy X vs random O) -------------
    def evaluate_policy(self, games: int = 100) -> int:
        wins = 0
        for _ in range(games):
            s: State = (EMPTY,) * 9
            cur = X
            while True:
                if winner(s) is not None or not legal_moves(s):
                    break
                if cur == X:
                    a, _ = self._greedy_action_and_value(s)
                    s = apply_move(s, a, X)
                    cur = O
                else:
                    oa = random.choice(legal_moves(s))
                    s = apply_move(s, oa, O)
                    cur = X
            if winner(s) == X:
                wins += 1
        return wins
