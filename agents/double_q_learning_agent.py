from __future__ import annotations
import random
from collections import defaultdict
from typing import Dict, List, Tuple

from engine import State, X, O, EMPTY, legal_moves, apply_move, winner

# ===== Hyperparameters (tweak as you like) =====
GAMMA          = 1.0
EPISODES       = 15000
EPSILON        = 0.10        # exploration during training
EPSILON_EVAL   = 0.0         # exploration during evaluation
ALPHA          = 0.10        # learning rate
EVAL_INTERVAL  = 200         # evaluate/log every N episodes
EVAL_GAMES     = 200         # games per evaluation batch

def terminal_reward(s: State, player=X) -> int:
    w = winner(s)
    if w == player:  return +1
    if w == -player: return -1
    if w == 0:       return 0
    return 0

class DoubleQLearningAgent:
    """
    Tabular Double Q-Learning (van Hasselt, 2010) for Tic-Tac-Toe, X's perspective.
    Two value tables Q1 and Q2 reduce overestimation bias:
      - With 50% chance update Q1 using argmax from Q1 and value from Q2
      - Otherwise update Q2 using argmax from Q2 and value from Q1
    Behavior policy during training: ε-greedy wrt Q1+Q2 (ties random).
    Opponent (O) during training/eval: random.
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

        # Two separate tables
        self.Q1: Dict[State, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
        self.Q2: Dict[State, Dict[int, float]] = defaultdict(lambda: defaultdict(float))

        # Logs
        self.win_rates: List[float] = []
        self.eval_steps: List[int]  = []

        self._train()

    # ---------- helpers ----------
    def _all_q(self, s: State) -> Dict[int, float]:
        """Pointwise sum Q1+Q2 (used for acting/greedy)."""
        moves = legal_moves(s)
        out = {}
        t1, t2 = self.Q1[s], self.Q2[s]
        for a in moves:
            out[a] = t1.get(a, 0.0) + t2.get(a, 0.0)
        return out

    def _greedy_action(self, s: State) -> int:
        moves = legal_moves(s)
        if not moves:
            return 0
        qs = self._all_q(s)
        best_a, best_q = None, -1e18
        for a in moves:
            if qs.get(a, 0.0) > best_q:
                best_q, best_a = qs[a], a
        return best_a if best_a is not None else random.choice(moves)

    def _epsilon_greedy(self, s: State, eps: float) -> int:
        moves = legal_moves(s)
        if not moves:
            return 0
        if random.random() < eps:
            return random.choice(moves)
        return self._greedy_action(s)

    def _argmax_from(self, table: Dict[State, Dict[int, float]], s: State) -> int:
        moves = legal_moves(s)
        if not moves:
            return 0
        t = table[s]
        best_a, best_q = None, -1e18
        for a in moves:
            q = t.get(a, 0.0)
            if q > best_q:
                best_q, best_a = q, a
        return best_a if best_a is not None else random.choice(moves)

    # ---------- training loop (Double Q-Learning) ----------
    def _train(self):
        for ep in range(1, self.episodes + 1):
            s: State = (EMPTY,) * 9

            while True:
                # X picks behavior action from ε-greedy over Q1+Q2
                a = self._epsilon_greedy(s, self.epsilon)

                # X acts -> s1
                s1 = apply_move(s, a, X)

                # terminal after X
                if winner(s1) is not None or not legal_moves(s1):
                    r = terminal_reward(s1, X)
                    # update either table (bootstrap 0)
                    if random.random() < 0.5:
                        self.Q1[s][a] += self.alpha * (r - self.Q1[s][a])
                    else:
                        self.Q2[s][a] += self.alpha * (r - self.Q2[s][a])
                    break

                # O random move -> s2
                oa = random.choice(legal_moves(s1))
                s2 = apply_move(s1, oa, O)
                r  = terminal_reward(s2, X)

                # Terminal after O?
                if winner(s2) is not None or not legal_moves(s2):
                    target = r
                    if random.random() < 0.5:
                        self.Q1[s][a] += self.alpha * (target - self.Q1[s][a])
                    else:
                        self.Q2[s][a] += self.alpha * (target - self.Q2[s][a])
                    break
                else:
                    # Non-terminal: choose which table to update
                    if random.random() < 0.5:
                        # Update Q1 using argmax from Q1 and value from Q2
                        a_star = self._argmax_from(self.Q1, s2)
                        target = r + GAMMA * self.Q2[s2].get(a_star, 0.0)
                        self.Q1[s][a] += self.alpha * (target - self.Q1[s][a])
                    else:
                        # Update Q2 using argmax from Q2 and value from Q1
                        a_star = self._argmax_from(self.Q2, s2)
                        target = r + GAMMA * self.Q1[s2].get(a_star, 0.0)
                        self.Q2[s][a] += self.alpha * (target - self.Q2[s][a])

                    # advance to next X decision state
                    s = s2

            # periodic evaluation
            if ep % self.eval_interval == 0:
                wins = self.evaluate_policy(self.eval_games)
                wr = wins / float(self.eval_games)
                self.win_rates.append(wr)
                self.eval_steps.append(ep)
                print(f"[DoubleQ] Episode {ep}/{self.episodes}  |  WinRate vs random: {wr:.3f}")

    # ---------- inference (play move) ----------
    def select_move(self, state: State, player: int) -> int:
        lm = legal_moves(state)
        if not lm:
            return 0

        if player == O:
            # reuse X policy on negated board (indices align)
            flipped = tuple(-v for v in state)
            # greedy on Q1+Q2 of flipped
            moves = lm
            t1 = self.Q1.get(flipped, {})
            t2 = self.Q2.get(flipped, {})
            best_a, best_q = None, -1e18
            for a in moves:
                q = t1.get(a, 0.0) + t2.get(a, 0.0)
                if q > best_q:
                    best_q, best_a = q, a
            return best_a if best_a is not None else random.choice(moves)

        # player == X
        if random.random() < self.epsilon_eval:
            return random.choice(lm)
        return self._greedy_action(state)

    # ---------- evaluation: greedy X vs random O ----------
    def evaluate_policy(self, games: int = 100) -> int:
        wins = 0
        for _ in range(games):
            s: State = (EMPTY,) * 9
            cur = X
            while True:
                if winner(s) is not None or not legal_moves(s):
                    break
                if cur == X:
                    a = self._greedy_action(s)
                    s = apply_move(s, a, X)
                    cur = O
                else:
                    oa = random.choice(legal_moves(s))
                    s = apply_move(s, oa, O)
                    cur = X
            if winner(s) == X:
                wins += 1
        return wins
