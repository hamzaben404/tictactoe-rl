from __future__ import annotations
import random
from collections import defaultdict
from typing import Dict, List, Tuple

from engine import State, X, O, EMPTY, legal_moves, apply_move, winner

# ===== Hyperparameters (feel free to tweak) =====
GAMMA          = 1.0         # episodic game, short horizon
EPISODES       = 15000
EPSILON        = 0.10        # exploration during training
EPSILON_EVAL   = 0.0         # exploration during evaluation
ALPHA          = 0.10        # learning rate
EVAL_INTERVAL  = 200         # log every N episodes
EVAL_GAMES     = 200         # games per eval

def terminal_reward(s: State, player=X) -> int:
    w = winner(s)
    if w == player:  return +1
    if w == -player: return -1
    if w == 0:       return 0
    return 0

class QLearningAgent:
    """
    Tabular Q-learning (off-policy TD control) for Tic-Tac-Toe, X's perspective.
    Training opponent model: O plays uniformly at random.
    Update uses max_a' Q(s', a') (greedy target), independent of the behavior action.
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

        # Q-table: Q[s][a] -> value
        self.Q: Dict[State, Dict[int, float]] = defaultdict(lambda: defaultdict(float))

        # logs
        self.win_rates: List[float] = []   # fraction vs random, each eval_interval
        self.eval_steps: List[int]  = []   # episode indices

        self._train()

    # ---------- helpers ----------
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

    def _max_q_next(self, s: State) -> float:
        moves = legal_moves(s)
        if not moves:
            return 0.0
        table = self.Q[s]
        return max((table.get(a, 0.0) for a in moves), default=0.0)

    def _epsilon_greedy(self, s: State, epsilon: float) -> int:
        moves = legal_moves(s)
        if not moves:
            return 0
        if random.random() < epsilon:
            return random.choice(moves)
        a, _ = self._greedy_action_and_value(s)
        return a

    # ---------- training loop (Q-learning) ----------
    def _train(self):
        for ep in range(1, self.episodes + 1):
            s: State = (EMPTY,) * 9

            while True:
                # X picks action by ε-greedy (behavior policy)
                a = self._epsilon_greedy(s, self.epsilon)

                # X acts -> s1
                s1 = apply_move(s, a, X)

                # if terminal after X move: one-step update with terminal reward
                if winner(s1) is not None or not legal_moves(s1):
                    r = terminal_reward(s1, X)
                    target = r  # no bootstrap at terminal
                    self.Q[s][a] += self.alpha * (target - self.Q[s][a])
                    break

                # O random move at s1 -> s2
                oa = random.choice(legal_moves(s1))
                s2 = apply_move(s1, oa, O)
                r  = terminal_reward(s2, X)

                # Q-learning target uses max_a' Q(s2, a') (off-policy)
                if winner(s2) is not None or not legal_moves(s2):
                    target = r
                else:
                    target = r + GAMMA * self._max_q_next(s2)

                # TD update
                self.Q[s][a] += self.alpha * (target - self.Q[s][a])

                # advance to next X decision state
                s = s2

            # periodic evaluation
            if ep % self.eval_interval == 0:
                wins = self.evaluate_policy(self.eval_games)
                wr = wins / float(self.eval_games)
                self.win_rates.append(wr)
                self.eval_steps.append(ep)
                print(f"[Q-Learning] Episode {ep}/{self.episodes}  |  WinRate vs random: {wr:.3f}")

    # ---------- inference API ----------
    def select_move(self, state: State, player: int) -> int:
        lm = legal_moves(state)
        if not lm:
            return 0

        if player == O:
            # reuse X's greedy policy on negated board (indices align)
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
        a, _ = self._greedy_action_and_value(state)
        return a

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
