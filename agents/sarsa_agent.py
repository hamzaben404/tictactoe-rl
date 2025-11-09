from __future__ import annotations
import random
from collections import defaultdict
from typing import Dict, List, Tuple

from engine import State, X, O, EMPTY, legal_moves, apply_move, winner

# ---- Hyperparameters (tweak freely) ----
GAMMA          = 1.0
EPISODES       = 15000
EPSILON        = 0.10     # exploration during training
EPSILON_EVAL   = 0.0      # exploration during evaluation/inference
ALPHA          = 0.10     # learning rate
EVAL_INTERVAL  = 200      # log/measure every N episodes
EVAL_GAMES     = 200      # games per evaluation batch

def terminal_reward(s: State, player=X) -> int:
    """Terminal payoff from 'player' perspective. Non-terminal → 0."""
    w = winner(s)
    if w == player:   return +1
    if w == -player:  return -1
    if w == 0:        return 0
    return 0

class SARSAAgent:
    """
    On-policy SARSA for Tic-Tac-Toe (X's perspective).
    Environment model: opponent O plays uniformly at random.
    Update happens only on X's decision states (after O moves).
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
        self.win_rates: List[float] = []     # fraction (0..1) every eval_interval
        self.eval_steps: List[int]  = []     # x-axis (episodes)

        self._train()

    # ---------------- core SARSA training ----------------
    def _train(self):
        for ep in range(1, self.episodes + 1):
            s: State = (EMPTY,) * 9

            # choose initial action for X via ε-greedy on s
            a = self._epsilon_greedy(s, self.epsilon)

            while True:
                # X plays a at s → s1
                s1 = apply_move(s, a, X)

                # if terminal after X move, update and finish
                if winner(s1) is not None or not legal_moves(s1):
                    r = terminal_reward(s1, X)
                    self.Q[s][a] += self.alpha * (r - self.Q[s][a])
                    break

                # O plays random at s1 → s2
                oa = random.choice(legal_moves(s1))
                s2 = apply_move(s1, oa, O)

                # compute immediate reward after O's move (could be loss/draw/ongoing)
                r = terminal_reward(s2, X)

                if winner(s2) is not None or not legal_moves(s2):
                    # terminal: bootstrap term is 0
                    target = r
                    self.Q[s][a] += self.alpha * (target - self.Q[s][a])
                    break
                else:
                    # pick next action a2 on s2 using ε-greedy (on-policy)
                    a2 = self._epsilon_greedy(s2, self.epsilon)
                    target = r + GAMMA * self.Q[s2][a2]
                    self.Q[s][a] += self.alpha * (target - self.Q[s][a])

                    # advance (SARSA: (s,a) ← (s2,a2))
                    s, a = s2, a2

            # periodic evaluation logging
            if ep % self.eval_interval == 0:
                wins = self.evaluate_policy(self.eval_games)
                win_rate = wins / float(self.eval_games)
                self.win_rates.append(win_rate)
                self.eval_steps.append(ep)
                print(f"[SARSA] Episode {ep}/{self.episodes}  |  WinRate vs random: {win_rate:.3f}")

    # ----------------- policy helpers -----------------
    def _epsilon_greedy(self, s: State, eps: float) -> int:
        moves = legal_moves(s)
        if not moves:
            return 0
        if random.random() < eps:
            return random.choice(moves)
        return self._greedy_action(s)

    def _greedy_action(self, s: State) -> int:
        moves = legal_moves(s)
        if not moves:
            return 0
        best_a, best_q = None, -1e18
        table = self.Q[s]
        for a in moves:
            q = table.get(a, 0.0)
            if q > best_q:
                best_q, best_a = q, a
        return best_a if best_a is not None else random.choice(moves)

    # ----------------- inference API -----------------
    def select_move(self, state: State, player: int) -> int:
        lm = legal_moves(state)
        if not lm:
            return 0

        if player == O:
            # reuse X's policy on the negated board (indices align in Tic-Tac-Toe)
            flipped = tuple(-v for v in state)
            # greedy by default for evaluation
            moves = lm
            best_a, best_q = None, -1e18
            table = self.Q.get(flipped, {})
            for a in moves:
                q = table.get(a, 0.0)
                if q > best_q:
                    best_q, best_a = q, a
            return best_a if best_a is not None else random.choice(moves)

        # player == X
        if random.random() < self.epsilon_eval:
            return random.choice(lm)
        return self._greedy_action(state)

    # ----------------- evaluation -----------------
    def evaluate_policy(self, games: int = 100) -> int:
        """Greedy X vs random O for 'games' episodes. Returns X win count."""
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
