from __future__ import annotations
import random
from collections import defaultdict
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import numpy as np

from engine import State, X, O, EMPTY, legal_moves, apply_move, winner

# Hyperparameters
GAMMA     = 1.0        # episodic game
EPISODES  = 15000      # training episodes
EPSILON   = 0.10       # ε-greedy during training (on-policy)
EPSILON_EVAL = 0.0     # set >0 to keep some exploration at inference if you want

def is_x_turn(s: State) -> bool:
    x_cnt = sum(1 for v in s if v == X)
    o_cnt = sum(1 for v in s if v == O)
    return x_cnt == o_cnt

def terminal_reward(s: State, player=X) -> int:
    w = winner(s)
    if w == player: return +1
    if w == -player: return -1
    if w == 0: return 0
    return 0  # nonterminal

class MonteCarloAgent:
    """
    First-visit Monte Carlo control for Tic-Tac-Toe (X's perspective).
    - Opponent (O) is random.
    - Trains a Q(s,a) by running episodes from empty state with ε-greedy policy for X.
    - After training, uses greedy (or ε_eval-greedy) to select actions.
    """

    def __init__(self, episodes: int = EPISODES, epsilon: float = EPSILON, epsilon_eval: float = EPSILON_EVAL):
        self.episodes = episodes
        self.epsilon = epsilon
        self.epsilon_eval = epsilon_eval

        # Q and returns trackers: Q[state][action] -> value
        self.Q: Dict[State, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
        self.returns: Dict[Tuple[State, int], List[float]] = defaultdict(list)

        # Derived greedy policy π_X(s) = argmax_a Q(s,a) (computed on the fly)
        self.win_rates = []  # Initialize win_rates for logging

        # Start training
        self._train()

    # ------------- core MC control -------------
    def _train(self):
        for episode_num in range(self.episodes):
            episode: List[Tuple[State, int, int]] = []  # (state, action, reward) sequence, rewards filled at end
            s = (EMPTY,) * 9
            cur = X

            # --- generate episode until terminal ---
            while True:
                if winner(s) is not None or not legal_moves(s):
                    break

                if cur == X:
                    a = self._epsilon_greedy_action_X(s, self.epsilon)
                    s_next = apply_move(s, a, X)
                    episode.append((s, a, 0))  # reward unknown yet (filled after terminal)
                    s = s_next
                    cur = O
                else:
                    # Opponent random
                    a = random.choice(legal_moves(s))
                    s = apply_move(s, a, O)
                    cur = X

            # --- compute return G from terminal outcome for X ---
            R = terminal_reward(s, X)  # +1 / -1 / 0 at terminal
            # First-visit MC: update only first occurrence of (s,a) in this episode
            seen = set()
            for (st, act, _) in episode:
                key = (st, act)
                if key in seen:
                    continue
                seen.add(key)
                self.returns[key].append(R)
                # incremental mean
                q_list = self.returns[key]
                self.Q[st][act] = sum(q_list) / len(q_list)

            # Track win rate every 100 episodes
            if episode_num % 100 == 0:
                win_count = self.evaluate_policy()
                win_rate = win_count / 100
                self.win_rates.append(win_rate)
                # Logging progress every 100 episodes
                self.log_progress(episode_num, win_rate)

    # ------------- policy helpers -------------
    def _best_action(self, s: State) -> int:
        moves = legal_moves(s)
        if not moves:
            return 0
        # if we never saw s, default equal preference
        if s not in self.Q or not self.Q[s]:
            return random.choice(moves)
        # pick argmax over only legal moves
        best_a, best_v = None, -1e9
        for a in moves:
            v = self.Q[s].get(a, 0.0)
            if v > best_v:
                best_v, best_a = v, a
        return best_a if best_a is not None else random.choice(moves)

    def _epsilon_greedy_action_X(self, s: State, eps: float) -> int:
        moves = legal_moves(s)
        if not moves:
            return 0
        if random.random() < eps:
            return random.choice(moves)
        return self._best_action(s)

    # ------------- public API -------------
    def select_move(self, state: State, player: int) -> int:
        lm = legal_moves(state)
        if not lm:
            return 0

        if player == O:
            # Mirror board to reuse X policy: π_O(s) ≈ π_X(negate(s))
            flipped = tuple(-v for v in state)
            # We’ll act greedily on flipped (you could add ε_eval exploration if desired)
            # Map action chosen on flipped back to original indices: the indices are invariant in TicTacToe.
            # So we just read from Q[flipped] using legal moves of *original* state.
            # If Q has no info, fallback to random.
            if flipped in self.Q and self.Q[flipped]:
                # choose best legal action on original using Q of flipped
                best_a, best_v = None, -1e9
                for a in lm:
                    v = self.Q[flipped].get(a, 0.0)
                    if v > best_v:
                        best_v, best_a = v, a
                if best_a is not None:
                    return best_a
            return random.choice(lm)

        # player == X
        eps = self.epsilon_eval
        if random.random() < eps:
            return random.choice(lm)
        return self._best_action(state)

    def evaluate_policy(self, episodes: int = 100) -> int:
        """Evaluate the agent's current policy by playing against random opponent."""
        win_count = 0
        for _ in range(episodes):
            s = (EMPTY,) * 9
            cur = X
            while True:
                if winner(s) is not None or not legal_moves(s):
                    break
                if cur == X:
                    a = self._best_action(s)
                    s = apply_move(s, a, X)
                    cur = O
                else:
                    a = random.choice(legal_moves(s))
                    s = apply_move(s, a, O)
                    cur = X
            if winner(s) == X:
                win_count += 1
        return win_count

    def log_progress(self, episode_num: int, win_rate: float):
        """Log progress every 100 episodes"""
        print(f"Episode {episode_num}/{self.episodes} | Win Rate: {win_rate:.2f}")

