# plots/tournament_round_robin1.py
# Fast round-robin tournament: pretrain RL agents ONCE, reuse across all matchups.

import os
import sys
import csv
import random
import inspect
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt

# --- Make repo root importable when running as module or script ---
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

# ---- engine primitives ----
from engine import State, X, O, EMPTY, legal_moves, apply_move, winner

# ---- agents (add/remove as you like) ----
from agents.random_agent import RandomAgent
from agents.exhaustive_agent import ExhaustiveAgent
from agents.minimax_agent import MinimaxAgent

from agents.monte_carlo_agent import MonteCarloAgent
from agents.sarsa_agent import SARSAAgent
from agents.expected_sarsa_agent import ExpectedSARSAAgent
from agents.q_learning_agent import QLearningAgent
from agents.double_q_learning_agent import DoubleQLearningAgent

# ------------------ KNOBS (tune for speed/accuracy) ------------------
SEED        = 123
GAMES       = 200          # quick run; bump to 1000 for final report
EPISODES    = 8000         # quick pretraining; bump to 15000 for final report
EPSILON     = 0.10
ALPHA       = 0.10
EVAL_INT    = 400
EVAL_GAMES  = 200
OUT_DIR     = "plots/out"
# ---------------------------------------------------------------------

def seed_all(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def play_one_game(agent_X, agent_O) -> int:
    """Play a single game. Return winner: +1 (X), -1 (O), 0 (draw)."""
    # If agents expose a reset() for per-game cleanup, call it:
    for ag in (agent_X, agent_O):
        reset = getattr(ag, "reset", None)
        if callable(reset):
            reset()

    s: State = (EMPTY,) * 9
    cur = X
    while True:
        if winner(s) is not None or not legal_moves(s):
            break
        if cur == X:
            a = agent_X.select_move(s, X)
            s = apply_move(s, a, X)
            cur = O
        else:
            a = agent_O.select_move(s, O)
            s = apply_move(s, a, O)
            cur = X
    w = winner(s)
    return 0 if w is None else w

def matchup_reuse(pretrained_A, pretrained_B, games=GAMES) -> Tuple[float, float, float]:
    """
    Reuse trained agents; alternate who starts; no retraining per game.
    Returns (win_rate_A, win_rate_B, draw_rate) in percent.
    """
    wins_A = wins_B = draws = 0
    for g in range(games):
        if g % 2 == 0:
            aX, aO = pretrained_A, pretrained_B
            res = play_one_game(aX, aO)
            if res == X: wins_A += 1
            elif res == O: wins_B += 1
            else: draws += 1
        else:
            aX, aO = pretrained_B, pretrained_A
            res = play_one_game(aX, aO)
            if res == X: wins_B += 1
            elif res == O: wins_A += 1
            else: draws += 1

    total = float(games)
    return wins_A/total*100.0, wins_B/total*100.0, draws/total*100.0

def _filtered_kwargs(Cls, src: dict) -> dict:
    """Keep only kwargs that the class __init__ accepts."""
    sig = inspect.signature(Cls.__init__)
    return {k: v for k, v in src.items() if k in sig.parameters}

def build_agents_once():
    """
    Pre-train RL agents ONCE (episodes = EPISODES).
    Classical agents are stateless; just instantiate once.
    All RL agents act greedily at eval (epsilon_eval=0.0).
    """
    rl_args = dict(
        episodes=EPISODES,
        epsilon=EPSILON,
        epsilon_eval=0.0,   # greedy at evaluation
        alpha=ALPHA,
        eval_interval=EVAL_INT,
        eval_games=EVAL_GAMES,
    )

    roster = [
        ("Random",     RandomAgent()),
        ("Exhaustive", ExhaustiveAgent()),
        ("Minimax",    MinimaxAgent()),
        ("MC",         MonteCarloAgent(**_filtered_kwargs(MonteCarloAgent, rl_args))),
        ("SARSA",      SARSAAgent(**_filtered_kwargs(SARSAAgent, rl_args))),
        ("ExpSARSA",   ExpectedSARSAAgent(**_filtered_kwargs(ExpectedSARSAAgent, rl_args))),
        ("Q-Learn",    QLearningAgent(**_filtered_kwargs(QLearningAgent, rl_args))),
        ("DoubleQ",    DoubleQLearningAgent(**_filtered_kwargs(DoubleQLearningAgent, rl_args))),
    ]
    return roster

def save_csv(matrix: np.ndarray, labels: List[str], path: str):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([""] + labels)
        for i, row in enumerate(matrix):
            w.writerow([labels[i]] + [f"{v:.1f}" for v in row])

def plot_heatmap(matrix: np.ndarray, labels: List[str], out_png: str, title: str):
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(matrix, aspect='auto')
    cbar = plt.colorbar(im)
    cbar.set_label("Win rate of row agent vs column agent (%)")

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    # overlay values
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{matrix[i,j]:.0f}", ha="center", va="center", fontsize=8, color="w")

    ax.set_xlabel("Opponent")
    ax.set_ylabel("Agent")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    print(f"[OK] Saved {out_png}")
    plt.show()

def main():
    seed_all()
    ensure_dir(OUT_DIR)

    roster = build_agents_once()  # build/train ONCE
    labels = [name for name, _ in roster]
    n = len(roster)

    M = np.zeros((n, n), dtype=float)  # win rate of row vs column
    for i, (name_i, agent_i) in enumerate(roster):
        for j, (name_j, agent_j) in enumerate(roster):
            if i == j:
                M[i, j] = 50.0
                continue
            print(f"[RUN] {name_i} vs {name_j} …")
            wr_i, wr_j, dr = matchup_reuse(agent_i, agent_j, games=GAMES)
            M[i, j] = wr_i
            print(f"      -> {name_i} WR={wr_i:.1f}%, {name_j} WR={wr_j:.1f}%, Draw={dr:.1f}%")

    csv_path = os.path.join(OUT_DIR, "tournament_matrix.csv")
    heatmap_png = os.path.join(OUT_DIR, "tournament_heatmap.png")

    save_csv(M, labels, csv_path)
    plot_heatmap(M, labels, heatmap_png,
                 title=f"Round-Robin Tournament (Games={GAMES}, Episodes={EPISODES})")

    print(f"[OK] Saved CSV: {csv_path}")

if __name__ == "__main__":
    main()
