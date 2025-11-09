# plots/tournament_round_robin.py
import os, sys, csv, inspect, random
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple

# Make repo root importable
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

def seed_all(seed=123):
    random.seed(seed)
    np.random.seed(seed)

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def filtered_ctor(Cls, **kwargs):
    sig = inspect.signature(Cls.__init__)
    allowed = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return Cls(**allowed)

def play_one_game(agent_X, agent_O) -> int:
    """Returns winner: +1 (X), -1 (O), 0 (draw)"""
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

def matchup(agentA_ctor, agentB_ctor, games=1000) -> Tuple[float, float, float]:
    """Return (win_rate_A, win_rate_B, draw_rate) over `games` with alternating first player."""
    wins_A = wins_B = draws = 0
    for g in range(games):
        if g % 2 == 0:
            aX = agentA_ctor()
            aO = agentB_ctor()
            res = play_one_game(aX, aO)
            if res == X: wins_A += 1
            elif res == O: wins_B += 1
            else: draws += 1
        else:
            aX = agentB_ctor()
            aO = agentA_ctor()
            res = play_one_game(aX, aO)
            if res == X: wins_B += 1
            elif res == O: wins_A += 1
            else: draws += 1
    total = float(games)
    return wins_A/total*100.0, wins_B/total*100.0, draws/total*100.0

def make_factories():
    """Factories must produce evaluation-ready agents (ε_eval=0 and pre-trained if needed)."""
    common = dict(
        episodes=15000,
        epsilon=0.10,
        epsilon_eval=0.0,
        alpha=0.10,
        eval_interval=200,
        eval_games=200,
    )
    entries = [
        ("Random",       lambda: RandomAgent()),
        ("Exhaustive",   lambda: ExhaustiveAgent()),
        ("Minimax",      lambda: MinimaxAgent()),
        ("MC",           lambda: filtered_ctor(MonteCarloAgent, **common)),
        ("SARSA",        lambda: filtered_ctor(SARSAAgent, **common)),
        ("ExpSARSA",     lambda: filtered_ctor(ExpectedSARSAAgent, **common)),
        ("Q-Learn",      lambda: filtered_ctor(QLearningAgent, **common)),
        ("DoubleQ",      lambda: filtered_ctor(DoubleQLearningAgent, **common)),
    ]
    return entries

def save_csv(matrix: np.ndarray, labels: List[str], path: str):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([""] + labels)
        for i, row in enumerate(matrix):
            writer.writerow([labels[i]] + [f"{v:.1f}" for v in row])

def plot_heatmap(matrix: np.ndarray, labels: List[str], out_png: str, title: str):
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(matrix, aspect='auto')
    cbar = plt.colorbar(im)
    cbar.set_label("Win rate of row agent vs column agent (%)")

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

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
    seed_all(123)
    ensure_dir("plots/out")

    entries = make_factories()
    labels  = [name for name, _ in entries]
    n = len(entries)

    M = np.zeros((n, n), dtype=float)  # win rate of row vs column
    GAMES = 200  # you can reduce for quick runs

    for i, (name_i, ctor_i) in enumerate(entries):
        for j, (name_j, ctor_j) in enumerate(entries):
            if i == j:
                M[i, j] = 50.0
                continue
            print(f"[RUN] {name_i} vs {name_j} ...")
            wr_i, wr_j, dr = matchup(ctor_i, ctor_j, games=GAMES)
            M[i, j] = wr_i
            print(f"      -> {name_i} WR={wr_i:.1f}%, {name_j} WR={wr_j:.1f}%, Draw={dr:.1f}%")

    csv_path = "plots/out/tournament_matrix.csv"
    save_csv(M, labels, csv_path)
    print(f"[OK] Saved {csv_path}")

    heatmap_png = "plots/out/tournament_heatmap.png"
    plot_heatmap(M, labels, heatmap_png, title="Round-Robin Tournament Win Rates")

if __name__ == "__main__":
    main()
