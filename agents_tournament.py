import itertools
import random
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from tqdm import tqdm

from engine import initial_state, apply_move, legal_moves, winner, X, O
from agents.random_agent import RandomAgent
from agents.exhaustive_agent import ExhaustiveAgent
from agents.minimax_agent import MinimaxAgent
from agents.value_iteration_agent import ValueIterationAgent
from agents.policy_iteration_agent import PolicyIterationAgent
from agents.mpi_agent import ModifiedPolicyIterationAgent
from agents.gpi_agent import GeneralizedPolicyIterationAgent


AGENT_CLASSES = {
    "Random": RandomAgent,
    "Exhaustive": ExhaustiveAgent,
    "Minimax": MinimaxAgent,
    "VI": ValueIterationAgent,
    "PI": PolicyIterationAgent,
    "MPI": ModifiedPolicyIterationAgent,
    "GPI": GeneralizedPolicyIterationAgent,
}

N_GAMES = 100  # games per matchup

def play_one_game(agent_x, agent_o):
    state = initial_state()
    player = X
    while True:
        agent = agent_x if player == X else agent_o
        move = agent.select_move(state, player)
        state = apply_move(state, move, player)
        w = winner(state)
        if w is not None:
            return w
        if not legal_moves(state):
            return 0
        player = -player

def tournament():
    results = defaultdict(lambda: {"W": 0, "L": 0, "D": 0})
    agent_names = list(AGENT_CLASSES.keys())

    for name_x, name_o in itertools.permutations(agent_names, 2):
        print(f"{name_x} vs {name_o}")
        A_x, A_o = AGENT_CLASSES[name_x](), AGENT_CLASSES[name_o]()
        wins, losses, draws = 0, 0, 0
        for _ in tqdm(range(N_GAMES), leave=False):
            w = play_one_game(A_x, A_o)
            if w == X:
                wins += 1
            elif w == O:
                losses += 1
            else:
                draws += 1
        results[name_x]["W"] += wins
        results[name_x]["L"] += losses
        results[name_x]["D"] += draws
        results[name_o]["W"] += losses
        results[name_o]["L"] += wins
        results[name_o]["D"] += draws

    return results

def plot_results(results):
    agents = list(results.keys())
    wins = [results[a]["W"] for a in agents]
    losses = [results[a]["L"] for a in agents]
    draws = [results[a]["D"] for a in agents]
    total = np.array(wins) + np.array(losses) + np.array(draws)
    win_rate = np.array(wins) / total * 100
    draw_rate = np.array(draws) / total * 100
    loss_rate = np.array(losses) / total * 100

    x = np.arange(len(agents))
    plt.figure(figsize=(10,6))
    plt.bar(x - 0.25, win_rate, 0.25, label="Win", color="green")
    plt.bar(x, draw_rate, 0.25, label="Draw", color="gray")
    plt.bar(x + 0.25, loss_rate, 0.25, label="Loss", color="red")
    plt.xticks(x, agents, rotation=45)
    plt.ylabel("Percentage (%)")
    plt.title(f"Tic-Tac-Toe Tournament ({N_GAMES} games per match)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("tournament_results.png")
    plt.show()

if __name__ == "__main__":
    results = tournament()
    print("\n=== Overall Results ===")
    for a, s in results.items():
        total = s["W"] + s["L"] + s["D"]
        winrate = 100 * s["W"] / total if total > 0 else 0
        print(f"{a:12s} | W:{s['W']:3d} L:{s['L']:3d} D:{s['D']:3d} | Win%: {winrate:5.1f}")
    plot_results(results)
