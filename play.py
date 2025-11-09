from __future__ import annotations
import argparse
from typing import Tuple, Dict, Callable
from engine import State, X, O, initial_state, legal_moves, apply_move, winner, render
from agents.random_agent import RandomAgent
from agents.exhaustive_agent import ExhaustiveAgent
from agents.minimax_agent import MinimaxAgent
from agents.value_iteration_agent import ValueIterationAgent
from agents.policy_iteration_agent import PolicyIterationAgent
from agents.mpi_agent import ModifiedPolicyIterationAgent
from agents.gpi_agent import GeneralizedPolicyIterationAgent
from agents.monte_carlo_agent import MonteCarloAgent
from agents.sarsa_agent import SARSAAgent
from agents.expected_sarsa_agent import ExpectedSARSAAgent
from agents.q_learning_agent import QLearningAgent
from agents.double_q_learning_agent import DoubleQLearningAgent




AGENT_FACTORIES: Dict[str, Callable[[], object]] = {
    "random":   lambda: RandomAgent(),
    "exhaustive": lambda: ExhaustiveAgent(),
    "minimax":  lambda: MinimaxAgent(),
    "VI": lambda: ValueIterationAgent(),
    "PI": lambda: PolicyIterationAgent(),
    "MPI": lambda: ModifiedPolicyIterationAgent(),
    "GPI": lambda: GeneralizedPolicyIterationAgent(),
    "MC": lambda: MonteCarloAgent(),
    "SARSA": lambda: SARSAAgent(),
    "ExpSARSA": lambda: ExpectedSARSAAgent(),
    "Q-Learning": lambda: QLearningAgent(),
    "DoubleQ": lambda: DoubleQLearningAgent(),
}

def play_one(x_agent, o_agent, verbose: bool=False) -> int:
    """Return winner: 1 (X), -1 (O), 0 (draw)."""
    state: State = initial_state()
    player = X
    agents = {X: x_agent, O: o_agent}
    if verbose:
        print(render(state))
        print()

    while True:
        move = agents[player].select_move(state, player)
        state = apply_move(state, move, player)
        if verbose:
            print(f"{'X' if player==1 else 'O'} plays {move}")
            print(render(state), "\n")

        w = winner(state)
        if w is not None:
            return w
        player = -player

def series(x_name: str, o_name: str, games: int, verbose: bool=False) -> Tuple[int,int,int]:
    """Run a series while swapping first-player every game for fairness."""
    x_factory = AGENT_FACTORIES[x_name]
    o_factory = AGENT_FACTORIES[o_name]
    x_w, o_w, d = 0, 0, 0
    for g in range(games):
        # fresh instances (fresh caches) per game keeps it fair/repeatable
        x_agent = x_factory()
        o_agent = o_factory()
        # swap starters every other game
        if g % 2 == 0:
            res = play_one(x_agent, o_agent, verbose=verbose)
        else:
            # When swapping, flip result sign
            res = -play_one(o_agent, x_agent, verbose=verbose)
        if res == 1: x_w += 1
        elif res == -1: o_w += 1
        else: d += 1
    return x_w, o_w, d

def main():
    p = argparse.ArgumentParser(description="Tic-Tac-Toe agent vs agent")
    p.add_argument("--x", choices=AGENT_FACTORIES.keys(), default="minimax")
    p.add_argument("--o", choices=AGENT_FACTORIES.keys(), default="random")
    p.add_argument("--games", type=int, default=50)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    x_w, o_w, d = series(args.x, args.o, args.games, verbose=args.verbose)
    print(f"X({args.x}) vs O({args.o}) — Games: {args.games}")
    print(f"X wins: {x_w} | O wins: {o_w} | Draws: {d}")

if __name__ == "__main__":
    main()
