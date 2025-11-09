# eval/evaluate.py
from __future__ import annotations
import random, statistics
from typing import Callable, Dict, Tuple
from engine import State, X, O, EMPTY, legal_moves, apply_move, winner
from utils.io_utils import ensure_dir, append_csv, timestamp

def play_one_game(agent_x, agent_o, first_player: int = X, max_plies: int = 9) -> Tuple[int,int,int]:
    """
    Returns (result, plies, who_started) with result ∈ {+1 (X win), -1 (O win), 0 (draw)}.
    """
    s: State = (EMPTY,) * 9
    cur = first_player
    plies = 0
    while True:
        if winner(s) is not None or not legal_moves(s) or plies >= max_plies:
            break
        if cur == X:
            a = agent_x.select_move(s, X)
            s = apply_move(s, a, X)
            cur = O
        else:
            a = agent_o.select_move(s, O)
            s = apply_move(s, a, O)
            cur = X
        plies += 1
    w = winner(s)
    if w == X:  return (+1, plies, first_player)
    if w == O:  return (-1, plies, first_player)
    return (0, plies, first_player)

def evaluate_pair(
    agentA_factory: Callable[[], object],
    agentB_factory: Callable[[], object],
    n_games: int = 1000,
    alternate_first: bool = True,
    log_csv_path: str = "results/eval_pair.csv",
    tagA: str | None = None,
    tagB: str | None = None,
    seed: int | None = 123
) -> Dict:
    """
    Runs agentA vs agentB for n_games. Logs one CSV summary row.
    Returns dict with detailed stats.
    """
    if seed is not None:
        random.seed(seed)

    agentA = agentA_factory()
    agentB = agentB_factory()

    A_wins = B_wins = draws = 0
    plies_list = []

    who_first = X
    for g in range(n_games):
        if alternate_first:
            who_first = X if (g % 2 == 0) else O
        if who_first == X:
            res, plies, _ = play_one_game(agentA, agentB, first_player=X)
            # res:+1 means X=agentA won
            if res == +1: A_wins += 1
            elif res == -1: B_wins += 1
            else: draws += 1
        else:
            res, plies, _ = play_one_game(agentA, agentB, first_player=O)
            # when O starts, X is agentB; res:+1 means X (=agentB) won → B_wins
            if res == +1: B_wins += 1
            elif res == -1: A_wins += 1
            else: draws += 1
        plies_list.append(plies)

    A_wr = A_wins / n_games
    B_wr = B_wins / n_games
    avg_plies = statistics.mean(plies_list) if plies_list else 0.0

    nameA = tagA or agentA.__class__.__name__
    nameB = tagB or agentB.__class__.__name__

    header = ["timestamp", "agentA", "agentB", "games", "A_wins", "B_wins", "draws", "A_winrate", "B_winrate", "avg_plies"]
    row = [timestamp(), nameA, nameB, n_games, A_wins, B_wins, draws, round(A_wr,4), round(B_wr,4), round(avg_plies,3)]
    append_csv(log_csv_path, header, row)

    return {
        "agentA": nameA, "agentB": nameB, "games": n_games,
        "A_wins": A_wins, "B_wins": B_wins, "draws": draws,
        "A_winrate": A_wr, "B_winrate": B_wr, "avg_plies": avg_plies
    }
