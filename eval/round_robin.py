# eval/round_robin.py
from __future__ import annotations
import itertools, csv
from typing import Dict, Callable, List
from eval.evaluate import evaluate_pair
from utils.io_utils import ensure_dir

def round_robin(
    factories: Dict[str, Callable[[], object]],
    n_games: int = 500,
    out_csv_matrix: str = "results/tournament_matrix.csv",
    out_csv_pairs: str = "results/tournament_pairs.csv"
):
    """
    Runs a round-robin: every agent vs every other agent (both directions via alternating start).
    Saves:
      - a matrix CSV WinRate(row vs col) for quick view
      - a detailed pairs CSV (one row per matchup)
    """
    ensure_dir("results")
    names = list(factories.keys())
    matrix = [[None for _ in names] for _ in names]

    # write detailed pairs file header
    with open(out_csv_pairs, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["agentA","agentB","games","A_winrate","B_winrate","draws","A_wins","B_wins"])

    for i, j in itertools.product(range(len(names)), range(len(names))):
        A, B = names[i], names[j]
        if i == j:
            matrix[i][j] = 0.50
            continue
        res = evaluate_pair(factories[A], factories[B], n_games=n_games, log_csv_path="results/eval_pair.csv", tagA=A, tagB=B)
        matrix[i][j] = round(res["A_winrate"], 4)
        # append detailed pair row
        with open(out_csv_pairs, "a", newline="") as f:
            w = csv.writer(f)
            w.writerow([A, B, n_games, round(res["A_winrate"],4), round(res["B_winrate"],4), res["draws"], res["A_wins"], res["B_wins"]])

    # save matrix CSV
    with open(out_csv_matrix, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([""] + names)
        for i, row in enumerate(matrix):
            w.writerow([names[i]] + row)

    return names, matrix
