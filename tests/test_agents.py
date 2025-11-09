from engine import initial_state, X, O, winner, apply_move
from agents.random_agent import RandomAgent
from agents.minimax_agent import MinimaxAgent

def test_minimax_never_loses_from_start():
    mm = MinimaxAgent()
    rd = RandomAgent(seed=0)
    # Minimax as X should at least draw vs random O
    s = initial_state()
    player = X
    agents = {X: mm, O: rd}
    while True:
        move = agents[player].select_move(s, player)
        s = apply_move(s, move, player)
        w = winner(s)
        if w is not None:
            assert w in (X, 0)  # never loses as X
            break
        player = -player
