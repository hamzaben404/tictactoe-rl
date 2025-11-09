from engine import initial_state, apply_move, winner, X, O, EMPTY, is_terminal

def test_empty_start():
    s = initial_state()
    assert all(v == EMPTY for v in s)
    assert winner(s) is None
    assert not is_terminal(s)

def test_simple_win_row():
    s = initial_state()
    s = apply_move(s, 0, X)
    s = apply_move(s, 3, O)
    s = apply_move(s, 1, X)
    s = apply_move(s, 4, O)
    s = apply_move(s, 2, X)
    assert winner(s) == X

def test_draw():
    # X O X
    # X X O
    # O X O
    s = (X, O, X,
         X, X, O,
         O, X, O)
    assert winner(s) == 0
