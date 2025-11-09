# ui/tkinter_app.py

from __future__ import annotations
import tkinter as tk
from tkinter import ttk, messagebox
from typing import Callable, Dict
from engine import (
    State, X, O, EMPTY,
    initial_state, legal_moves, apply_move, winner, render
)
from agents.random_agent import RandomAgent
from agents.exhaustive_agent import ExhaustiveAgent
from agents.minimax_agent import MinimaxAgent

AGENT_FACTORIES: Dict[str, Callable[[], object]] = {
    "Human":    lambda: None,            # sentinel for human
    "Random":   lambda: RandomAgent(),
    "Exhaustive": lambda: ExhaustiveAgent(),
    "Minimax":  lambda: MinimaxAgent(),
}

PREF_ORDER = [4, 0, 2, 6, 8, 1, 3, 5, 7]  # for nice hints when ties

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Tic-Tac-Toe — Agents")
        self.resizable(False, False)

        # ---- Top controls
        control = ttk.Frame(self, padding=8)
        control.grid(row=0, column=0, sticky="ew")

        ttk.Label(control, text="X:").grid(row=0, column=0, padx=(0,4))
        self.x_choice = ttk.Combobox(control, values=list(AGENT_FACTORIES.keys()), state="readonly", width=12)
        self.x_choice.set("Human")
        self.x_choice.grid(row=0, column=1, padx=(0,12))

        ttk.Label(control, text="O:").grid(row=0, column=2, padx=(0,4))
        self.o_choice = ttk.Combobox(control, values=list(AGENT_FACTORIES.keys()), state="readonly", width=12)
        self.o_choice.set("Minimax")
        self.o_choice.grid(row=0, column=3, padx=(0,12))

        self.start_btn = ttk.Button(control, text="New Game", command=self.new_game)
        self.start_btn.grid(row=0, column=4, padx=(0,12))

        self.hint_btn = ttk.Button(control, text="Hint (X/O)", command=self.hint)
        self.hint_btn.grid(row=0, column=5)

        # ---- Status
        self.status_var = tk.StringVar(value="Set players and click New Game.")
        status = ttk.Label(self, textvariable=self.status_var, padding=(8,0))
        status.grid(row=1, column=0, sticky="ew")

        # ---- Board
        self.board_frame = ttk.Frame(self, padding=8)
        self.board_frame.grid(row=2, column=0)

        self.buttons: list[tk.Button] = []
        for r in range(3):
            for c in range(3):
                idx = 3*r + c
                b = tk.Button(
                    self.board_frame, text=" ", width=4, height=2,
                    font=("Arial", 24), relief="raised",
                    command=lambda i=idx: self.on_click(i)
                )
                b.grid(row=r, column=c, padx=4, pady=4, sticky="nsew")
                self.buttons.append(b)

        # ---- Game state
        self.state: State = initial_state()
        self.current_player: int = X
        self.x_agent = None
        self.o_agent = MinimaxAgent()

        # keyboard shortcuts
        self.bind("<n>", lambda e: self.new_game())
        self.bind("<h>", lambda e: self.hint())

        self.update_board()
        self.after(50, self.maybe_ai_move)  # in case X is AI at start

    # ------------- Helpers
    def symbol(self, v: int) -> str:
        return "X" if v == X else ("O" if v == O else " ")

    def set_status(self, msg: str):
        self.status_var.set(msg)

    def update_board(self):
        for i, b in enumerate(self.buttons):
            b.config(text=self.symbol(self.state[i]))
            b.config(state=("normal" if self.state[i]==EMPTY and winner(self.state) is None and self.current_player == X or self.current_player == O else "normal"))
        # gray-out finished board
        if winner(self.state) is not None:
            for b in self.buttons:
                b.config(relief="sunken")

    def new_game(self):
        self.state = initial_state()
        self.current_player = X
        self.x_agent = self.make_agent(self.x_choice.get())
        self.o_agent = self.make_agent(self.o_choice.get())
        self.set_status("Game started. X to move.")
        for b in self.buttons:
            b.config(relief="raised")
        self.update_board()
        self.after(50, self.maybe_ai_move)

    def make_agent(self, name: str):
        return AGENT_FACTORIES[name]()  # None if Human

    def on_click(self, idx: int):
        if winner(self.state) is not None:
            return
        agent = self.x_agent if self.current_player == X else self.o_agent
        if agent is not None:
            return  # AI turn; ignore clicks
        if self.state[idx] != EMPTY:
            return
        self.apply_and_continue(idx)

    def apply_and_continue(self, move: int):
        self.state = apply_move(self.state, move, self.current_player)
        self.current_player = -self.current_player
        self.update_board()

        w = winner(self.state)
        if w is not None:
            if w == 0:
                self.set_status("Draw!")
            else:
                self.set_status(f"{'X' if w==1 else 'O'} wins!")
            return
        self.set_status(f"{'X' if self.current_player==1 else 'O'} to move.")
        self.after(50, self.maybe_ai_move)

    def maybe_ai_move(self):
        if winner(self.state) is not None:
            return
        agent = self.x_agent if self.current_player == X else self.o_agent
        if agent is None:
            return  # human to move
        move = agent.select_move(self.state, X if self.current_player==X else O)
        self.apply_and_continue(move)

    def hint(self):
        if winner(self.state) is not None:
            return
        # Always use Minimax for hint
        mm = MinimaxAgent()
        lm = set(legal_moves(self.state))
        if not lm:
            return
        best = None
        best_val = -2
        # consult internal search via select_move
        hint_move = mm.select_move(self.state, self.current_player)
        if hint_move not in lm:
            # fallback: pick first legal (shouldn't happen)
            hint_move = next(iter(lm))
        # flash the hinted button
        btn = self.buttons[hint_move]
        orig_bg = btn.cget("bg")
        btn.config(bg="#FFFF99")
        self.after(300, lambda: btn.config(bg=orig_bg))
        self.set_status(f"Hint: play at cell {hint_move}.")
        # (no automatic move; just guide)
        
def launch():
    App().mainloop()

if __name__ == "__main__":
    launch()
