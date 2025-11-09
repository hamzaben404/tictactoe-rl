# plots/plot_learning_curves.py
import os, sys, inspect, random
import numpy as np
import matplotlib.pyplot as plt

# Make repo root importable when running as a module or script
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

# ---- import your agents ----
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
    """Construct Cls using only kwargs that appear in its __init__ signature."""
    sig = inspect.signature(Cls.__init__)
    allowed = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return Cls(**allowed)

def make_agent_constructors():
    # Common knobs (we’ll filter per-agent by signature)
    common = dict(
        episodes=15000,
        epsilon=0.10,
        epsilon_eval=0.0,
        alpha=0.10,           # TD-only agents will take this; MC will ignore (filtered out)
        eval_interval=200,
        eval_games=200,
    )
    return [
        ("MC",        lambda: filtered_ctor(MonteCarloAgent, **common)),
        ("SARSA",     lambda: filtered_ctor(SARSAAgent, **common)),
        ("ExpSARSA",  lambda: filtered_ctor(ExpectedSARSAAgent, **common)),
        ("Q-Learn",   lambda: filtered_ctor(QLearningAgent, **common)),
        ("DoubleQ",   lambda: filtered_ctor(DoubleQLearningAgent, **common)),
    ]

def main():
    seed_all(123)
    ensure_dir("plots/out")

    agent_defs = make_agent_constructors()

    plt.figure(figsize=(10, 6))
    for label, ctor in agent_defs:
        agent = ctor()  # trains in __init__
        steps = getattr(agent, "eval_steps", [])
        wrs   = getattr(agent, "win_rates", [])
        if not steps or not wrs:
            print(f"[WARN] {label} has no (eval_steps, win_rates). Skipping.")
            continue
        plt.plot(steps, [100.0*x for x in wrs], marker='o', linewidth=1.7, label=label)

    plt.xlabel("Episodes")
    plt.ylabel("Win rate vs Random (%)")
    plt.title("Learning Curves: MC / SARSA / ExpSARSA / Q-Learning / DoubleQ")
    plt.grid(True, alpha=0.35)
    plt.legend(loc="lower right")
    plt.tight_layout()

    out_png = "plots/out/learning_curves.png"
    plt.savefig(out_png, dpi=180)
    print(f"[OK] Saved {out_png}")
    plt.show()

if __name__ == "__main__":
    main()
