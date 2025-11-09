# 🎮 Tic-Tac-Toe Reinforcement Learning Agents

A full Python project implementing **classical and reinforcement learning agents** to play Tic-Tac-Toe, featuring:
- Modern **Pygame UI**
- Multiple AI agents (Random, Minimax, Monte Carlo, SARSA, Q-Learning, etc.)
- Learning visualization (win-rate curves, tournament heatmaps)

---

## 🧩 Project Structure

```

tictactoe/
│
├── agents/                # RL and heuristic agents
│   ├── random_agent.py
│   ├── minimax_agent.py
│   ├── monte_carlo_agent.py
│   ├── sarsa_agent.py
│   ├── expected_sarsa_agent.py
│   ├── q_learning_agent.py
│   ├── double_q_agent.py
│   └── ...
│
├── engine/                # Game logic and state management
│   ├── board.py
│   ├── environment.py
│   └── utils.py
│
├── ui/                    # Pygame interface
│   └── pygame_app.py
│
├── plots/                 # Evaluation & visualization
│   ├── plot_learning_curves.py
│   ├── tournament_round_robin.py
│   └── tournament_heatmap.png
│
├── run_pygame.py          # Launch interactive UI
├── requirements.txt
└── README.md

````

---

## ⚙️ 1. Environment Setup


```bash

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate    # On macOS/Linux
# .venv\Scripts\activate     # On Windows

# Install dependencies
pip install -r requirements.txt
````


---

## 🧠 2. Run the Game UI

Launch the graphical interface to play against an AI agent:

```bash
python run_pygame.py
```

The menu allows you to select:

* Agent types (Random, Minimax, Monte Carlo, SARSA, Q-Learning, etc.)
* Player roles (Human vs Agent or Agent vs Agent)
* Visual effects and neon-style animations.

---

## 📈 3. Training and Evaluation

Train and visualize each agent’s learning performance.

### **Plot Learning Curves**

```bash
python -m plots.plot_learning_curves
```

This script trains Monte Carlo, SARSA, Expected SARSA, Q-Learning, and Double Q-Learning agents
and produces a learning curve figure under `plots/learning_curves.png`.

### **Run Tournament**

Run a full round-robin competition between all agents:

```bash
python -m plots.tournament_round_robin1
```

Results are saved as a **heatmap** (win rates in %) in:

```
plots/tournament_heatmap.png
```

---

## 🧑‍🏫 4. Credits

**Developed by:**
Hamza Benatmane
Under supervision of **Pr. M. Naoum**, ENSIAS (University Mohammed V, Rabat)

**Course:** Reinforcement Learning – 2IA, 2025/2026
**Reference Material:**

* Richard S. Sutton & Andrew G. Barto, *Reinforcement Learning: An Introduction (2nd Ed)*
* Phil Winder, *Reinforcement Learning: Industrial Applications of Intelligent Agents*
* Course Notes by Pr. M. Naoum