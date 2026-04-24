# RL-DVFS Simulator
### Reinforcement Learning Based Dynamic Voltage and Frequency Scaling for Energy Efficient Operating Systems

**CS 454 — Operating Systems | CCET Chandigarh**  
**Sparsh Chopra (CO24365) & Shruti (CO24362) | Guide: Dr. Sudhakar Kumar**

---

## 🚀 Quick Start

```bash
# 1. Navigate to project folder
cd "rl_dvfs_project"

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

The app opens at **http://localhost:8501** in your browser.

---

## 📁 Project Structure

```
rl_dvfs_project/
├── app.py                  ← Main Streamlit app (5-page dashboard)
├── config.py               ← All constants and hyperparameters
├── requirements.txt
├── environment/
│   ├── cpu_env.py          ← Custom Gym-style CPU environment
│   └── workload_gen.py     ← 4 workload profiles
├── agents/
│   ├── rl_agent.py         ← DQN agent (pure NumPy neural network)
│   ├── baseline_agents.py  ← 4 classical Linux DVFS governors
│   └── replay_buffer.py    ← Experience replay memory
├── models/
│   ├── energy_model.py     ← CMOS power equation model
│   └── performance_model.py← IPC-based performance scoring
├── utils/
│   ├── metrics.py          ← EDP, SLA, adaptability calculators
│   └── logger.py           ← Training history recorder
└── visualization/
    ├── plots.py            ← 12 Plotly chart functions
    └── dashboard.py        ← Reusable UI components
```

---

## 📖 How It Works

### DVFS (Dynamic Voltage and Frequency Scaling)
The OS can change CPU frequency (and voltage) in real-time. Lower frequency → less power, lower performance. This project trains an RL agent to make optimal frequency choices.

### State Space (6 features)
| Feature | Description |
|---------|-------------|
| cpu_utilization | How busy the CPU is (0–1) |
| frequency_index | Current frequency level (normalized) |
| queue_length | Pending task backlog (0–1) |
| temperature | Thermal state (0–1) |
| time_pattern | Progress through episode (0–1) |
| last_energy | Energy used last step (normalized) |

### Action Space (5 discrete actions)
| Action | Frequency | Mode |
|--------|-----------|------|
| 0 | 0.8 GHz | Ultra Low Power |
| 1 | 1.2 GHz | Low Power |
| 2 | 1.8 GHz | Balanced |
| 3 | 2.4 GHz | High Performance |
| 4 | 3.2 GHz | Turbo Boost |

### Reward Function
```
reward = -0.6 × energy_cost + 0.4 × perf_score - thermal_penalty + task_bonus
```

### DQN Architecture
```
Input(6) → Dense(128, ReLU) → Dense(64, ReLU) → Dense(32, ReLU) → Output(5)
```
Implemented from scratch using NumPy only (no PyTorch/TensorFlow).

---

## 🎯 Recommended Settings for Best Results

- **Workload**: Bursty (most challenging, shows RL advantage clearly)
- **Episodes**: 300–500
- **Learning Rate**: 0.001
- **Gamma**: 0.95
- **Epsilon Decay**: 0.995
- **Batch Size**: 64

---

## 📊 App Pages

1. **🏠 Home** — Overview, metric cards showing energy savings vs OnDemand
2. **⚙️ Configuration** — Tune all hyperparameters and workload settings
3. **🧠 Live Training** — Watch the agent learn with real-time charts
4. **📊 Results** — Full comparison against 4 Linux governors, EDP analysis, heatmaps
5. **📚 Report** — Auto-generated project report with download options

---

## ⚠️ Known Limitations

1. The DQN is implemented in pure NumPy — training is slower than PyTorch (~2–5 min for 300 episodes). This is intentional for transparency and no-dependency requirements.
2. The "greedy evaluation" of the RL agent post-training may show slightly different numbers than training due to deterministic (ε=0) action selection.
3. The policy heatmap uses binning; rare state combinations may default to "Balanced" (action 2).

---

## 🔧 Troubleshooting

| Issue | Fix |
|-------|-----|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| App won't start | Make sure you're in the `rl_dvfs_project/` directory |
| Training is slow | Reduce episodes to 100–150 for a quick demo |
| Blank charts | Complete a training run first before visiting Results |
