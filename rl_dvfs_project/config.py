"""
config.py — All constants and hyperparameters for RL-DVFS Simulator
=====================================================================
Keep ALL magic numbers here so the rest of the code stays clean
and you can tune things from one central place.
"""

# ─── CPU FREQUENCY LEVELS ─────────────────────────────────────────────────────
# These are the 5 speed settings the CPU can run at (in GHz).
# Action 0 = slowest (saves power), Action 4 = fastest (most powerful).
CPU_FREQUENCIES = [0.8, 1.2, 1.8, 2.4, 3.2]   # GHz

# Voltage required at each frequency level (higher freq → higher voltage needed)
# This follows the real-world "voltage-frequency scaling" relationship.
VOLTAGE_MAP = {
    0.8: 0.90,   # Ultra Low Power  → 0.90 Volts
    1.2: 1.00,   # Low Power        → 1.00 Volts
    1.8: 1.10,   # Balanced         → 1.10 Volts
    2.4: 1.20,   # High Performance → 1.20 Volts
    3.2: 1.35,   # Turbo Boost      → 1.35 Volts
}

# ─── THERMAL LIMITS ───────────────────────────────────────────────────────────
MAX_TEMPERATURE   = 100   # Max operating temp in Celsius (normalized to 1.0)
THERMAL_THRESHOLD = 85    # °C above which we penalize the RL agent

# ─── POWER / ENERGY CONSTANTS ─────────────────────────────────────────────────
BASE_POWER_STATIC = 0.5   # Watts — power always drawn even at idle (leakage)
ACTIVITY_FACTOR   = 0.5   # α — what fraction of circuits switch each cycle
CAPACITANCE       = 1e-9  # Farads — effective switching capacitance of CPU

# ─── SIMULATION TIMING ────────────────────────────────────────────────────────
TIMESTEP_MS       = 100   # Each simulated step = 100 milliseconds
MAX_EPISODE_STEPS = 200   # One training episode = 200 steps = 20 seconds sim

# ─── STATE / ACTION SIZES ─────────────────────────────────────────────────────
STATE_SIZE  = 6   # The observation vector has 6 numbers
ACTION_SIZE = 5   # 5 discrete frequency choices

# ─── WORKLOAD TYPES ───────────────────────────────────────────────────────────
WORKLOAD_TYPES = ["Random", "Bursty", "Periodic", "Real-World"]

# ─── RL HYPERPARAMETERS ───────────────────────────────────────────────────────
# These control HOW the RL agent learns. Exposed here so you can tune them
# from the Streamlit UI without touching the agent code.
RL_CONFIG = {
    'lr': 0.001,              # Learning rate — how fast the network updates
    'gamma': 0.95,            # Discount factor — how much future rewards matter
    'epsilon_start': 1.0,     # Start fully exploring (random actions)
    'epsilon_end': 0.05,      # Stop at 5% exploration (mostly greedy)
    'epsilon_decay': 0.995,   # Multiply epsilon by this after each episode
    'batch_size': 64,         # How many experiences to learn from at once
    'buffer_size': 10000,     # Max size of experience replay memory
    'target_update': 10,      # Copy main network to target every N episodes
    'hidden_layers': [128, 64, 32],  # Neurons in each hidden layer
    'min_replay_size': 500,   # Don't train until buffer has this many samples
}

# ─── UI COLOR PALETTE ─────────────────────────────────────────────────────────
# Dark, futuristic color scheme used across all charts and CSS.
UI_COLORS = {
    'primary':   '#6366f1',   # Indigo/violet — main accent color
    'secondary': '#22d3ee',   # Cyan — secondary highlight
    'accent':    '#f59e0b',   # Amber — warnings, important callouts
    'success':   '#10b981',   # Emerald green — good results
    'danger':    '#ef4444',   # Red — bad results, violations
    'bg':        '#0a0e1a',   # Deep navy black — page background
    'card':      '#111827',   # Dark card background
    'card2':     '#1e2433',   # Slightly lighter card
    'text':      '#f1f5f9',   # Off-white — main text
    'subtext':   '#94a3b8',   # Slate gray — secondary text
    'border':    '#374151',   # Subtle border color
    'grid':      '#1e293b',   # Chart gridlines
}

# ─── LIGHT UI COLOR PALETTE ───────────────────────────────────────────────────
UI_COLORS_LIGHT = {
    'primary':   '#4f46e5',   # Indigo-600 — main accent
    'secondary': '#0ea5e9',   # Sky blue — secondary highlight
    'accent':    '#f59e0b',   # Amber — warnings
    'success':   '#059669',   # Emerald — good results
    'danger':    '#dc2626',   # Red — errors/violations
    'bg':        '#f0f4ff',   # Very light indigo — page bg
    'surface':   '#ffffff',   # Card background
    'text':      '#1e1b4b',   # Deep indigo — headings
    'subtext':   '#6b7280',   # Gray — secondary text
    'border':    '#e5e7eb',   # Light border
    'grid':      '#f3f4f6',   # Chart gridlines
}

# Colors assigned to each governor for consistent chart coloring
AGENT_COLORS = {
    'RL Agent':       UI_COLORS['primary'],
    'OnDemand':       UI_COLORS['secondary'],
    'Performance':    UI_COLORS['danger'],
    'Powersave':      UI_COLORS['success'],
    'Conservative':   UI_COLORS['accent'],
}

# Human-readable names for each action index
ACTION_LABELS = {
    0: "0.8 GHz (Ultra Low)",
    1: "1.2 GHz (Low Power)",
    2: "1.8 GHz (Balanced)",
    3: "2.4 GHz (High Perf)",
    4: "3.2 GHz (Turbo)",
}
