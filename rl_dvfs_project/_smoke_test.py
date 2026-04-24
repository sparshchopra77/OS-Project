import sys, os
sys.path.insert(0, '.')

from config import (UI_COLORS, UI_COLORS_LIGHT, RL_CONFIG, WORKLOAD_TYPES,
                    ACTION_LABELS, CPU_FREQUENCIES, AGENT_COLORS, MAX_EPISODE_STEPS)
from environment.cpu_env import CPUEnvironment
from environment.workload_gen import WorkloadGenerator
from agents.rl_agent import DQNAgent
from agents.baseline_agents import get_all_governors, OnDemandGovernor
from utils.metrics import MetricsCalculator
from utils.logger import TrainingLogger
from visualization.plots import DVFSPlots
from models.energy_model import EnergyModel
import numpy as np

# Quick smoke test - 50 steps
env = CPUEnvironment('Bursty', 0.8, 50, seed=1)
state = env.reset(seed=1)
agent = DQNAgent(seed=1)
done = False
steps = 0
while not done and steps < 50:
    a = agent.select_action(state)
    state, r, done, info = env.step(a)
    steps += 1

sm = env.get_episode_summary()
print('OK imports')
print('Energy:', round(sm['total_energy'], 5), 'J')
print('Perf:',   round(sm['mean_perf']*100, 1), '%')

# Test light theme plots
fig = DVFSPlots.plot_reward_curve([1,2,3], [0.1,0.2,0.3], theme='light')
print('OK light reward curve')
fig2 = DVFSPlots.plot_action_distribution([10,20,30,40,50], theme='light')
print('OK light action distribution')
fig3 = DVFSPlots.plot_epsilon_decay([1,2,3], [1.0,0.9,0.8], theme='light')
print('OK light epsilon decay')
fig4 = DVFSPlots.plot_q_value_evolution([1,2,3], [0.1,0.2,0.3], theme='light')
print('OK q-value evolution')

# Test baselines
govs = get_all_governors()
print('OK governors:', list(govs.keys()))

print('ALL CHECKS PASSED')
