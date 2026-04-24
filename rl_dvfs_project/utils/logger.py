"""
logger.py — Training History Logger
=====================================
Keeps a running record of every training episode's metrics.
This data is used to generate all the live training charts and 
the final comparison report.

Think of this as the "black box recorder" for our RL training run.
All data is stored in plain Python lists so it's compatible with
Streamlit's session_state and easy to convert to Pandas DataFrames.
"""

import time
import numpy as np
import pandas as pd
from typing import List, Dict, Any


class TrainingLogger:
    """
    Records per-episode training statistics and provides convenient
    access methods for the visualization layer.
    """

    def __init__(self):
        # ── Per-episode records ────────────────────────────────────────────
        self.episodes: List[int]   = []        # Episode numbers [1, 2, ...]
        self.rewards: List[float]  = []        # Total reward per episode
        self.energies: List[float] = []        # Total energy per episode (J)
        self.perfs: List[float]    = []        # Mean performance score [0,1]
        self.epsilons: List[float] = []        # ε value at start of episode
        self.losses: List[float]   = []        # Mean training loss per episode
        self.sla_violations: List[int] = []    # Count of SLA violations
        self.thermal_violations: List[int] = []# Count of thermal violations
        self.action_counts: List[List[int]] = []# Action distribution per episode
        self.q_values: List[float] = []        # Mean Q-value per episode
        self.is_best: List[bool]   = []        # Was this episode the best so far?

        # ── Training metadata ─────────────────────────────────────────────
        self.start_time: float = None
        self.end_time: float   = None
        self.best_reward: float= -np.inf
        self.best_episode: int = 0
        self.total_steps: int  = 0

        # ── Per-step records (only for the LAST episode — used for replay) ─
        self.last_episode_states:  List[list] = []
        self.last_episode_actions: List[int]  = []
        self.last_episode_rewards: List[float]= []
        self.last_episode_energies:List[float]= []
        self.last_episode_perfs:   List[float]= []
        self.last_episode_temps:   List[float]= []
        self.last_episode_util:    List[float]= []
        self.last_episode_freqs:   List[float]= []

    def start_training(self):
        """Call at the beginning of each training run."""
        self.start_time = time.time()

    def log_episode(self, episode: int, env_summary: dict, epsilon: float,
                    mean_loss: float, mean_q: float):
        """
        Record stats for one completed training episode.
        
        Args:
            episode    : Episode number
            env_summary: Output of env.get_episode_summary()
            epsilon    : Current ε value
            mean_loss  : Average training loss from this episode
            mean_q     : Average max Q-value from this episode
        """
        self.episodes.append(episode)
        self.rewards.append(env_summary.get('total_reward', 0.0))
        self.energies.append(env_summary.get('total_energy', 0.0))
        self.perfs.append(env_summary.get('mean_perf', 0.0))
        self.epsilons.append(epsilon)
        self.losses.append(mean_loss)
        self.sla_violations.append(env_summary.get('sla_violations', 0))
        self.thermal_violations.append(env_summary.get('thermal_violations', 0))
        self.action_counts.append(env_summary.get('action_counts', [0]*5))
        self.q_values.append(mean_q)

        # Track whether this was the best episode so far
        total_reward = env_summary.get('total_reward', 0.0)
        if total_reward > self.best_reward:
            self.best_reward   = total_reward
            self.best_episode  = episode
            self.is_best.append(True)
        else:
            self.is_best.append(False)

    def log_episode_steps(self, states, actions, rewards, energies,
                          perfs, temps, util_trace, freq_trace):
        """
        Store per-step data from the most recently completed episode
        for the frequency timeline replay chart.
        """
        self.last_episode_states   = list(states)
        self.last_episode_actions  = list(actions)
        self.last_episode_rewards  = list(rewards)
        self.last_episode_energies = list(energies)
        self.last_episode_perfs    = list(perfs)
        self.last_episode_temps    = list(temps)
        self.last_episode_util     = list(util_trace)
        self.last_episode_freqs    = list(freq_trace)

    def finish_training(self):
        """Call when training is complete."""
        self.end_time = time.time()

    def training_duration(self) -> float:
        """Return total training wall-clock time in seconds."""
        if self.start_time is None:
            return 0.0
        end = self.end_time or time.time()
        return end - self.start_time

    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert episode log to a Pandas DataFrame.
        Used for the training log table and CSV download.
        """
        n = len(self.episodes)
        if n == 0:
            return pd.DataFrame()

        # Pad shorter lists to match episode count (safety guard)
        def safe(lst, default=0.0):
            return lst[:n] + [default] * max(0, n - len(lst))

        df = pd.DataFrame({
            'Episode':           safe(self.episodes,          0),
            'Total Reward':      [round(r, 3) for r in safe(self.rewards)],
            'Avg Energy (J)':    [round(e, 5) for e in safe(self.energies)],
            'Avg Perf Score':    [round(p, 3) for p in safe(self.perfs)],
            'Epsilon':           [round(e, 4) for e in safe(self.epsilons)],
            'SLA Violations':    safe(self.sla_violations,    0),
            'Mean Q-Value':      [round(q, 4) for q in safe(self.q_values)],
            'Is Best':           safe(self.is_best, False),
        })
        return df

    def get_smoothed_rewards(self, window: int = 10) -> List[float]:
        """Return a smoothed version of the reward curve (for trend line)."""
        if not self.rewards:
            return []
        arr = np.array(self.rewards)
        smoothed = []
        for i in range(len(arr)):
            start = max(0, i - window + 1)
            smoothed.append(float(np.mean(arr[start:i+1])))
        return smoothed

    def get_total_action_counts(self) -> List[int]:
        """
        Aggregate action counts across ALL training episodes.
        Returns a list of 5 counts [action0_count, ..., action4_count].
        Used for the action distribution donut chart.
        """
        if not self.action_counts:
            return [0] * 5
        total = np.sum(self.action_counts, axis=0)
        return [int(x) for x in total]

    def summary_stats(self) -> Dict[str, Any]:
        """
        Return high-level statistics about the entire training run.
        Used for the HOME page metric cards.
        """
        if not self.rewards:
            return {}

        # Use the LAST 20% of episodes (post-convergence) for final stats
        tail = max(1, len(self.rewards) // 5)
        return {
            'total_episodes':   len(self.episodes),
            'best_reward':      self.best_reward,
            'best_episode':     self.best_episode,
            'final_epsilon':    self.epsilons[-1] if self.epsilons else 1.0,
            'mean_reward_total':float(np.mean(self.rewards)),
            'mean_reward_final':float(np.mean(self.rewards[-tail:])),
            'mean_energy_total':float(np.mean(self.energies)),
            'mean_energy_final':float(np.mean(self.energies[-tail:])),
            'mean_perf_total':  float(np.mean(self.perfs)),
            'mean_perf_final':  float(np.mean(self.perfs[-tail:])),
            'total_sla_viol':   int(sum(self.sla_violations)),
            'training_secs':    self.training_duration(),
        }
