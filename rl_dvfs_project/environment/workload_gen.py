"""
workload_gen.py — CPU Workload Pattern Generator
=================================================
Generates synthetic CPU utilization traces that simulate real-world scenarios.
Think of utilization as "how busy is the CPU right now?" (0.0 = idle, 1.0 = maxed out)

Four patterns are implemented:
  1. Random    — no pattern, just noise
  2. Bursty    — quiet most of the time, sudden spikes (like a web server)
  3. Periodic  — smooth wave (like a scheduled batch job)
  4. Real-World— mimics a typical office PC across a workday
"""

import numpy as np
from config import MAX_EPISODE_STEPS, WORKLOAD_TYPES


class WorkloadGenerator:
    """
    Generates a CPU utilization trace (array of floats in [0,1])
    for a full episode. Each value represents utilization at one timestep.
    """

    def __init__(self, workload_type: str = "Bursty", intensity: float = 1.0,
                 episode_length: int = MAX_EPISODE_STEPS, seed: int = None):
        """
        Args:
            workload_type : One of 'Random', 'Bursty', 'Periodic', 'Real-World'
            intensity     : Scales how demanding the workload is (0.1–1.0)
            episode_length: Total number of timesteps per episode
            seed          : Random seed for reproducibility
        """
        self.workload_type  = workload_type
        self.intensity      = intensity
        self.episode_length = episode_length
        self.rng            = np.random.default_rng(seed)  # Reproducible RNG

    def generate(self) -> np.ndarray:
        """
        Returns a numpy array of shape (episode_length,) with utilization values.
        """
        if self.workload_type == "Random":
            return self._random_workload()
        elif self.workload_type == "Bursty":
            return self._bursty_workload()
        elif self.workload_type == "Periodic":
            return self._periodic_workload()
        elif self.workload_type == "Real-World":
            return self._realworld_workload()
        else:
            raise ValueError(f"Unknown workload type: {self.workload_type}")

    # ─── IMPLEMENTATION 1: RANDOM ────────────────────────────────────────────
    def _random_workload(self) -> np.ndarray:
        """
        Purely stochastic: each timestep is an independent uniform sample.
        Models unpredictable, non-batchable tasks.
        """
        trace = self.rng.uniform(0.10, 0.95, size=self.episode_length)
        return np.clip(trace * self.intensity, 0.05, 1.0)

    # ─── IMPLEMENTATION 2: BURSTY ────────────────────────────────────────────
    def _bursty_workload(self) -> np.ndarray:
        """
        Most realistic for interactive systems:
          - Baseline: quiet (0.2–0.3 utilization)
          - Every ~30 steps: a spike to 0.85–0.99 lasting 8–15 steps
        Models: web servers, gaming, code compilation
        """
        # Start with a low baseline
        trace = self.rng.uniform(0.10, 0.30, size=self.episode_length)

        # Inject burst events
        step = 0
        while step < self.episode_length:
            # Quiet period of 20–40 steps
            quiet = int(self.rng.integers(20, 40))
            step += quiet

            if step >= self.episode_length:
                break

            # Burst period of 8–15 steps
            burst_len = int(self.rng.integers(8, 16))
            burst_val = self.rng.uniform(0.80, 0.99)
            end = min(step + burst_len, self.episode_length)
            trace[step:end] = burst_val
            step = end

        # Add small Gaussian noise for realism, clamp to valid range
        noise = self.rng.normal(0, 0.02, size=self.episode_length)
        return np.clip((trace + noise) * self.intensity, 0.05, 1.0)

    # ─── IMPLEMENTATION 3: PERIODIC ──────────────────────────────────────────
    def _periodic_workload(self) -> np.ndarray:
        """
        Smooth sinusoidal pattern with period T=50 steps.
        util(t) = 0.5 + 0.4 * sin(2π * t / T)
        Models: scheduled batch jobs, sensor polling, video encoding
        """
        T = 50  # Period in steps
        t = np.arange(self.episode_length)
        trace = 0.5 + 0.4 * np.sin(2 * np.pi * t / T)

        # Add a bit of noise so it looks more natural
        noise = self.rng.normal(0, 0.03, size=self.episode_length)
        return np.clip((trace + noise) * self.intensity, 0.05, 1.0)

    # ─── IMPLEMENTATION 4: REAL-WORLD ────────────────────────────────────────
    def _realworld_workload(self) -> np.ndarray:
        """
        Synthetic daily usage pattern (scaled to episode_length steps):
          - Morning ramp-up  : low  → medium   (first 25% of steps)
          - Afternoon peak   : high utilization (middle 35% of steps)
          - Evening wind-down: medium → low     (last 40% of steps)
        Models: typical office/home PC usage across a workday
        """
        L = self.episode_length
        trace = np.zeros(L)

        # Phase boundaries
        morning_end   = L // 4          # 25% mark
        afternoon_end = L // 4 + int(L * 0.35)  # 60% mark

        # Morning: linear ramp from 0.15 to 0.55
        trace[:morning_end] = np.linspace(0.15, 0.55, morning_end)

        # Afternoon: high utilization with some variance
        aft_len = afternoon_end - morning_end
        base_high = np.linspace(0.70, 0.90, aft_len)
        trace[morning_end:afternoon_end] = base_high

        # Evening: smooth decay back to low utilization
        eve_len = L - afternoon_end
        trace[afternoon_end:] = np.linspace(0.55, 0.10, eve_len)

        # Overlay random micro-fluctuations for realism
        noise = self.rng.normal(0, 0.05, size=L)
        return np.clip((trace + noise) * self.intensity, 0.05, 1.0)

    def get_workload_info(self) -> dict:
        """Returns metadata about the selected workload type."""
        descriptions = {
            "Random":     "Uniform random utilization. No pattern. Purely stochastic.",
            "Bursty":     "Low idle with sudden high-utilization spikes (~every 30 steps).",
            "Periodic":   "Smooth sinusoidal pattern, period = 50 steps.",
            "Real-World": "Daily usage: morning ramp → afternoon peak → evening drop.",
        }
        return {
            "type":        self.workload_type,
            "intensity":   self.intensity,
            "description": descriptions.get(self.workload_type, "Unknown"),
        }
