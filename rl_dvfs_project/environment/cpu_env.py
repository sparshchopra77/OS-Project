"""
cpu_env.py — Custom CPU Environment (OpenAI Gym-Compatible)
===========================================================
This is the "world" the RL agent lives and learns in.
It models a CPU that must decide what frequency to run at each timestep.

KEY CONCEPT (OS): DVFS = Dynamic Voltage and Frequency Scaling
  - The OS can change the CPU's clock speed and voltage on-the-fly
  - Higher frequency → more performance BUT more energy and heat
  - Lower frequency → saves energy and runs cooler BUT slower
  - Goal: find the BEST frequency at EVERY moment

The agent receives a STATE, takes an ACTION (frequency), and gets a REWARD
that balances energy efficiency against performance.
"""

import numpy as np
from config import (CPU_FREQUENCIES, MAX_EPISODE_STEPS, TIMESTEP_MS,
                    THERMAL_THRESHOLD, BASE_POWER_STATIC, ACTIVITY_FACTOR,
                    CAPACITANCE, VOLTAGE_MAP, STATE_SIZE, ACTION_SIZE)
from environment.workload_gen import WorkloadGenerator


class CPUEnvironment:
    """
    Gym-style CPU environment for DVFS optimization.

    STATE SPACE (6 continuous values, all normalized to [0,1]):
      [0] cpu_utilization   — how busy the CPU is right now
      [1] frequency_index   — current frequency (0=min, 1=max, normalized)
      [2] queue_length      — backlog of pending tasks
      [3] temperature       — thermal state of the CPU
      [4] time_pattern      — hint about where we are in the workload cycle
      [5] last_energy       — energy used in the last step (feedback signal)

    ACTION SPACE (5 discrete actions):
      0 → 0.8 GHz, 1 → 1.2 GHz, 2 → 1.8 GHz, 3 → 2.4 GHz, 4 → 3.2 GHz
    """

    def __init__(self, workload_type: str = "Bursty", intensity: float = 1.0,
                 episode_length: int = MAX_EPISODE_STEPS, seed: int = None):
        self.workload_type  = workload_type
        self.intensity      = intensity
        self.episode_length = episode_length
        self.seed_val       = seed

        # ── Reference values for normalization ──────────────────────────────
        self.max_freq       = max(CPU_FREQUENCIES)  # 3.2 GHz → normalizes to 1.0
        self.freq_count     = len(CPU_FREQUENCIES)  # 5 actions

        # ── Generate workload trace for this episode ─────────────────────────
        self.workload_gen   = WorkloadGenerator(workload_type, intensity,
                                                episode_length, seed)
        self.workload_trace = self.workload_gen.generate()

        # ── Internal state variables ─────────────────────────────────────────
        self.current_step    = 0
        self.freq_idx        = 2          # Start at Balanced (1.8 GHz)
        self.temperature     = 0.4        # Normalized (40°C equivalent at start)
        self.queue_length    = 0.0        # No backlog initially
        self.last_energy     = 0.0
        self.total_energy    = 0.0
        self.done            = False

        # ── Metrics tracking for reporting ──────────────────────────────────
        self.episode_rewards    = []
        self.episode_energies   = []
        self.episode_perfs      = []
        self.episode_actions    = []
        self.episode_states     = []
        self.episode_temps      = []

    def reset(self, seed: int = None) -> np.ndarray:
        """
        Reset the environment to its initial state before a new episode.
        Returns the initial observation vector.
        """
        # Re-generate workload (with optional new seed for randomness)
        _seed = seed if seed is not None else self.seed_val
        self.workload_gen   = WorkloadGenerator(self.workload_type,
                                                self.intensity,
                                                self.episode_length, _seed)
        self.workload_trace = self.workload_gen.generate()

        # Reset all state
        self.current_step = 0
        self.freq_idx     = 2       # Balanced start
        self.temperature  = 0.4    # Moderate temperature
        self.queue_length = 0.0
        self.last_energy  = 0.0
        self.total_energy = 0.0
        self.done         = False

        # Clear per-episode logs
        self.episode_rewards  = []
        self.episode_energies = []
        self.episode_perfs    = []
        self.episode_actions  = []
        self.episode_states   = []
        self.episode_temps    = []

        return self._get_observation()

    def step(self, action: int):
        """
        Execute one timestep: apply the chosen action (frequency),
        update the simulation, and return (state, reward, done, info).

        Args:
            action: Integer in [0, 4] representing the chosen frequency level

        Returns:
            observation : np.ndarray of shape (6,) — next state
            reward      : float — the reward signal for this step
            done        : bool — True if episode is over
            info        : dict — extra diagnostics (not used by agent)
        """
        assert 0 <= action < ACTION_SIZE, f"Invalid action: {action}"

        # ── 1. Apply the chosen frequency ───────────────────────────────────
        self.freq_idx      = action
        freq_ghz           = CPU_FREQUENCIES[action]        # e.g. 1.8 GHz
        freq_ratio         = freq_ghz / self.max_freq       # e.g. 1.8/3.2 ≈ 0.56
        voltage            = VOLTAGE_MAP[freq_ghz]          # Volts

        # ── 2. Get current workload demand ──────────────────────────────────
        cpu_util = self.workload_trace[self.current_step]

        # ── 3. Update Queue Length ──────────────────────────────────────────
        # If frequency ratio is >= util, we can process everything → queue shrinks
        # If frequency ratio < util, tasks pile up → queue grows
        dt = TIMESTEP_MS / 1000.0   # Convert ms to seconds (0.1s)
        service_rate = freq_ratio   # How fast we can serve tasks (normalized)
        demand_rate  = cpu_util     # How fast tasks arrive

        queue_delta = demand_rate - service_rate           # Positive = backlog growing
        self.queue_length = np.clip(
            self.queue_length + queue_delta * 0.1 +
            np.random.normal(0, 0.01),                     # Small noise
            0.0, 1.0
        )

        # ── 4. Update Temperature ───────────────────────────────────────────
        # Physics: temperature rises with high freq*util, cools slowly at idle
        # Thermal rise is proportional to power dissipated
        power_heat_factor = freq_ratio * cpu_util          # 0 to 1
        temp_rise  = power_heat_factor * 0.05              # Rises fast under load
        temp_decay = (1.0 - power_heat_factor) * 0.02      # Cools slowly

        self.temperature = np.clip(
            self.temperature + temp_rise - temp_decay +
            np.random.normal(0, 0.005),                    # Small thermal noise
            0.0, 1.0
        )

        # ── 5. Calculate Energy Consumed this Step ──────────────────────────
        # Dynamic power formula: P_dyn = α × C × V² × f
        # This is the standard CMOS power equation (real physics!)
        f_hz     = freq_ghz * 1e9                          # Convert GHz → Hz
        p_dynamic = ACTIVITY_FACTOR * CAPACITANCE * (voltage ** 2) * f_hz

        # Static (leakage) power — always drawn regardless of frequency
        p_static  = BASE_POWER_STATIC

        # Thermal overhead — hot chips leak more current
        p_thermal = p_dynamic * (1.0 + 0.1 * self.temperature)

        # Total energy = total power × time duration
        energy    = (p_dynamic + p_static + p_thermal) * dt
        self.last_energy  = energy
        self.total_energy += energy

        # ── 6. Compute Performance Score ────────────────────────────────────
        # How well did we serve the current workload demand?
        # If freq_ratio >= cpu_util → full performance (score = 1.0)
        # If freq_ratio < cpu_util → partial performance
        perf_score = float(np.clip(freq_ratio / max(cpu_util, 0.01), 0.0, 1.0))

        # ── 7. Check Task Completion Bonus ──────────────────────────────────
        # Reward agent if it cleared the task queue this step
        queue_cleared = self.queue_length < 0.1
        task_bonus    = 0.5 if queue_cleared else 0.0

        # ── 8. Compute Thermal Penalty ──────────────────────────────────────
        # Penalize running too hot (above 85°C equivalent = 0.85 normalized)
        thermal_penalty = max(0.0, self.temperature - 0.85) * 10.0

        # ── 9. Normalize energy cost for reward (scale to ~[0,1]) ──────────
        # energy is in Joules; we scale so energy_cost is comparable to perf_score
        energy_cost = float(np.clip(energy / 0.5, 0.0, 1.0))  # 0.5J is rough max

        # ── 10. Final Reward Function ────────────────────────────────────────
        # Balance: save energy (-0.6 weight) vs. maintain performance (+0.4 weight)
        # minus thermal penalty, plus bonus for clearing queue
        reward = (
            -0.6 * energy_cost
            + 0.4 * perf_score
            - thermal_penalty
            + task_bonus
        )

        # ── 11. Log metrics for this step ───────────────────────────────────
        last_energy_norm = float(np.clip(energy / 0.5, 0.0, 1.0))
        self.episode_rewards.append(reward)
        self.episode_energies.append(energy)
        self.episode_perfs.append(perf_score)
        self.episode_actions.append(action)
        self.episode_temps.append(self.temperature)
        self.episode_states.append([cpu_util, freq_ratio, self.queue_length,
                                    self.temperature, self._time_pattern(),
                                    last_energy_norm])

        # ── 12. Advance timestep ─────────────────────────────────────────────
        self.current_step += 1
        self.done = (self.current_step >= self.episode_length)

        obs  = self._get_observation()
        info = {
            'cpu_util':     cpu_util,
            'freq_ghz':     freq_ghz,
            'energy':       energy,
            'perf_score':   perf_score,
            'temperature':  self.temperature,
            'queue_length': self.queue_length,
            'thermal_penalty': thermal_penalty,
        }
        return obs, float(reward), self.done, info

    # ─── HELPER METHODS ──────────────────────────────────────────────────────

    def _get_observation(self) -> np.ndarray:
        """
        Build the 6-element state vector.
        All values are normalized to [0,1] so the neural network
        doesn't have to deal with values on wildly different scales.
        """
        # Guard against accessing beyond the trace
        if self.current_step >= self.episode_length:
            cpu_util = self.workload_trace[-1]
        else:
            cpu_util = self.workload_trace[self.current_step]

        freq_norm         = self.freq_idx / (self.freq_count - 1)  # [0,1]
        last_energy_norm  = float(np.clip(self.last_energy / 0.5, 0.0, 1.0))

        obs = np.array([
            float(cpu_util),          # [0] Current CPU utilization
            float(freq_norm),          # [1] Current frequency (normalized)
            float(self.queue_length),  # [2] Pending task backlog
            float(self.temperature),   # [3] Thermal state
            float(self._time_pattern()),# [4] Phase hint (where in episode)
            float(last_energy_norm),   # [5] Energy used last step
        ], dtype=np.float32)

        return obs

    def _time_pattern(self) -> float:
        """
        Returns a value 0→1 indicating how far we are through the episode.
        The RL agent can use this as a hint to anticipate upcoming load.
        """
        if self.episode_length == 0:
            return 0.0
        return self.current_step / self.episode_length

    def get_episode_summary(self) -> dict:
        """
        Call this after an episode ends to get aggregated statistics.
        Used by the training loop and the comparison analysis.
        """
        if not self.episode_energies:
            return {}

        temps_above_threshold = sum(1 for t in self.episode_temps
                                    if t > 0.85)  # > 85°C equivalent
        perfs_below_sla       = sum(1 for p in self.episode_perfs
                                    if p < 0.6)   # SLA requires ≥ 60% perf

        return {
            'total_reward':        sum(self.episode_rewards),
            'mean_reward':         np.mean(self.episode_rewards),
            'total_energy':        sum(self.episode_energies),
            'mean_energy':         np.mean(self.episode_energies),
            'mean_perf':           np.mean(self.episode_perfs),
            'thermal_violations':  temps_above_threshold,
            'sla_violations':      perfs_below_sla,
            'action_counts':       [self.episode_actions.count(i)
                                    for i in range(ACTION_SIZE)],
            'mean_queue':          np.mean([s[2] for s in self.episode_states])
                                   if self.episode_states else 0.0,
        }
