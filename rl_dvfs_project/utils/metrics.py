"""
metrics.py — Evaluation Metrics Calculator
==========================================
All the numbers used to compare RL agent vs. classical governors.
Each method is a pure function (no side effects) so they're easy to test.

KEY METRICS EXPLAINED:
  EDP (Energy-Delay Product):
    A single number combining energy AND performance into one score.
    EDP = Total_Energy × Total_Delay  (lower = better)
    It penalizes both wasting energy AND being slow — the perfect trade-off metric.
    
  SLA Violation Rate:
    Service Level Agreement — a promise that the CPU will meet a minimum
    performance threshold. Used in data centers to guarantee response times.
    
  Thermal Violation Rate:
    % of timesteps where temperature exceeded 85°C (normalized 0.85).
    High thermal violations → throttling, hardware damage, shorter CPU lifespan.
    
  Coefficient of Variation (CV):
    CV = std/mean — a measure of reward stability.
    High CV = agent is unpredictable (bad). Low CV = consistent behavior (good).
"""

import numpy as np
from typing import List


class MetricsCalculator:
    """
    Collection of static metric functions.
    All inputs are lists/arrays of Python floats/ints.
    All outputs are Python floats (easy to display in Streamlit).
    """

    # ── ENERGY METRICS ────────────────────────────────────────────────────────

    @staticmethod
    def total_energy(energy_list: List[float]) -> float:
        """
        Total energy consumed over an episode (in Joules).
        Simply the sum of per-step energies.
        """
        return float(np.sum(energy_list)) if energy_list else 0.0

    @staticmethod
    def mean_energy_per_step(energy_list: List[float]) -> float:
        """Average power draw per 100ms step (Watts equivalent)."""
        return float(np.mean(energy_list)) if energy_list else 0.0

    # ── PERFORMANCE METRICS ───────────────────────────────────────────────────

    @staticmethod
    def mean_performance(perf_list: List[float]) -> float:
        """
        Average performance score over an episode [0, 1].
        1.0 = always met workload demand; 0.0 = never met demand.
        """
        return float(np.mean(perf_list)) if perf_list else 0.0

    @staticmethod
    def sla_violation_rate(violation_count: int, total_steps: int) -> float:
        """
        Percentage of timesteps where performance was below SLA threshold (60%).
        Lower is better (0% = perfect SLA compliance).
        
        Args:
            violation_count: Number of steps where perf_score < 0.6
            total_steps    : Total number of steps in the episode
        """
        if total_steps == 0:
            return 0.0
        return float(violation_count / total_steps * 100.0)

    @staticmethod
    def thermal_violation_rate(temp_list: List[float],
                               threshold: float = 0.85) -> float:
        """
        Percentage of timesteps where CPU was running too hot.
        threshold=0.85 corresponds to 85°C in our normalized scale.
        
        Args:
            temp_list : List of normalized temperature values [0,1]
            threshold : Above this value = thermal violation (default: 0.85)
        """
        if not temp_list:
            return 0.0
        violations = sum(1 for t in temp_list if t > threshold)
        return float(violations / len(temp_list) * 100.0)

    # ── COMBINED METRICS ──────────────────────────────────────────────────────

    @staticmethod
    def energy_delay_product(total_energy: float, mean_perf: float) -> float:
        """
        Energy-Delay Product (EDP) — the gold standard metric for DVFS.
        
        EDP = Total_Energy × Effective_Delay
        
        Where Effective_Delay = 1 / mean_performance_score
        (inverse of performance = how long tasks effectively take)
        
        Lower EDP = better balance of energy AND performance.
        
        Args:
            total_energy: Sum of energy consumption (Joules)
            mean_perf   : Average performance score [0,1]
        """
        # Avoid division by zero
        if mean_perf < 0.001:
            return float(total_energy * 1000.0)   # Extreme penalty for zero perf
        delay  = 1.0 / mean_perf   # High perf = low delay
        return float(total_energy * delay)

    @staticmethod
    def improvement_over_baseline(rl_value: float, baseline_value: float,
                                   lower_is_better: bool = True) -> float:
        """
        Percentage improvement of RL agent over a baseline agent.
        
        For energy/EDP (lower is better):
          improvement = (baseline - RL) / baseline × 100%
          Positive = RL uses LESS energy (good)
          
        For performance (higher is better):
          improvement = (RL - baseline) / baseline × 100%
          Positive = RL performs BETTER (good)
          
        Args:
            rl_value       : RL agent's metric value
            baseline_value : Baseline governor's metric value
            lower_is_better: True for energy/EDP, False for performance
        """
        if abs(baseline_value) < 1e-9:
            return 0.0
        if lower_is_better:
            return float((baseline_value - rl_value) / abs(baseline_value) * 100.0)
        else:
            return float((rl_value - baseline_value) / abs(baseline_value) * 100.0)

    @staticmethod
    def adaptability_score(action_sequence: List[int]) -> float:
        """
        Measures how intelligently the agent adapts its frequency choices.
        
        A perfect agent would:
          - Change frequency when workload changes (not too rigid)
          - Not thrash back and forth every step (not too chaotic)
        
        Score is 0–100 (higher = more adaptive).
        Computed as: diversity in action choices × smoothness of transitions
        """
        if len(action_sequence) < 2:
            return 50.0

        # Diversity: how many different frequencies were used?
        unique_actions = len(set(action_sequence))
        diversity = unique_actions / 5.0   # 5 possible actions

        # Smoothness: average step size in action changes
        changes = [abs(action_sequence[i+1] - action_sequence[i])
                   for i in range(len(action_sequence) - 1)]
        avg_change = float(np.mean(changes))

        # Penalize either no change (0) or jumping 4 levels each step (max chaos)
        # Optimal is moderate change (~1 level at a time)
        smoothness = max(0.0, 1.0 - abs(avg_change - 1.0) / 2.0)

        # Combined score (0–100)
        score = (0.5 * diversity + 0.5 * smoothness) * 100.0
        return float(np.clip(score, 0.0, 100.0))

    @staticmethod
    def coefficient_of_variation(reward_list: List[float]) -> float:
        """
        CV = std / |mean| — measures reward stability.
        
        Low CV (< 0.3)  → Consistent, predictable agent behavior (good)
        High CV (> 1.0) → Erratic, unstable reward signal (bad)
        
        Used to assess whether the RL agent has truly converged.
        """
        if not reward_list or len(reward_list) < 2:
            return 0.0
        mean = float(np.mean(reward_list))
        std  = float(np.std(reward_list))
        if abs(mean) < 1e-9:
            return 0.0
        return float(std / abs(mean))

    @staticmethod
    def moving_average(values: List[float], window: int = 10) -> List[float]:
        """
        Compute a moving average to smooth noisy reward curves.
        Used for the "trend line" in training charts.
        
        Args:
            values: List of values (e.g., episode rewards)
            window: Number of episodes to average over
        
        Returns:
            List of smoothed values (same length as input)
        """
        if not values:
            return []
        arr = np.array(values, dtype=np.float32)
        result = []
        for i in range(len(arr)):
            start = max(0, i - window + 1)
            result.append(float(np.mean(arr[start:i+1])))
        return result

    @staticmethod
    def energy_efficiency_score(energy_list: List[float],
                                perf_list: List[float]) -> float:
        """
        A single (0–100) composite score for "how energy-efficient" an agent is.
        
        formula: (mean_perf / mean_energy) normalized to [0,100]
        Higher = gets more performance per Joule of energy spent.
        """
        if not energy_list or not perf_list:
            return 0.0
        mean_e = float(np.mean(energy_list))
        mean_p = float(np.mean(perf_list))
        if mean_e < 1e-9:
            return 100.0
        raw = mean_p / mean_e
        # Normalize: at 1.8 GHz balanced, typical score is ~12 perf/J
        # We scale so that "balanced" = ~50 points
        return float(np.clip(raw * 4.0, 0.0, 100.0))
