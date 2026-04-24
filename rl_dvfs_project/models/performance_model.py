"""
performance_model.py — CPU Performance Scoring Model
=====================================================
This module tracks and computes performance metrics:
  - Instruction throughput: how many instructions get executed per second
  - Task completion rate: fraction of workload demand actually served
  - SLA (Service Level Agreement): binary flag when performance drops too low

KEY RELATIONSHIP:
  throughput = min(workload_demand, freq_ratio)
  
  → When frequency is high enough to serve all demand → throughput = demand (full score)
  → When frequency is too low → throughput < demand (underperformance)

WHY PERFORMANCE MATTERS IN DVFS:
  Just saving energy isn't enough. If we slow the CPU too much, tasks miss their
  deadlines (SLA violations), which leads to poor user experience. The RL agent
  must BALANCE these two competing objectives — exactly what humans find hard!
"""

import numpy as np
from config import CPU_FREQUENCIES


class PerformanceModel:
    """
    Computes and tracks performance metrics for CPU workload execution.
    """

    # Base instructions-per-cycle (IPC) at 1 GHz reference
    BASE_IPC = 2.5   # Modern CPUs execute ~2-3 instructions per cycle

    # SLA threshold: performance score below this = violation
    SLA_THRESHOLD = 0.60

    @staticmethod
    def compute_performance(cpu_util: float, freq_ghz: float) -> dict:
        """
        Compute performance metrics for one timestep.
        
        Args:
            cpu_util : CPU utilization / workload demand [0,1]
            freq_ghz : Selected CPU frequency in GHz
        
        Returns:
            dict with 'throughput', 'perf_score', 'sla_violation'
        """
        max_freq     = max(CPU_FREQUENCIES)   # 3.2 GHz
        freq_ratio   = freq_ghz / max_freq    # Normalize to [0,1]

        # Throughput: how much of the demand can we handle?
        # freq_ratio = capacity; cpu_util = demand
        throughput   = min(cpu_util, freq_ratio)   # Can't serve more than demand

        # Performance score: what fraction of demand did we actually serve?
        if cpu_util > 0.001:
            perf_score = throughput / cpu_util
        else:
            perf_score = 1.0   # If no demand, we're trivially "at 100%"

        perf_score = float(np.clip(perf_score, 0.0, 1.0))

        # SLA violation: TRUE if we're serving < 60% of demand
        sla_violation = int(perf_score < PerformanceModel.SLA_THRESHOLD)

        # IPC-based throughput (instructions per second, normalized)
        ipc_throughput = (PerformanceModel.BASE_IPC * freq_ghz) / \
                         (PerformanceModel.BASE_IPC * max_freq)  # Normalized

        return {
            'freq_ratio':    float(freq_ratio),
            'throughput':    float(throughput),
            'perf_score':    float(perf_score),
            'ipc_throughput':float(ipc_throughput),
            'sla_violation': sla_violation,
        }

    @staticmethod
    def adaptability_score(action_sequence: list) -> float:
        """
        Measure how "smart" the frequency choices are.
        A good agent should change frequencies when the workload demands it,
        but not thrash back and forth unnecessarily.
        
        Score = 1 - (normalized frequency change variance)
        High score = smooth, appropriate frequency transitions.
        Low score  = either stuck at one frequency OR thrashing wildly.
        """
        if len(action_sequence) < 2:
            return 0.5

        changes = [abs(action_sequence[i+1] - action_sequence[i])
                   for i in range(len(action_sequence) - 1)]
        # A score of 0 = never changed, score of 1 = changed every step
        change_rate = np.mean(changes) / 4.0   # max change is 4 (0→4 or 4→0)
        # We want neither 0 nor 1 — middle values (moderate adaptation) score best
        return float(1.0 - abs(change_rate - 0.3) / 0.7)   # Peak at change_rate=0.3
