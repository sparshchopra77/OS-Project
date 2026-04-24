"""
baseline_agents.py — Classical Linux DVFS Governors
====================================================
These are the 4 traditional CPU frequency scaling policies used in real
Linux kernels. They make decisions ONLY based on current CPU utilization
(reactive, not predictive) — unlike our RL agent which learns to anticipate.

In Linux, these are called "cpufreq governors" and can be changed via:
  echo "performance" > /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor

We implement them as simple agent classes with a select_action() method,
making them drop-in replacements for the RL agent in our evaluation loop.
"""

from config import ACTION_SIZE


class PerformanceGovernor:
    """
    PERFORMANCE GOVERNOR
    ====================
    Strategy: Always run at maximum frequency (3.2 GHz).
    
    Philosophy: Don't care about energy. We need MAXIMUM performance at all times.
    
    Real-world use: Gaming PCs, high-frequency trading servers, rendering farms.
    
    Drawback: Wastes energy even during idle periods. Runs hot.
    """

    def __init__(self):
        self.name = "Performance"

    def select_action(self, state=None) -> int:
        """Always returns Action 4 (Turbo Boost at 3.2 GHz)."""
        return 4   # Maximum frequency — always

    def reset(self):
        pass  # Stateless governor — nothing to reset


class PowersaveGovernor:
    """
    POWERSAVE GOVERNOR
    ==================
    Strategy: Always run at minimum frequency (0.8 GHz).
    
    Philosophy: Minimize power consumption at all costs.
    
    Real-world use: Battery-powered IoT devices, always-on embedded systems.
    
    Drawback: Very slow. Cannot handle even moderate workloads.
    """

    def __init__(self):
        self.name = "Powersave"

    def select_action(self, state=None) -> int:
        """Always returns Action 0 (Ultra Low Power at 0.8 GHz)."""
        return 0   # Minimum frequency — always

    def reset(self):
        pass  # Stateless governor — nothing to reset


class OnDemandGovernor:
    """
    ONDEMAND GOVERNOR (Most popular in Linux)
    ==========================================
    Strategy: Scale frequency instantly based on current CPU utilization.
    
    Philosophy: "Fast up, slow down" — jump to max when busy, ramp down slowly.
    
    Thresholds (directly from Linux kernel source):
      util > 80% → Turbo (action 4)
      util > 60% → High Performance (action 3)
      util > 40% → Balanced (action 2)
      util > 20% → Low Power (action 1)
      else       → Ultra Low Power (action 0)
    
    Real-world use: Desktop PCs, laptops — the DEFAULT Linux governor.
    
    Limitation: REACTIVE only — responds to current load, cannot predict spikes.
    This is exactly what our RL agent should outperform!
    """

    def __init__(self):
        self.name = "OnDemand"
        self.current_freq_idx = 2  # Start at balanced

    def select_action(self, state) -> int:
        """
        Args:
            state: observation vector where state[0] = cpu_utilization
        Returns:
            action: frequency index based on utilization thresholds
        """
        cpu_util = float(state[0])   # First element is CPU utilization

        # Threshold-based scaling — directly maps utilization to frequency
        if cpu_util > 0.80:
            return 4   # Turbo Boost (3.2 GHz)
        elif cpu_util > 0.60:
            return 3   # High Performance (2.4 GHz)
        elif cpu_util > 0.40:
            return 2   # Balanced (1.8 GHz)
        elif cpu_util > 0.20:
            return 1   # Low Power (1.2 GHz)
        else:
            return 0   # Ultra Low Power (0.8 GHz)

    def reset(self):
        self.current_freq_idx = 2  # Reset to balanced frequency


class ConservativeGovernor:
    """
    CONSERVATIVE GOVERNOR
    =====================
    Strategy: Like OnDemand, but changes frequency by at most ±1 step per decision.
    
    Philosophy: Smooth, gradual transitions. Avoids power spikes from sudden
    frequency jumps. Sacrifices response speed for stability.
    
    Algorithm:
      1. Compute desired frequency level (same thresholds as OnDemand)
      2. But only move ONE step toward the target (up or down)
      
    Real-world use: Battery laptops where smooth power curves matter.
    
    Limitation: Slow to react to sudden workload spikes.
    """

    def __init__(self):
        self.name = "Conservative"
        self.current_freq_idx = 2   # Start at balanced (1.8 GHz)

    def select_action(self, state) -> int:
        """
        Compute desired action (OnDemand-style) but limit change to ±1.
        """
        cpu_util = float(state[0])

        # Compute the "ideal" frequency from OnDemand logic
        if cpu_util > 0.80:
            desired = 4
        elif cpu_util > 0.60:
            desired = 3
        elif cpu_util > 0.40:
            desired = 2
        elif cpu_util > 0.20:
            desired = 1
        else:
            desired = 0

        # Only move ONE step toward the desired frequency
        # This prevents sudden jumps in power consumption
        if desired > self.current_freq_idx:
            self.current_freq_idx = min(self.current_freq_idx + 1, ACTION_SIZE - 1)
        elif desired < self.current_freq_idx:
            self.current_freq_idx = max(self.current_freq_idx - 1, 0)
        # else: stay at current frequency (it's already at the desired level)

        return self.current_freq_idx

    def reset(self):
        """Reset internal frequency state (critical: call before each test episode)."""
        self.current_freq_idx = 2   # Back to balanced


def get_all_governors() -> dict:
    """
    Returns a dictionary of all governor instances for easy access.
    Usage: governors = get_all_governors(); governors['OnDemand'].select_action(state)
    """
    return {
        'Performance':    PerformanceGovernor(),
        'Powersave':      PowersaveGovernor(),
        'OnDemand':       OnDemandGovernor(),
        'Conservative':   ConservativeGovernor(),
    }
