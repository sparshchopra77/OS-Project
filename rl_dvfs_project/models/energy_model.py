"""
energy_model.py — Physics-Inspired CPU Power & Energy Model
============================================================
This module implements the CMOS (Complementary Metal-Oxide-Semiconductor) 
power dissipation model, which is the same physics used by real CPU designers.

KEY FORMULA (standard CMOS power equation):
  P_dynamic = α × C × V² × f
  
  Where:
    α = activity factor (fraction of transistors switching per cycle)
    C = effective switching capacitance (Farads)
    V = supply voltage (Volts)          ← scales with frequency in DVFS!
    f = clock frequency (Hz)

  WHY V² MATTERS:
  When we double voltage, power increases by 4× (quadratic).
  When we double frequency, voltage also increases → power goes up even faster.
  This is WHY DVFS is so effective: small frequency reductions = big power savings.

  Example:
    3.2 GHz at 1.35V → P ∝ 1.35² × 3.2 = 5.83
    1.2 GHz at 1.00V → P ∝ 1.00² × 1.2 = 1.20
    Power ratio ≈ 4.85× — nearly 5× less power at 1.2 GHz!
"""

import numpy as np
from config import (CPU_FREQUENCIES, VOLTAGE_MAP, ACTIVITY_FACTOR, 
                    CAPACITANCE, BASE_POWER_STATIC, TIMESTEP_MS)


class EnergyModel:
    """
    Computes power and energy consumption for a given CPU operating point.
    
    All methods are static/pure functions — no state, easy to reason about.
    """

    @staticmethod
    def compute_power(freq_ghz: float, temperature: float = 0.5) -> dict:
        """
        Compute instantaneous power breakdown for a given frequency and temperature.
        
        Args:
            freq_ghz   : CPU frequency in GHz (e.g. 1.8)
            temperature: Normalized thermal state [0,1] (1.0 = 100°C)
        
        Returns:
            dict with 'dynamic', 'static', 'thermal', 'total' power in Watts
        """
        # Convert GHz → Hz for the formula
        f_hz    = freq_ghz * 1e9
        voltage = VOLTAGE_MAP.get(freq_ghz, 1.0)   # Volts for this frequency

        # ── Dynamic power: P = α × C × V² × f ───────────────────────────────
        # This is the power used for actual computation (switching transistors)
        p_dynamic = ACTIVITY_FACTOR * CAPACITANCE * (voltage ** 2) * f_hz

        # ── Static (leakage) power: always drawn even at idle ─────────────── 
        p_static = BASE_POWER_STATIC

        # ── Thermal overhead: hot chips leak more current ─────────────────────
        # A hotter CPU dissipates extra power due to increased leakage current
        p_thermal = p_dynamic * (1.0 + 0.1 * temperature)

        total = p_dynamic + p_static + p_thermal

        return {
            'dynamic': float(p_dynamic),
            'static':  float(p_static),
            'thermal': float(p_thermal),
            'total':   float(total),
        }

    @staticmethod
    def compute_energy(freq_ghz: float, temperature: float = 0.5,
                       dt: float = None) -> float:
        """
        Compute energy consumed in one timestep.
        
        Energy (J) = Power (W) × Time (s)
        
        Args:
            freq_ghz   : CPU frequency in GHz
            temperature: Normalized thermal state [0,1]
            dt         : Duration in seconds (defaults to TIMESTEP_MS/1000)
        
        Returns:
            Energy in Joules
        """
        if dt is None:
            dt = TIMESTEP_MS / 1000.0   # 100ms → 0.1 seconds

        power_info = EnergyModel.compute_power(freq_ghz, temperature)
        return power_info['total'] * dt

    @staticmethod
    def energy_at_all_frequencies(temperature: float = 0.5) -> dict:
        """
        Compute energy consumption for ALL frequency levels.
        Useful for building comparison tables in the UI.
        
        Returns:
            dict mapping frequency (GHz) → energy in Joules per 100ms step
        """
        return {
            freq: EnergyModel.compute_energy(freq, temperature)
            for freq in CPU_FREQUENCIES
        }

    @staticmethod
    def power_trend() -> list:
        """
        Returns a list of (freq_ghz, power_watts) pairs for plotting.
        Shows how power scales (non-linearly!) with frequency.
        """
        return [
            (f, EnergyModel.compute_power(f)['total'])
            for f in CPU_FREQUENCIES
        ]
