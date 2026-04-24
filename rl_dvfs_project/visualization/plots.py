"""
plots.py — All Plotly Visualization Functions
===============================================
Every chart in the app is defined here as a standalone function.
Charts support both 'light' (default, for Streamlit app and notebook)
and 'dark' themes.

WHY PLOTLY?
  - Interactive (hover tooltips, zoom, pan)
  - Works natively inside Streamlit via st.plotly_chart()
  - Supports complex chart types (radar, dual-axis, heatmap)
  - Renders perfectly in Jupyter notebooks too
"""

import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from config import UI_COLORS, UI_COLORS_LIGHT, AGENT_COLORS, ACTION_LABELS, CPU_FREQUENCIES


# ── THEME DEFINITIONS ─────────────────────────────────────────────────────────
def _get_theme(theme: str = 'light') -> dict:
    """Return a Plotly layout dict for the requested theme."""
    if theme == 'dark':
        C = UI_COLORS
        return dict(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color=C['text'], size=13, family="Inter, sans-serif"),
            xaxis=dict(gridcolor=C['grid'], linecolor=C['border'],
                       zerolinecolor=C['border']),
            yaxis=dict(gridcolor=C['grid'], linecolor=C['border'],
                       zerolinecolor=C['border']),
            legend=dict(bgcolor="rgba(17,24,39,0.8)",
                        bordercolor=C['border'], borderwidth=1),
            margin=dict(l=50, r=20, t=55, b=40),
        )
    else:  # light
        C = UI_COLORS_LIGHT
        return dict(
            plot_bgcolor="white",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color=C['text'], size=13, family="Inter, sans-serif"),
            xaxis=dict(gridcolor=C['grid'], linecolor=C['border'],
                       zerolinecolor=C['border']),
            yaxis=dict(gridcolor=C['grid'], linecolor=C['border'],
                       zerolinecolor=C['border']),
            legend=dict(bgcolor="rgba(255,255,255,0.9)",
                        bordercolor=C['border'], borderwidth=1),
            margin=dict(l=50, r=20, t=55, b=40),
        )


def _get_colors(theme: str = 'light') -> dict:
    return UI_COLORS_LIGHT if theme == 'light' else UI_COLORS


def _apply_theme(fig: go.Figure, title: str = "", height: int = 350,
                 theme: str = 'light') -> go.Figure:
    """Apply theme + title to any Plotly figure."""
    C      = _get_colors(theme)
    layout = _get_theme(theme)
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=C['text']), x=0.01),
        height=height,
        **layout,
    )
    fig.update_xaxes(gridcolor=C['grid'], linecolor=C['border'],
                     zerolinecolor=C['border'])
    fig.update_yaxes(gridcolor=C['grid'], linecolor=C['border'],
                     zerolinecolor=C['border'])
    return fig


def _agent_colors(theme: str = 'light') -> dict:
    """Return per-agent color map — use light-friendly versions for light theme."""
    if theme == 'light':
        return {
            'RL Agent':     '#4f46e5',
            'OnDemand':     '#0ea5e9',
            'Performance':  '#dc2626',
            'Powersave':    '#059669',
            'Conservative': '#f59e0b',
        }
    return AGENT_COLORS


class DVFSPlots:
    """
    All chart functions for the RL-DVFS Simulator.
    Each method takes data → returns Plotly Figure.
    All accept optional theme='light'|'dark'.
    """

    # ── 1. REWARD CURVE ───────────────────────────────────────────────────────
    @staticmethod
    def plot_reward_curve(episodes: list, rewards: list,
                          smoothed: list = None, theme: str = 'light') -> go.Figure:
        """
        Line chart: Episode Reward over Training.
        Raw rewards (thin & transparent) + moving average (bold trend line).
        """
        C   = _get_colors(theme)
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=episodes, y=rewards,
            mode='lines', name='Raw Reward',
            line=dict(color=C['primary'], width=1),
            opacity=0.35,
        ))

        if smoothed and len(smoothed) == len(episodes):
            fig.add_trace(go.Scatter(
                x=episodes, y=smoothed,
                mode='lines', name='10-ep Moving Average',
                line=dict(color=C['secondary'], width=2.5),
            ))

        fig.update_layout(xaxis_title="Episode", yaxis_title="Total Reward")
        return _apply_theme(fig, "📈 Episode Reward over Training", theme=theme)

    # ── 2. EPSILON DECAY CURVE ────────────────────────────────────────────────
    @staticmethod
    def plot_epsilon_decay(episodes: list, epsilons: list,
                           theme: str = 'light') -> go.Figure:
        """
        Line chart: ε (epsilon) value over training.
        Shows exploration → exploitation trade-off.
        """
        C   = _get_colors(theme)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=episodes, y=epsilons,
            mode='lines', fill='tozeroy', name='Epsilon (ε)',
            line=dict(color=C['accent'], width=2),
            fillcolor=f"rgba(245,158,11,0.12)",
        ))

        if epsilons:
            fig.add_hline(y=0.05, line_dash="dash", line_color=C['danger'],
                          annotation_text="Min ε = 0.05",
                          annotation_font_color=C['subtext'])

        fig.update_layout(xaxis_title="Episode", yaxis_title="Epsilon (ε)")
        return _apply_theme(fig, "🎲 Exploration Rate (Epsilon) Decay", theme=theme)

    # ── 3. ENERGY COMPARISON BAR ──────────────────────────────────────────────
    @staticmethod
    def plot_energy_comparison(results: dict, theme: str = 'light') -> go.Figure:
        """
        Grouped bar chart: Total energy per agent per workload type.
        results = { 'RL Agent': {'Bursty': 12.3, ...}, ... }
        """
        agents    = list(results.keys())
        workloads = list(next(iter(results.values())).keys()) if results else []
        ac        = _agent_colors(theme)
        fig       = go.Figure()

        for agent in agents:
            values = [results[agent].get(wl, 0) for wl in workloads]
            fig.add_trace(go.Bar(
                name=agent, x=workloads, y=values,
                marker_color=ac.get(agent, '#94a3b8'),
                marker_line_color="rgba(0,0,0,0.15)", marker_line_width=1,
            ))

        fig.update_layout(
            barmode='group',
            xaxis_title="Workload Type",
            yaxis_title="Total Energy (Joules)",
            bargap=0.15, bargroupgap=0.05,
        )
        return _apply_theme(fig, "⚡ Energy Consumption Comparison",
                            height=380, theme=theme)

    # ── 4. PERFORMANCE RADAR ──────────────────────────────────────────────────
    @staticmethod
    def plot_performance_radar(radar_data: dict, theme: str = 'light') -> go.Figure:
        """
        Spider/polar chart comparing agents across 5 dimensions.
        radar_data = { 'RL Agent': [energy_eff, perf, thermal, sla, adaptability], ... }
        Each value on [0, 100].
        """
        C = _get_colors(theme)
        ac = _agent_colors(theme)
        categories = [
            'Energy Efficiency', 'Performance', 'Thermal Mgmt',
            'SLA Compliance', 'Adaptability', 'Energy Efficiency'  # Close loop
        ]

        fig = go.Figure()
        for agent, values in radar_data.items():
            vals  = list(values) + [values[0]]
            color = ac.get(agent, C['subtext'])
            # Build transparent fill color
            hex_c = color.lstrip('#')
            r, g, b = int(hex_c[0:2], 16), int(hex_c[2:4], 16), int(hex_c[4:6], 16)
            fill_color = f"rgba({r},{g},{b},0.12)"

            fig.add_trace(go.Scatterpolar(
                r=vals, theta=categories,
                fill='toself', name=agent,
                line_color=color, fillcolor=fill_color, opacity=0.85,
            ))

        polar_bg = "white" if theme == 'light' else "rgba(0,0,0,0)"
        fig.update_layout(
            polar=dict(
                bgcolor=polar_bg,
                radialaxis=dict(visible=True, range=[0, 100],
                                gridcolor=C['grid'], linecolor=C['border'],
                                tickfont=dict(color=C['subtext'], size=10)),
                angularaxis=dict(gridcolor=C['grid'], linecolor=C['border'],
                                 tickfont=dict(color=C['text'], size=11)),
            ),
        )
        return _apply_theme(fig, "🕸️ Multi-Dimensional Agent Comparison",
                            height=440, theme=theme)

    # ── 5. FREQUENCY TIMELINE (DUAL AXIS) ─────────────────────────────────────
    @staticmethod
    def plot_frequency_timeline(steps: list, util_trace: list,
                                freq_trace: list, agent_name: str = "RL Agent",
                                theme: str = 'light') -> go.Figure:
        """
        Dual-axis line chart: CPU utilization (left Y) + chosen frequency (right Y).
        Shows how the agent responds to changing workloads in real-time.
        """
        C   = _get_colors(theme)
        fig = make_subplots(specs=[[{"secondary_y": True}]])

        # CPU Utilization — filled area
        fig.add_trace(
            go.Scatter(
                x=steps, y=util_trace, mode='lines',
                name='CPU Utilization',
                line=dict(color=C['secondary'], width=2),
                fill='tozeroy',
                fillcolor=f"rgba({44},{130 if theme=='light' else 211},{230 if theme=='light' else 238},0.10)",
            ),
            secondary_y=False,
        )

        # Chosen Frequency — step line (discrete jumps)
        fig.add_trace(
            go.Scatter(
                x=steps, y=freq_trace, mode='lines',
                name='CPU Frequency (GHz)',
                line=dict(color=C['primary'], width=2.5),
                line_shape='hv',
            ),
            secondary_y=True,
        )

        fig.update_yaxes(title_text="CPU Utilization", secondary_y=False,
                         range=[0, 1.15], gridcolor=C['grid'], linecolor=C['border'])
        fig.update_yaxes(title_text="Frequency (GHz)", secondary_y=True,
                         range=[0, 3.7], gridcolor="rgba(0,0,0,0)",
                         linecolor=C['border'], tickvals=CPU_FREQUENCIES)
        fig.update_xaxes(title_text="Timestep", gridcolor=C['grid'])

        return _apply_theme(fig, f"🔄 {agent_name}: Workload vs Frequency",
                            height=360, theme=theme)

    # ── 6. ACTION DISTRIBUTION DONUT ─────────────────────────────────────────
    @staticmethod
    def plot_action_distribution(action_counts: list,
                                 theme: str = 'light') -> go.Figure:
        """
        Donut chart: How often did the agent pick each frequency?
        """
        C = _get_colors(theme)
        labels = list(ACTION_LABELS.values())
        colors = [C['success'], C['secondary'], C['primary'], C['accent'], C['danger']]

        total = sum(action_counts)
        if total == 0:
            action_counts = [1, 1, 1, 1, 1]

        bg = 'white' if theme == 'light' else '#0a0e1a'
        fig = go.Figure(go.Pie(
            labels=labels, values=action_counts, hole=0.55,
            marker=dict(colors=colors, line=dict(color=bg, width=2)),
            textinfo='percent',
            textfont=dict(size=12, color='white'),
            hovertemplate="<b>%{label}</b><br>Count: %{value}<br>%{percent}<extra></extra>",
        ))

        fig.add_annotation(
            text=f"<b>{total:,}</b><br>actions",
            x=0.5, y=0.5, font_size=14,
            font_color=C['subtext'], showarrow=False,
        )

        return _apply_theme(fig, "🎯 Action (Frequency) Distribution",
                            height=360, theme=theme)

    # ── 7. EDP COMPARISON ─────────────────────────────────────────────────────
    @staticmethod
    def plot_edp_comparison(agents: list, edp_values: list,
                            theme: str = 'light') -> go.Figure:
        """
        Horizontal bar chart: Energy-Delay Product per agent.
        Lower EDP = better balance of energy + performance.
        """
        C = _get_colors(theme)
        colors = [C['primary'] if a == 'RL Agent' else C['subtext'] for a in agents]

        fig = go.Figure(go.Bar(
            y=agents, x=edp_values, orientation='h',
            marker=dict(color=colors,
                        line=dict(color="rgba(0,0,0,0.1)", width=1)),
            text=[f"{v:.4f}" for v in edp_values],
            textposition='outside',
            textfont=dict(color=C['text'], size=12),
        ))

        fig.update_layout(
            xaxis_title="Energy-Delay Product (lower = better)",
            yaxis_title="",
            xaxis=dict(gridcolor=C['grid']),
        )
        return _apply_theme(fig, "📉 Energy-Delay Product (EDP) Comparison",
                            height=320, theme=theme)

    # ── 8. STATE-ACTION HEATMAP ───────────────────────────────────────────────
    @staticmethod
    def plot_state_action_heatmap(heatmap_data: np.ndarray,
                                  theme: str = 'light') -> go.Figure:
        """
        2D heatmap: X = CPU utilization bins, Y = Temperature bins.
        Color = learned frequency action. Visualizes the RL policy directly.
        """
        C = _get_colors(theme)
        util_bins = ['0–20%', '20–40%', '40–60%', '60–80%', '80–100%']
        temp_bins = ['Cool (0–40°C)', 'Warm (40–60°C)',
                     'Hot (60–80°C)', 'Very Hot (>80°C)']

        colorscale = [
            [0.00, C['success']],
            [0.25, C['secondary']],
            [0.50, C['primary']],
            [0.75, C['accent']],
            [1.00, C['danger']],
        ]

        fig = go.Figure(go.Heatmap(
            z=heatmap_data, x=util_bins, y=temp_bins,
            colorscale=colorscale, zmin=0, zmax=4,
            hoverongaps=False,
            colorbar=dict(
                title="Freq Action",
                tickvals=[0, 1, 2, 3, 4],
                ticktext=['0.8G', '1.2G', '1.8G', '2.4G', '3.2G'],
                tickfont=dict(color=C['subtext']),
                titlefont=dict(color=C['subtext']),
            ),
            text=[[ACTION_LABELS.get(int(v), str(v)) if not np.isnan(v) else 'N/A'
                   for v in row] for row in heatmap_data],
            texttemplate="%{text}",
            textfont=dict(size=9, color='white'),
        ))

        fig.update_layout(
            xaxis_title="CPU Utilization",
            yaxis_title="Temperature Level",
        )
        return _apply_theme(fig, "🗺️ Learned Policy Heatmap (State → Action)",
                            height=360, theme=theme)

    # ── 9. LOSS CURVE ─────────────────────────────────────────────────────────
    @staticmethod
    def plot_loss_curve(steps: list, losses: list,
                        theme: str = 'light') -> go.Figure:
        """Training loss (MSE) over time. Should decrease as the network learns."""
        if not losses:
            return go.Figure()
        C = _get_colors(theme)

        arr     = np.array(losses, dtype=np.float32)
        window  = max(1, len(arr) // 20)
        smoothed = []
        for i in range(len(arr)):
            st = max(0, i - window + 1)
            smoothed.append(float(np.mean(arr[st:i + 1])))

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=steps, y=losses, mode='lines', name='Raw Loss',
            line=dict(color=C['danger'], width=1), opacity=0.3))
        fig.add_trace(go.Scatter(
            x=steps, y=smoothed, mode='lines', name='Smoothed Loss',
            line=dict(color=C['accent'], width=2)))

        fig.update_layout(xaxis_title="Training Step", yaxis_title="MSE Loss")
        return _apply_theme(fig, "📉 Training Loss Curve", height=300, theme=theme)

    # ── 10. Q-VALUE EVOLUTION ─────────────────────────────────────────────────
    @staticmethod
    def plot_q_value_evolution(episodes: list, q_values: list,
                               theme: str = 'light') -> go.Figure:
        """
        Mean Q-value per episode over training.
        Rising + stabilizing Q-values indicate the agent is learning.
        """
        C   = _get_colors(theme)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=episodes, y=q_values, mode='lines',
            fill='tozeroy', name='Mean Q-Value',
            line=dict(color=C['success'], width=2),
            fillcolor="rgba(5,150,105,0.10)",
        ))

        fig.update_layout(xaxis_title="Episode", yaxis_title="Mean Q-Value")
        return _apply_theme(fig, "🧠 Q-Value Evolution (Learning Progress)",
                            height=300, theme=theme)

    # ── 11. CUMULATIVE ENERGY ─────────────────────────────────────────────────
    @staticmethod
    def plot_cumulative_energy(episodes: list, energy_dict: dict,
                               theme: str = 'light') -> go.Figure:
        """
        Area chart: Cumulative energy consumed over episodes.
        Lower slope = more energy-efficient agent.
        """
        C   = _get_colors(theme)
        ac  = _agent_colors(theme)
        fig = go.Figure()

        for agent, energies in energy_dict.items():
            if not energies:
                continue
            cumulative = list(np.cumsum(energies))
            ep_range   = episodes[:len(cumulative)]
            color      = ac.get(agent, C['subtext'])

            fig.add_trace(go.Scatter(
                x=ep_range, y=cumulative, mode='lines', name=agent,
                line=dict(color=color,
                          width=2.5 if agent == 'RL Agent' else 1.5),
            ))

        fig.update_layout(xaxis_title="Episode", yaxis_title="Cumulative Energy (J)")
        return _apply_theme(fig, "⚡ Cumulative Energy Consumed",
                            height=340, theme=theme)

    # ── 12. POWER BREAKDOWN PIE ───────────────────────────────────────────────
    @staticmethod
    def plot_power_breakdown(dynamic: float, static: float, thermal: float,
                             theme: str = 'light') -> go.Figure:
        """
        Pie chart: dynamic/static/thermal power breakdown at a given frequency.
        """
        C   = _get_colors(theme)
        bg  = 'white' if theme == 'light' else '#0a0e1a'
        fig = go.Figure(go.Pie(
            labels=['Dynamic (Computation)', 'Static (Leakage)', 'Thermal Overhead'],
            values=[dynamic, static, thermal],
            hole=0.4,
            marker=dict(
                colors=[C['primary'], C['success'], C['danger']],
                line=dict(color=bg, width=2),
            ),
            textinfo='label+percent',
            textfont=dict(size=11),
        ))
        return _apply_theme(fig, "💡 Power Breakdown (at current frequency)",
                            height=320, theme=theme)
