"""
dashboard.py — Reusable Streamlit UI Components
================================================
Helper functions for cards, banners, badges and layout elements.
Keeps app.py clean by moving raw HTML/CSS out of it.
"""

import streamlit as st
from config import UI_COLORS


def metric_card(label: str, value: str, delta: str = "", color: str = None,
                icon: str = "📊", help_text: str = ""):
    """Render a glowing metric card with colored left border."""
    border_color = color or UI_COLORS['primary']
    delta_html = ""
    if delta:
        pos = "+" in delta
        dcolor = UI_COLORS['success'] if pos else UI_COLORS['danger']
        delta_html = f'<div style="color:{dcolor};font-size:12px;margin-top:4px">{delta}</div>'

    help_html = ""
    if help_text:
        help_html = f'<div title="{help_text}" style="float:right;cursor:help;color:{UI_COLORS["subtext"]};font-size:14px">ℹ️</div>'

    st.markdown(f"""
    <div style="
        background:{UI_COLORS['card']};
        border-left:4px solid {border_color};
        border-radius:10px;
        padding:16px 18px;
        margin-bottom:10px;
        box-shadow:0 0 12px {border_color}22;
    ">
        {help_html}
        <div style="color:{UI_COLORS['subtext']};font-size:12px;text-transform:uppercase;
                    letter-spacing:0.08em;margin-bottom:6px">{icon} {label}</div>
        <div style="color:{UI_COLORS['text']};font-size:26px;font-weight:700;
                    line-height:1.1">{value}</div>
        {delta_html}
    </div>
    """, unsafe_allow_html=True)


def section_header(title: str, subtitle: str = ""):
    """Render a styled section heading."""
    sub_html = f'<div style="color:{UI_COLORS["subtext"]};font-size:14px;margin-top:4px">{subtitle}</div>' if subtitle else ""
    st.markdown(f"""
    <div style="margin:24px 0 14px 0">
        <div style="color:{UI_COLORS['text']};font-size:20px;font-weight:700">{title}</div>
        {sub_html}
    </div>
    """, unsafe_allow_html=True)


def info_box(text: str, color: str = None):
    """Styled info / tip box."""
    c = color or UI_COLORS['secondary']
    st.markdown(f"""
    <div style="background:{UI_COLORS['card2']};border-left:3px solid {c};
                border-radius:8px;padding:12px 16px;margin:10px 0;
                color:{UI_COLORS['subtext']};font-size:13px;line-height:1.6">
        {text}
    </div>
    """, unsafe_allow_html=True)


def badge(text: str, color: str = None):
    """Inline technology badge."""
    c = color or UI_COLORS['primary']
    return f'<span style="background:{c}22;color:{c};border:1px solid {c}44;' \
           f'border-radius:20px;padding:3px 10px;font-size:12px;margin:2px;' \
           f'display:inline-block">{text}</span>'


def hero_banner():
    """Full-width gradient banner for the HOME page."""
    st.markdown(f"""
    <div style="
        background: linear-gradient(135deg, #1e1b4b 0%, #0f172a 40%, #0c1a2e 100%);
        border: 1px solid {UI_COLORS['primary']}44;
        border-radius: 16px;
        padding: 40px 40px 32px 40px;
        margin-bottom: 28px;
        position: relative;
        overflow: hidden;
    ">
        <div style="position:absolute;top:-60px;right:-60px;width:220px;height:220px;
                    background:radial-gradient(circle,{UI_COLORS['primary']}22 0%,transparent 70%);
                    border-radius:50%"></div>
        <div style="position:absolute;bottom:-40px;left:20%;width:160px;height:160px;
                    background:radial-gradient(circle,{UI_COLORS['secondary']}15 0%,transparent 70%);
                    border-radius:50%"></div>
        <div style="position:relative;z-index:1">
            <div style="color:{UI_COLORS['primary']};font-size:13px;font-weight:600;
                        letter-spacing:0.12em;text-transform:uppercase;margin-bottom:10px">
                ⚡ CS 454 — Operating Systems Project
            </div>
            <div style="color:{UI_COLORS['text']};font-size:34px;font-weight:800;
                        line-height:1.2;margin-bottom:10px">
                RL-DVFS: Intelligent<br>CPU Power Management
            </div>
            <div style="color:{UI_COLORS['subtext']};font-size:16px;margin-bottom:20px">
                Reinforcement Learning meets Operating Systems — Smarter than Linux governors
            </div>
            <div>
                {''.join([
                    badge('Python 3.x', UI_COLORS['primary']),
                    badge('Deep Q-Network', UI_COLORS['secondary']),
                    badge('NumPy', UI_COLORS['accent']),
                    badge('Streamlit', UI_COLORS['success']),
                    badge('Plotly', UI_COLORS['danger']),
                    badge('DVFS', UI_COLORS['primary']),
                ])}
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def training_status_bar(episode: int, total: int, epsilon: float,
                         avg_reward: float, status: str = "Training"):
    """Horizontal status bar shown during live training."""
    color_map = {"Training": UI_COLORS['primary'],
                 "Paused":   UI_COLORS['accent'],
                 "Done":     UI_COLORS['success'],
                 "Error":    UI_COLORS['danger']}
    sc = color_map.get(status, UI_COLORS['primary'])
    pct = int(episode / max(total, 1) * 100)

    st.markdown(f"""
    <div style="background:{UI_COLORS['card']};border:1px solid {UI_COLORS['border']};
                border-radius:10px;padding:14px 20px;margin-bottom:16px;
                display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px">
        <div>
            <span style="color:{UI_COLORS['subtext']};font-size:12px">EPISODE</span><br>
            <span style="color:{UI_COLORS['text']};font-size:20px;font-weight:700">{episode}</span>
            <span style="color:{UI_COLORS['subtext']};font-size:14px"> / {total}</span>
        </div>
        <div>
            <span style="color:{UI_COLORS['subtext']};font-size:12px">EPSILON (ε)</span><br>
            <span style="color:{UI_COLORS['accent']};font-size:20px;font-weight:700">{epsilon:.3f}</span>
        </div>
        <div>
            <span style="color:{UI_COLORS['subtext']};font-size:12px">AVG REWARD</span><br>
            <span style="color:{UI_COLORS['secondary']};font-size:20px;font-weight:700">{avg_reward:+.2f}</span>
        </div>
        <div>
            <span style="color:{UI_COLORS['subtext']};font-size:12px">PROGRESS</span><br>
            <span style="color:{UI_COLORS['text']};font-size:20px;font-weight:700">{pct}%</span>
        </div>
        <div style="background:{sc}22;border:1px solid {sc};border-radius:20px;
                    padding:4px 14px;color:{sc};font-size:13px;font-weight:600">
            ● {status.upper()}
        </div>
    </div>
    """, unsafe_allow_html=True)
