"""Shared CSS and HTML layout helpers for the Plant Disease Classifier Streamlit app."""

from __future__ import annotations

import html

import streamlit as st


CUSTOM_CSS = """
<style>
:root {
    --forest: #2D3A2E;
    --parchment: #F5F1E8;
    --parchment-deep: #EDE6D6;
    --terracotta: #8B5E3C;
    --terracotta-light: #A87653;
    --sage: #6B8E4E;
    --wheat: #C9A876;
    --disease-red: #A33D2C;
    --healthy-green: #4A7A3C;
    --font-sans: 'Segoe UI', system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
    --font-serif: 'Georgia', 'Cambria', 'Times New Roman', serif;
    --font-mono: 'Consolas', 'Courier New', monospace;
}

body, .stApp, .stMarkdown, .stButton, .stRadio, .stCheckbox, .stSelectbox {
    font-family: var(--font-sans);
}

.stApp {
    background-color: var(--parchment);
    background-image:
        radial-gradient(circle at 1px 1px, rgba(139,94,60,0.06) 1px, transparent 0);
    background-size: 24px 24px;
}

h1, h2, h3 {
    font-family: var(--font-serif) !important;
    color: var(--forest) !important;
    letter-spacing: -0.01em;
}

h1 {
    font-weight: 600 !important;
    font-size: 2.35rem !important;
    border-bottom: 3px solid var(--wheat);
    padding-bottom: 0.4rem;
    margin-bottom: 1.1rem !important;
}

h2 {
    font-weight: 600 !important;
    font-size: 1.5rem !important;
}

h3 {
    font-weight: 500 !important;
    color: var(--terracotta) !important;
}

.field-label {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--sage);
    border: 1px solid var(--sage);
    display: inline-block;
    padding: 2px 10px;
    border-radius: 2px;
    margin-bottom: 0.55rem;
    background: rgba(107,142,78,0.06);
}

section[data-testid="stSidebar"] {
    background-color: var(--forest);
    border-right: 1px solid var(--wheat);
}

section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] span,
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown strong,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stCheckbox label,
section[data-testid="stSidebar"] .stCheckbox p,
section[data-testid="stSidebar"] .stRadio label,
section[data-testid="stSidebar"] [data-testid="stIconMaterial"] {
    color: var(--parchment) !important;
}

section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] {
    background-color: rgba(245, 241, 232, 0.14) !important;
    border-radius: 4px;
}

section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stCheckbox label,
section[data-testid="stSidebar"] .stRadio label {
    font-family: var(--font-mono);
    font-size: 0.78rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

section[data-testid="stSidebar"] hr {
    border-color: rgba(245,241,232,0.2);
}

section[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background-color: var(--parchment) !important;
    border: 1px solid var(--wheat) !important;
    border-radius: 4px !important;
}

section[data-testid="stSidebar"] [data-baseweb="select"] div,
section[data-testid="stSidebar"] [data-baseweb="select"] span,
section[data-testid="stSidebar"] [data-baseweb="select"] svg {
    color: var(--forest) !important;
    fill: var(--forest) !important;
    -webkit-text-fill-color: var(--forest) !important;
}

[data-baseweb="popover"],
[data-baseweb="popover"] ul {
    background-color: var(--parchment) !important;
}

[data-baseweb="popover"] li,
[data-baseweb="popover"] [role="option"] {
    color: var(--forest) !important;
    background-color: var(--parchment) !important;
}

[data-baseweb="popover"] li:hover,
[data-baseweb="popover"] [role="option"]:hover,
[data-baseweb="popover"] [aria-selected="true"] {
    background-color: var(--parchment-deep) !important;
}

.stButton > button, .stDownloadButton > button {
    background-color: var(--terracotta) !important;
    color: var(--parchment) !important;
    border: none !important;
    border-radius: 3px !important;
    font-family: var(--font-sans);
    font-weight: 600;
    letter-spacing: 0.02em;
    padding: 0.5rem 1.4rem !important;
}

.stButton > button:hover, .stDownloadButton > button:hover {
    background-color: var(--terracotta-light) !important;
}

[data-testid="stFileUploader"] section {
    background-color: var(--parchment-deep);
    border: 2px dashed var(--wheat) !important;
    border-radius: 4px;
}

.field-card {
    background-color: #FFFEFA;
    border: 1px solid var(--wheat);
    border-left: 4px solid var(--sage);
    border-radius: 3px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1rem;
    overflow-wrap: anywhere;
}

.field-card.disease {
    border-left-color: var(--disease-red);
}

.field-card.healthy {
    border-left-color: var(--healthy-green);
}

.stat-block {
    text-align: left;
    padding: 0.6rem 0;
}

.stat-number {
    font-family: var(--font-serif);
    font-size: 2.2rem;
    font-weight: 600;
    color: var(--terracotta);
    line-height: 1.05;
}

.stat-label {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--forest);
    opacity: 0.7;
    margin-top: 0.3rem;
}

.field-divider {
    border: none;
    border-top: 1px dashed var(--wheat);
    margin: 1.35rem 0;
}

[data-testid="stMetric"] {
    background-color: #FFFEFA;
    border: 1px solid var(--wheat);
    border-radius: 3px;
    padding: 0.75rem 1rem;
}

[data-testid="stMetricLabel"] {
    font-family: var(--font-mono) !important;
    text-transform: uppercase;
    font-size: 0.7rem !important;
    letter-spacing: 0.06em;
}

[data-testid="stMetricValue"] {
    font-family: var(--font-serif) !important;
    color: var(--terracotta) !important;
}

.stProgress > div > div {
    background-color: var(--sage) !important;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 0.6rem;
    border-bottom: 1px solid var(--wheat);
}

.stTabs [data-baseweb="tab"] {
    padding: 0.55rem 1.05rem !important;
    font-family: var(--font-mono);
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.stTabs [data-baseweb="tab"] p {
    font-family: var(--font-mono) !important;
    font-size: 0.8rem !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin: 0 !important;
    white-space: nowrap;
}

.stTabs [aria-selected="true"] {
    color: var(--terracotta) !important;
}

.top-k-list {
    background-color: #FFFEFA;
    border: 1px solid var(--wheat);
    border-radius: 3px;
    padding: 1rem 1.25rem;
}

.top-k-row {
    display: grid;
    grid-template-columns: minmax(180px, 1.4fr) 2fr auto;
    align-items: center;
    gap: 0.9rem;
    padding: 0.45rem 0;
    border-bottom: 1px solid var(--parchment-deep);
}

.top-k-row:last-child {
    border-bottom: none;
}

.top-k-name {
    font-size: 0.92rem;
    color: var(--forest);
    font-weight: 500;
}

.top-k-track {
    width: 100%;
    height: 8px;
    background-color: var(--parchment-deep);
    border-radius: 4px;
    overflow: hidden;
}

.top-k-fill {
    height: 100%;
    background-color: var(--sage);
    border-radius: 4px;
}

.top-k-pct {
    font-family: var(--font-mono);
    font-size: 0.82rem;
    color: var(--forest);
    min-width: 58px;
    text-align: right;
}
</style>
"""


def inject_css() -> None:
    """Apply the shared CSS styles cleanly without adding blank container space."""
    st.html(CUSTOM_CSS)


def field_label(text: str) -> None:
    """Render a small uppercase monospace eyebrow label."""
    st.html(f'<span class="field-label">{html.escape(text)}</span>')


def stat_block(number: str, label: str) -> str:
    """Return HTML for a single metric callout block."""
    return (
        '<div class="stat-block">'
        f'<div class="stat-number">{html.escape(number)}</div>'
        f'<div class="stat-label">{html.escape(label)}</div>'
        "</div>"
    )


def field_divider() -> None:
    """Render a dashed horizontal divider."""
    st.html('<hr class="field-divider">')


def render_top_predictions(items: list[tuple[str, float]]) -> None:
    """Render ranked class probability bars in a single aligned HTML card."""
    rows = []
    for name, prob in items:
        pct = min(max(float(prob), 0.0), 1.0) * 100.0
        rows.append(
            '<div class="top-k-row">'
            f'<div class="top-k-name">{html.escape(name)}</div>'
            '<div class="top-k-track">'
            f'<div class="top-k-fill" style="width:{pct:.2f}%;"></div>'
            "</div>"
            f'<div class="top-k-pct">{pct:.2f}%</div>'
            "</div>"
        )
    st.html(f'<div class="top-k-list">{"".join(rows)}</div>')
