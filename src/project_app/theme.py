"""Shared Happy Hours Market styling for Streamlit pages."""

import plotly.graph_objects as go
import streamlit as st


INK = "#2E2E2A"
INK_SOFT = "#56564B"
CREAM = "#FDF9EE"
YELLOW = "#FFDE14"
LINE = "#ECE8DC"
MUTED = "#6B6963"
BODY_FONT = '"Segoe UI", "Trebuchet MS", sans-serif'
DISPLAY_FONT = '"Trebuchet MS", "Segoe UI", sans-serif'
_PLOTLY_COLOR_REMAP = {
  "#17402B": INK,
  "#2B2D2B": INK,
  "#2A2B29": INK,
  "#444": INK,
  "#5E9E78": "#2F7D52",
  "#E5F0E9": "#F4F0E6",
  "#D9A21B": "#A98F00",
  "#F2C200": YELLOW,
  "#C4553F": "#B44B30",
  "#565956": "#8C8A82",
  "#D9D6CC": "#ECE8DC",
  "#7A5C8E": "#8C8A82",
  "RGBA(94, 158, 120, .15)": "rgba(47, 125, 82, .15)",
}

_APP_CSS = f"""
<style>
:root {{
  --hhm-ink: {INK};
  --hhm-ink-soft: {INK_SOFT};
  --hhm-cream: {CREAM};
  --hhm-yellow: {YELLOW};
  --hhm-line: {LINE};
  --hhm-muted: {MUTED};
}}

html, body {{
  color: var(--hhm-ink);
  font-family: {BODY_FONT};
}}

.stApp, [data-testid='stAppViewContainer'] {{
  background: var(--hhm-cream);
  color: var(--hhm-ink);
}}

[data-testid='stHeader'] {{ background: transparent; }}

[data-testid='stMainBlockContainer'] {{
  max-width: 1440px;
  padding-top: 1.75rem;
  padding-bottom: 3rem;
}}

[data-testid='stMainBlockContainer'] [data-testid='stVerticalBlock'],
[data-testid='stMainBlockContainer'] [data-testid='stHorizontalBlock'],
[data-testid='stMainBlockContainer'] [data-testid='stColumn'],
[data-testid='stMainBlockContainer'] [data-testid='stMarkdownContainer'],
[data-testid='stMainBlockContainer'] [data-testid='stAlert'] {{
  min-width: 0;
  max-width: 100%;
}}

[data-testid='stMainBlockContainer'] [data-testid='stMarkdownContainer'] p,
[data-testid='stMainBlockContainer'] [data-testid='stMarkdownContainer'] li,
[data-testid='stMainBlockContainer'] [data-testid='stMarkdownContainer'] a {{
  overflow-wrap: anywhere;
  white-space: normal !important;
}}

h1, h2, h3, h4, h5, h6 {{
  color: var(--hhm-ink);
  font-family: {DISPLAY_FONT};
  font-weight: 700;
  letter-spacing: 0;
  line-height: 1.2;
  overflow-wrap: anywhere;
}}

h1 {{ font-size: 2.15rem; }}
h2 {{ font-size: 1.55rem; }}
h3 {{ font-size: 1.2rem; }}

a {{ color: #665500; text-underline-offset: 0.15em; }}

[data-testid='stPageLink'] a {{
  display: flex;
  min-height: 2.5rem;
  align-items: center;
  padding: 0.6rem 0.9rem;
  border: 1px solid #D8D1BF;
  border-radius: 7px;
  background: #FFFFFF;
  color: var(--hhm-ink);
  font-weight: 700;
  text-decoration: none;
}}

[data-testid='stPageLink'] a:hover {{
  border-color: #C6AA00;
  background: #FFF8D8;
}}

[data-testid='stSidebar'] {{
  background: #F7F1E3;
  border-right: 1px solid var(--hhm-line);
}}

[data-testid='stSidebarNavLink'] {{
  border-radius: 6px;
  color: var(--hhm-ink-soft);
}}

[data-testid='stSidebarNavLink']:hover {{
  background: #F0E8D2;
  color: var(--hhm-ink);
}}

[data-testid='stSidebarNavLink'][aria-current='page'] {{
  background: var(--hhm-yellow);
  color: var(--hhm-ink);
  font-weight: 700;
}}

.stButton > button,
[data-testid='stDownloadButton'] > button,
[data-testid='stLinkButton'] > a {{
  min-height: 2.5rem;
  border: 1px solid #D8D1BF;
  border-radius: 7px;
  color: var(--hhm-ink);
  font-weight: 700;
}}

.stButton > button[kind='primary'],
[data-testid='stDownloadButton'] > button[kind='primary'] {{
  border-color: #C6AA00;
  background: var(--hhm-yellow);
  color: var(--hhm-ink);
}}

.stButton > button[kind='primary']:hover,
[data-testid='stDownloadButton'] > button[kind='primary']:hover {{
  border-color: #A98F00;
  background: #FFE84D;
  color: var(--hhm-ink);
}}

[data-baseweb='input'] input,
[data-baseweb='textarea'] textarea,
[data-baseweb='select'] > div {{
  border-color: #D8D1BF;
  background: #FFFFFF;
  color: var(--hhm-ink);
}}

[data-baseweb='input']:focus-within,
[data-baseweb='textarea']:focus-within,
[data-baseweb='select']:focus-within {{
  border-color: #927A00;
  box-shadow: 0 0 0 2px rgba(255, 222, 20, 0.35);
}}

[role='radio'][aria-checked='true'],
[role='radio'][aria-checked='true'] *,
[role='checkbox'][aria-checked='true'],
[role='checkbox'][aria-checked='true'] * {{
  color: var(--hhm-ink) !important;
}}

:focus-visible {{ outline: 2px solid #806B00; outline-offset: 2px; }}

[data-testid='stMetric'] {{
  min-height: 6rem;
  padding: 0.9rem 1rem;
  border: 1px solid var(--hhm-line);
  border-radius: 6px;
  background: #FFFFFF;
}}

[data-testid='stMetricLabel'] {{ color: var(--hhm-ink-soft); font-weight: 600; }}
[data-testid='stMetricLabel'],
[data-testid='stMetricLabel'] > div,
[data-testid='stMetricLabel'] p {{
  overflow: visible !important;
  text-overflow: clip !important;
  white-space: normal !important;
  line-height: 1.35;
}}

[data-testid='stMetricValue'],
[data-testid='stMetricValue'] > div {{
  color: var(--hhm-ink);
  font-weight: 700;
  overflow: visible !important;
  overflow-wrap: anywhere;
  text-overflow: clip !important;
  white-space: normal !important;
}}

[data-testid='stMetricValue'] p {{
  overflow-wrap: anywhere !important;
  white-space: normal !important;
}}

.stTabs [data-baseweb='tab'] {{ color: var(--hhm-ink-soft); font-weight: 700; }}
.stTabs [data-baseweb='tab'][aria-selected='true'] {{ color: var(--hhm-ink); }}
.stTabs [data-baseweb='tab-highlight'] {{ background: var(--hhm-yellow); }}

[data-testid='stExpander'] {{
  border: 1px solid var(--hhm-line);
  border-radius: 6px;
  background: #FFFFFF;
}}

[data-testid='stAlert'] {{ border-radius: 6px; }}

@media (max-width: 700px) {{
  [data-testid='stMainBlockContainer'] {{ padding: 1rem 1rem 2rem; }}
  h1 {{ font-size: 1.8rem; }}
  h2 {{ font-size: 1.4rem; }}
  [data-testid='stMetricValue'] {{ font-size: 1.3rem !important; }}
}}

@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{
    scroll-behavior: auto !important;
    transition-duration: 0.01ms !important;
  }}
}}
</style>
"""


def apply_app_theme() -> None:
    """Apply shared page styling after Streamlit page configuration."""
    st.markdown(_APP_CSS, unsafe_allow_html=True)


def apply_plotly_theme(figure: go.Figure) -> None:
    """Apply the app palette to a native Streamlit Plotly figure."""
    def remap_color(value):
        if isinstance(value, str):
            return _PLOTLY_COLOR_REMAP.get(value.upper(), value)
        if isinstance(value, (list, tuple)):
            return [remap_color(item) for item in value]
        return value

    for trace in figure.data:
        marker = getattr(trace, "marker", None)
        if marker is not None:
            marker_color = getattr(marker, "color", None)
            if marker_color is not None:
                marker.color = remap_color(marker_color)
            colorscale = getattr(marker, "colorscale", None)
            if colorscale is not None:
                marker.colorscale = remap_color(colorscale)
            marker_line = getattr(marker, "line", None)
            marker_line_color = getattr(marker_line, "color", None)
            if marker_line is not None and hasattr(marker_line, "color"):
              marker.line.color = remap_color(marker_line_color) if marker_line_color is not None else INK
        line = getattr(trace, "line", None)
        line_color = getattr(line, "color", None)
        if line_color is not None:
            trace.line.color = remap_color(line_color)
        if hasattr(trace, "fillcolor") and trace.fillcolor is not None:
            trace.fillcolor = remap_color(trace.fillcolor)

    figure.update_layout(
        colorway=[INK, "#A98F00", "#8C8A82", "#2F7D52", "#B44B30"],
        font={"family": BODY_FONT, "color": INK, "size": 13},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel={
            "bgcolor": INK,
            "bordercolor": INK,
            "font": {"family": BODY_FONT, "color": "#FFFFFF", "size": 12},
        },
    )
    figure.update_xaxes(
        automargin=True,
        gridcolor="#E9E4D8",
        linecolor="#D8D1BF",
        tickfont={"color": INK_SOFT},
        title_font={"color": MUTED},
        zerolinecolor="#D8D1BF",
    )
    figure.update_yaxes(
        automargin=True,
        gridcolor="#E9E4D8",
        linecolor="#D8D1BF",
        tickfont={"color": INK_SOFT},
        title_font={"color": MUTED},
        zerolinecolor="#D8D1BF",
    )