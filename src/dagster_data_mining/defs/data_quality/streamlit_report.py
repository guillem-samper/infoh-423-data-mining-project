"""Serialize Dagster data-quality report content for the Streamlit UI.

Functions: serialize_sections.
"""

from typing import Any

import plotly.graph_objects as go

from dagster_data_mining.defs.data_quality.report import _split_title


def serialize_sections(sections: list[tuple[str, str, list[Any]]]) -> list[dict[str, Any]]:
    """Preserve section, panel and chart content in a UI-neutral structure.

    Args:
        sections: Sections passed to the standalone HTML report assembler.

    Process:
        Walk nested panels and serialize each Plotly figure with its display
        title and subtitle, without modifying the original figure.

    Returns:
        Ordered section records containing the original copy and chart data.
    """
    result = []
    for heading, intro, items in sections:
        charts = []

        def collect(item: Any, panel: str = "", description: str = "") -> None:
            if isinstance(item, tuple) and item and item[0] == "panel":
                _, panel_heading, panel_description, sub_items = item
                for sub_item in sub_items:
                    collect(sub_item, panel_heading, panel_description)
            elif isinstance(item, go.Figure):
                chart_title, chart_subtitle = _split_title(item)
                charts.append(
                    {
                        "panel": panel,
                        "description": description,
                        "title": chart_title,
                        "subtitle": chart_subtitle,
                        "figure_json": item.to_json(),
                    }
                )

        for item in items:
            collect(item)
        result.append({"heading": heading, "intro": intro, "charts": charts})
    return result