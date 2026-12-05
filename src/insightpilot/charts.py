"""Convert a ChartSpec into a Vega-Lite spec (rendered natively by Streamlit)."""

from __future__ import annotations

import re
from typing import Any

from insightpilot.models import ChartSpec

_DATE = re.compile(r"^\d{4}-\d{2}(-\d{2})?$")
_MARK = {"bar": "bar", "line": {"type": "line", "point": True}, "area": "area",
         "scatter": "point"}


def _field_type(values: list[Any]) -> str:
    sample = [v for v in values if v is not None][:50]
    if sample and all(isinstance(v, int | float) for v in sample):
        return "quantitative"
    if sample and all(isinstance(v, str) and _DATE.match(v) for v in sample):
        return "temporal"
    return "nominal"


def to_vega_lite(chart: ChartSpec) -> dict[str, Any]:
    def col(name: str) -> list[Any]:
        return [row.get(name) for row in chart.data]

    x_type = _field_type(col(chart.x))
    if chart.chart_type == "bar" and x_type == "quantitative":
        x_type = "ordinal"
    encoding: dict[str, Any] = {
        "x": {"field": chart.x, "type": x_type, "title": chart.x.replace("_", " ")},
        "y": {"field": chart.y, "type": "quantitative", "title": chart.y.replace("_", " ")},
        "tooltip": [{"field": k} for k in (chart.data[0].keys() if chart.data else [])],
    }
    if x_type == "temporal" and all(len(str(v)) == 7 for v in col(chart.x) if v):
        encoding["x"]["timeUnit"] = "yearmonth"
    if chart.color:
        encoding["color"] = {"field": chart.color, "type": "nominal"}
        if chart.chart_type == "bar" and x_type != "temporal":
            encoding["xOffset"] = {"field": chart.color}
    return {
        "title": chart.title,
        "data": {"values": chart.data},
        "mark": _MARK[chart.chart_type],
        "encoding": encoding,
    }
