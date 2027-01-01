"""Pandas tables and Matplotlib charts."""
import pandas as pd
from matplotlib.figure import Figure

from config import CATEGORIES, COLORS

COLUMNS = ["Category", "Model label", "Confidence (%)", "x1", "y1", "x2", "y2"]


def results_table(detections: list) -> pd.DataFrame:
    table = pd.DataFrame(detections, columns=COLUMNS)
    table.index = range(1, len(table) + 1)
    table.index.name = "No."
    return table


def category_counts(table: pd.DataFrame) -> pd.Series:
    """Count objects per category, including categories with zero."""
    return table["Category"].value_counts().reindex(CATEGORIES, fill_value=0)


def distribution_chart(counts: pd.Series) -> Figure:
    figure = Figure(figsize=(7, 3.5))
    axis = figure.subplots()
    # Matplotlib wants RGB from 0 to 1, so reverse the BGR colours
    colors = [tuple(v / 255 for v in COLORS[c][::-1]) for c in counts.index]
    bars = axis.bar(counts.index, counts.values, color=colors)
    axis.bar_label(bars)
    axis.set_ylabel("Objects detected")
    axis.set_ylim(0, max(1, counts.max()) * 1.2)
    axis.yaxis.get_major_locator().set_params(integer=True)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    return figure
