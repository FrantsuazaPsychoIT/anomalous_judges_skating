from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from collusion_judges.config import (
    CORR_TYPES,
    COLOR, COLORS
)


def get_subset(df: pd.DataFrame, corr_type: str = "pearson") -> pd.DataFrame:
    """Return unique anomaly scores for one correlation type, ordered by rank."""
    cols = ["corr_type", "name", "anom_rank", "anom_score"]
    return (
        df.loc[df["corr_type"] == corr_type, cols]
        .drop_duplicates()
        .sort_values("anom_rank")
    )


def _add_top_n_thresholds(
    ax: Axes,
    sub_df: pd.DataFrame,
    top_n: Sequence[int],
    colors=COLORS
) -> None:
    top_n = sorted(set(top_n))
    colors = colors[:len(top_n)]
    
    for n, threshold_color in zip(top_n, colors):
        score_n = sub_df.loc[sub_df["anom_rank"] == n, "anom_score"].iloc[0]
        score_next = sub_df.loc[sub_df["anom_rank"] == n + 1, "anom_score"].iloc[0]
        threshold = (score_n + score_next) / 2

        if score_n == score_next:
            print(f"Warning: Top {n} cannot be separated by anomaly score")

        ax.axvline(threshold, color=threshold_color, linestyle="--", linewidth=1.5)
        ax.text(
            threshold,
            0.5,
            f"Top {n}",
            transform=ax.get_xaxis_transform(),
            rotation=90,
            verticalalignment="bottom",
            horizontalalignment="right",
            color=threshold_color,
            fontsize=12,
        )


def plot_anomaly_distribution(
    df: pd.DataFrame,
    corr_type: str,
    top_n: Sequence[int] = (5, 10),
    bins: int = 50,
    figsize: tuple[float, float] = (6, 5),
    ax: Axes | None = None,
    color=COLOR
) -> tuple[Figure, Axes]:
    """Plot the anomaly-score distribution and Top-N thresholds for one correlation type."""
    own_figure = ax is None
    if own_figure:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    sub_df = get_subset(df, corr_type=corr_type)
    sns.histplot(data=sub_df, x="anom_score", bins=bins, ax=ax, color=color)
    _add_top_n_thresholds(ax, sub_df, top_n)

    ax.set_title(f"Anomaly score distribution ({corr_type})", fontsize=16)
    ax.set_xlabel("Anomaly score", fontsize=14)
    ax.set_ylabel("Number of judges", fontsize=14)

    if own_figure:
        fig.tight_layout()

    return fig, ax


def plot_anomaly_distributions(
    df: pd.DataFrame,
    corr_types: Sequence[str] = CORR_TYPES,
    top_n: Sequence[int] = (5, 10),
    bins: int = 50,
    figsize: tuple[float, float] | None = None,
) -> tuple[Figure, list[Axes]]:
    """Plot one shared-y anomaly-score panel for each correlation type."""
    corr_types = tuple(corr_types)
    if not corr_types:
        raise ValueError("corr_types must contain at least one correlation type")

    if figsize is None:
        figsize = (5 * len(corr_types), 5)

    fig, axes_array = plt.subplots(
        1,
        len(corr_types),
        figsize=figsize,
        sharey=True,
        squeeze=False,
    )
    axes = list(axes_array.ravel())

    for ax, corr_type in zip(axes, corr_types):
        plot_anomaly_distribution(
            df=df,
            corr_type=corr_type,
            top_n=top_n,
            bins=bins,
            ax=ax,
        )

    for ax in axes[1:]:
        ax.set_ylabel("")

    fig.tight_layout()
    return fig, axes
