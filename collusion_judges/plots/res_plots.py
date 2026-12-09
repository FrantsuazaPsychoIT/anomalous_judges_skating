from __future__ import annotations

from pathlib import Path
from matplotlib.lines import Line2D


import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from collusion_judges.config import (
    FIGURES_PATH,  FIG_ANOM_PATH_4,
    CORR_TYPES, SCORE_TYPES 
)

color = '#0F2D69'
palette = ['#0F2D69', '#e61e3c', '#7d50b9', '#fab900', '#009b64']


def get_subset(df:pd.DataFrame, corr_type:str='pearson')->pd.DaraFrame:
    cols = ['corr_type', 'name', 'anom_rank', 'anom_score']
    
    sub_df = (
        df.loc[df['corr_type'] == corr_type, cols]
        .drop_duplicates()
        .sort_values('anom_rank')
    )
    
    return sub_df


def plot_anom_histplots(
    df,
    corr_type,
    top_n=(5, 10),
    bins=50,
    figsize=(6, 5),
    ax=None,
    save=False,
    dpi=300,
    path=FIG_ANOM_PATH_4,
):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    sub_df = get_subset(df, corr_type=corr_type)
    sns.histplot(data=sub_df, x='anom_score', bins=bins, ax=ax, color='#0F2D69')

    # 4. Подготовка цветов
    top_n = sorted(set(top_n))
    colors = sns.color_palette(
        "Reds_r", n_colors=len(top_n) + 2
    )[1:-1]

    # 5. Расчёт порогов
    for n, color in zip(top_n, colors):
        score_n = sub_df.loc[sub_df['anom_rank'] == n, 'anom_score']
        score_next = sub_df.loc[sub_df['anom_rank'] == n + 1, 'anom_score']
        threshold = (score_n.iloc[0] + score_next.iloc[0]) / 2

        if score_n.iloc[0] == score_next.iloc[0]:
            print(f'Warning: Top {n} cannot be separated by anomaly score')

        ax.axvline(threshold, color=color, linestyle='--', linewidth=1.5)

        ax.text(
            threshold,
            0.5,
            f'Top {n}',
            transform=ax.get_xaxis_transform(),
            rotation=90,
            verticalalignment='bottom',
            horizontalalignment='right',
            color=color,
            fontsize=12
        )

    # 6. Оформление графика
    ax.set_title(f'Anomaly score distribution ({corr_type})', fontsize=16)
    ax.set_xlabel('Anomaly score', fontsize=14)
    ax.set_ylabel('Number of judges', fontsize=14)

    # 7. Сохранение и отображение самостоятельной фигуры
    if own_fig:
        fig.tight_layout()

        if save:
            top_n_str = '_'.join(map(str, top_n))
            filename = f'anomaly_dist_{corr_type}_top_{top_n_str}.png'

            fig.savefig(
                path / filename,
                dpi=dpi,
                bbox_inches='tight'
            )

        plt.show()

    return fig, ax
