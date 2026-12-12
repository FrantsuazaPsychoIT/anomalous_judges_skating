from __future__ import annotations
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger
from tqdm.auto import tqdm

# Load environment variables from .env file if it exists
load_dotenv()

# ========= 1. Пути до файлов ============

PROJ_ROOT = Path(__file__).resolve().parents[1]
logger.info(f"PROJ_ROOT path is: {PROJ_ROOT}")

DATA_PATH = PROJ_ROOT / "data"

## ========     1.1. Datasets     ============
EXTERNAL_PATH = DATA_PATH / "external"
INTERIM_PATH = DATA_PATH / "interim"

PRIMARY_GRAPH_PATH = INTERIM_PATH / "graph" / "primary_graph.pkl"
NODES_2_PATH = INTERIM_PATH / "graph" / "nodes_2.parquet"
EDGES_2_PATH = INTERIM_PATH / "graph" / "edges_2.parquet"
GRAPH_2_PATH = INTERIM_PATH / "graph" / "graph_2.graphml"

PROCESSED_PATH = DATA_PATH / "processed"
WIDE_DF_PATH = INTERIM_PATH / "wide_dataset.xlsx"
LONG_DF_PATH = INTERIM_PATH / "long_dataset.xlsx"
ALL_STATS_PATH = INTERIM_PATH / "all_stats.parquet"
NODES_2_PATH = INTERIM_PATH / "nodes_2.parquet"
NODES_3_PATH = PROCESSED_PATH / "nodes_3.parquet"
NODES_4_PATH = PROCESSED_PATH / "nodes_4.parquet"
NODES_5_PATH = PROCESSED_PATH / "nodes_5_long.parquet"
COMPARE_1_PATH = PROCESSED_PATH / "compare_anom_1.parquet"

FINAL_PATH = DATA_PATH / "final"

## ========     1.1. Figs         ============

FIGURES_PATH = PROJ_ROOT / "reports" / "figures"
FIG_EXPLANATORY_PATH = FIGURES_PATH / "explanatory"
FIG_JUDGES_FEATURES = FIGURES_PATH  / 'judges_descr'
FIG_CORR_PATH_1 = FIGURES_PATH / "corr_boxplots_1"
FIG_CORR_PATH_2 = FIGURES_PATH / "corr_boxplots_2"
FIG_CORR_PATH_3 = FIGURES_PATH / "corr_histplots"

FIG_ANOM_PATH_1 = FIGURES_PATH / "anom_boxplots"
FIG_ANOM_PATH_2 = FIGURES_PATH / "anom_lineplots"
FIG_ANOM_PATH_3 = FIGURES_PATH / "anom_scatterplots"
FIG_ANOM_PATH_4 = FIGURES_PATH / "anom_histplots"

# ========= 2. HTTP / parser settings ============


REQUEST_SLEEP: float = 0.2
REQUEST_TIMEOUT: float = 30.0

DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": "collusion-judges-research-bot/1.0 (+https://example.invalid)",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

# ========= 3. Variables ============

CORR_TYPES = ("pearson", "kendall", "spearman")
SCORE_TYPES = ("components", "technique")

COLOR =  "#0F2D69"
COLORS = ['#e61e3c', '#009b64', '#7d50b9', '#0fa0d7']
ANOMALY_PALETTE = {
    False: "#C6C6C6",
    True: '#e61e3c',
}

try:
    logger.remove()
    logger.add(lambda msg: tqdm.write(msg, end=""), colorize=True)
except ModuleNotFoundError:
    pass
