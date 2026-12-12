from __future__ import annotations
from pathlib import Path

import pandas as pd

def describe_df(df:pd.DataFrame):
    print(f'#observations: {df.shape[0]}')
    print(f'#columns: {df.shape[1]}')
    print(f'Columns: {list(df.columns)}')

    display(df.head(3))