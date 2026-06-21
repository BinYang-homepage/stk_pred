from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Tuple, Dict




def compute_rank_ic_hit(pred_df: pd.DataFrame) -> Tuple[float, float, int, float]:
    ic_list, hit_list = [], []
    for _, g in pred_df.groupby('date'):
        g = g.dropna(subset=['pred','y_true'])
        if len(g) < 10:
            continue
        ic = g['pred'].rank().corr(g['y_true'].rank(), method='pearson')
        ic_list.append(ic)
        half = max(len(g)//2, 1)
        pred_top = set(g.sort_values('pred', ascending=False).head(half)['symbol'])
        true_top = set(g.sort_values('y_true', ascending=False).head(half)['symbol'])
        hit_list.append(len(pred_top & true_top)/half)
    if len(ic_list) == 0:
        return np.nan, np.nan, 0, np.nan
    return float(np.nanmean(ic_list)), float(np.nanstd(ic_list)), int(len(ic_list)), float(np.nanmean(hit_list))