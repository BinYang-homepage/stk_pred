# quantlab/backtest/selection.py
# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from copy import deepcopy

from quantlab.backtest.topk_t1 import tplus1_topk_backtest_holdH
from quantlab.report.summary import compute_performance


def _norm_k_candidates(k_candidates: List[int]) -> List[int]:
    if not k_candidates:
        return []
    ks = []
    for k in k_candidates:
        try:
            ki = int(k)
            if ki > 0:
                ks.append(ki)
        except Exception:
            continue
    # 去重并排序（小到大）
    return sorted(set(ks))


def choose_best_k_by_val(
    val_df: pd.DataFrame,
    price_df: pd.DataFrame,
    k_candidates: List[int],
    bt_cfg: dict,
    score_key: str = "sharpe",
) -> Tuple[int, Dict[int, Dict[str, float]]]:
    """
    在验证窗里用回测结果选择最优 top-K。

    参数
    ----
    val_df : 含列 ['date','symbol','pred','y_true'] 的横截面预测结果（验证窗）
    price_df : 价格与交易信息（至少需 ['date','symbol','open','close']；其余列传递到回测用）
    k_candidates : 备选 K 列表（会自动去重、过滤 <=0、排序）
    bt_cfg : 回测配置（会被拷贝后设置 top_k）
    score_key : 评分键（默认 'sharpe'；也可传 'ann_ret' 等）

    返回
    ----
    best_k, results
      - best_k: 最优K（若均失败，则回退到 bt_cfg['top_k'] 或 2）
      - results: {K: {'sharpe': float, 'ann_ret': float}}（无结果则为空字典）
    """
    # 基础校验
    need_cols = {"date", "symbol", "pred", "y_true"}
    if val_df is None or len(val_df) == 0 or not need_cols.issubset(val_df.columns):
        # 无法评估，回退
        return int(bt_cfg.get("top_k", 2)), {}

    ks = _norm_k_candidates(k_candidates)
    if not ks:
        ks = [int(bt_cfg.get("top_k", 2))]

    # 统一日期类型
    vdf = val_df.copy()
    vdf["date"] = pd.to_datetime(vdf["date"])

    results: Dict[int, Dict[str, float]] = {}
    best_k, best_score = None, -1e18

    for k in ks:
        cfg_k = deepcopy(bt_cfg)
        cfg_k["top_k"] = int(k)

        # 回测得到 NAV
        _, nav = tplus1_topk_backtest_holdH(vdf, price_df, cfg_k)

        # 绩效
        perf = compute_performance(nav)
        if not perf:
            results[k] = {}
            continue

        # 记录常用指标
        resk = {
            "sharpe": float(perf.get("sharpe", np.nan)),
            "ann_ret": float(perf.get("ann_ret", np.nan)),
        }
        results[k] = resk

        score = float(perf.get(score_key, np.nan))
        if np.isfinite(score) and score > best_score:
            best_score = score
            best_k = k

    if best_k is None:
        best_k = int(bt_cfg.get("top_k", 2))

    return best_k, results
