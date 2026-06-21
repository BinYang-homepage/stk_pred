# quantlab/labels/targets.py
from __future__ import annotations
from typing import Optional
import numpy as np
import pandas as pd
from tqdm.auto import tqdm


def winsorize_by_day(
    df: pd.DataFrame,
    col: str,
    p_low: float = 0.01,
    p_high: float = 0.99,
    min_n: int = 100,
    *,
    progress: bool = False,
    pbar_position: int = 0
) -> pd.DataFrame:
    """对某列按日期做横截面 winsor 截尾（复制返回，不地板/盖帽出现 NaN 的日子）。"""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    dates = out["date"].dropna().sort_values().unique()
    it = tqdm(dates, desc=f"Winsor({col})", unit="day", position=pbar_position,
              leave=True, dynamic_ncols=True, disable=not progress)
    for d in it:
        m = (out["date"] == d) & np.isfinite(pd.to_numeric(out[col], errors="coerce").values)
        n = int(m.sum())
        if n < min_n:
            continue
        v = out.loc[m, col].values.astype(float)
        lo = np.quantile(v, p_low)
        hi = np.quantile(v, p_high)
        v = np.clip(v, lo, hi)
        out.loc[m, col] = v
    return out


def make_target_open_to_h_close_absolute(
    feat_df: pd.DataFrame,
    horizon: int,
    *,
    filter_t1_tradable: bool = True,
    filter_t1_st: bool = True,
    progress: bool = False,
    pbar_position: int = 0,
) -> pd.DataFrame:
    """
    标签：open_{t+1} -> close_{t+h} 的绝对收益（不减去指数）。
    - 绝对收益口径： stock_close_{t+h} / stock_open_{t+1} - 1.0
    - "T+1 过滤"仅在标签阶段执行：
        * filter_t1_tradable=True  且存在 is_tradable ⇒ T+1 非可交易样本置 NaN
          若 is_tradable 不在列中，则尝试用 volume_shares / volume 在 T+1 推断（<=0 视为不可交易）
        * filter_t1_st=True        且存在 isST       ⇒ T+1 为 ST 的样本置 NaN
    - 不在 universe 阶段剔除 ST，保持与你主流程一致。
    """
    df = feat_df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    # ------- 选择价格列（优先 *_adj，回退到原始列） -------
    stock_open_col = "open_adj"  if "open_adj"  in df.columns else "open"
    stock_close_col = "close_adj" if "close_adj" in df.columns else "close"
    if stock_open_col not in df.columns or stock_close_col not in df.columns:
        raise KeyError("feat_df 需包含 open/close 或 open_adj/close_adj 列之一。")

    # ------- 个股目标收益（open_{t+1} -> close_{t+h}）-------
    df["next_open"] = df.groupby("symbol")[stock_open_col].shift(-1)
    df["h_close"]   = df.groupby("symbol")[stock_close_col].shift(-horizon)
    df["y"]         = df["h_close"] / (df["next_open"] + 1e-12) - 1.0

    # ------- 标签阶段 T+1 过滤 -------
    if filter_t1_tradable:
        if "is_tradable" in df.columns:
            t1_tradable = df.groupby("symbol")["is_tradable"].shift(-1)
            # True/1 视为可交易；其他（False/0/NaN）视为不可交易
            bad = ~(t1_tradable.astype(float) == 1.0)
            df.loc[bad, "y"] = np.nan
        else:
            # 回退：尝试用成交量推断 T+1 可交易性
            vol_col = "volume_shares" if "volume_shares" in df.columns else ("volume" if "volume" in df.columns else None)
            if vol_col is not None:
                t1_vol = df.groupby("symbol")[vol_col].shift(-1)
                bad = pd.to_numeric(t1_vol, errors="coerce") <= 0
                df.loc[bad, "y"] = np.nan

    if filter_t1_st and "isST" in df.columns:
        t1_isst = df.groupby("symbol")["isST"].shift(-1)
        df.loc[(pd.to_numeric(t1_isst, errors="coerce") == 1.0), "y"] = np.nan

    return df


def make_target_open_to_h_close_excess(
    feat_df: pd.DataFrame,
    index_df: pd.DataFrame,
    horizon: int,
    *,
    filter_t1_tradable: bool = True,
    filter_t1_st: bool = True,
    progress: bool = False,
    pbar_position: int = 0,
) -> pd.DataFrame:
    """
    标签：open_{t+1} -> close_{t+h} 的超额（相对指数）。
    - 超额口径： (stock_close_{t+h} / stock_open_{t+1} - 1) - (index_close_{t+h} / index_open_{t+1} - 1)
    - “T+1 过滤”仅在标签阶段执行：
        * filter_t1_tradable=True  且存在 is_tradable ⇒ T+1 非可交易样本置 NaN
          若 is_tradable 不在列中，则尝试用 volume_shares / volume 在 T+1 推断（<=0 视为不可交易）
        * filter_t1_st=True        且存在 isST       ⇒ T+1 为 ST 的样本置 NaN
    - 不在 universe 阶段剔除 ST，保持与你主流程一致。
    """
    df = feat_df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    # ------- 选择价格列（优先 *_adj，回退到原始列） -------
    stock_open_col = "open_adj"  if "open_adj"  in df.columns else "open"
    stock_close_col = "close_adj" if "close_adj" in df.columns else "close"
    if stock_open_col not in df.columns or stock_close_col not in df.columns:
        raise KeyError("feat_df 需包含 open/close 或 open_adj/close_adj 列之一。")

    # ------- 个股目标收益（open_{t+1} -> close_{t+h}）-------
    df["next_open"] = df.groupby("symbol")[stock_open_col].shift(-1)
    df["h_close"]   = df.groupby("symbol")[stock_close_col].shift(-horizon)
    df["y_raw"]     = df["h_close"] / (df["next_open"] + 1e-12) - 1.0

    # ------- 指数超额项（同口径，支持 *_adj 回退） -------
    idx = index_df.copy()
    idx["date"] = pd.to_datetime(idx["date"], errors="coerce")
    idx = idx.sort_values("date")
    idx_open_col  = "open_adj"  if "open_adj"  in idx.columns else "open"
    idx_close_col = "close_adj" if "close_adj" in idx.columns else "close"
    if idx_open_col not in idx.columns or idx_close_col not in idx.columns:
        raise KeyError("index_df 需包含 open/close 或 open_adj/close_adj 列之一。")

    idx["next_open"]    = idx[idx_open_col].shift(-1)
    idx["h_close"]      = idx[idx_close_col].shift(-horizon)
    idx["idx_ret_ex_h"] = idx["h_close"] / (idx["next_open"] + 1e-12) - 1.0

    df = df.merge(idx[["date", "idx_ret_ex_h"]], on="date", how="left")

    # ------- 计算超额 -------
    df["y"] = df["y_raw"] - df["idx_ret_ex_h"]

    # ------- 标签阶段 T+1 过滤 -------
    if filter_t1_tradable:
        if "is_tradable" in df.columns:
            t1_tradable = df.groupby("symbol")["is_tradable"].shift(-1)
            # True/1 视为可交易；其他（False/0/NaN）视为不可交易
            bad = ~(t1_tradable.astype(float) == 1.0)
            df.loc[bad, "y"] = np.nan
        else:
            # 回退：尝试用成交量推断 T+1 可交易性
            vol_col = "volume_shares" if "volume_shares" in df.columns else ("volume" if "volume" in df.columns else None)
            if vol_col is not None:
                t1_vol = df.groupby("symbol")[vol_col].shift(-1)
                bad = pd.to_numeric(t1_vol, errors="coerce") <= 0
                df.loc[bad, "y"] = np.nan

    if filter_t1_st and "isST" in df.columns:
        t1_isst = df.groupby("symbol")["isST"].shift(-1)
        df.loc[(pd.to_numeric(t1_isst, errors="coerce") == 1.0), "y"] = np.nan

    return df


def detect_t1_limit_up(
    feat_df: pd.DataFrame,
    *,
    limit_up_th: float = 0.098,
    eps_bp: float = 10.0,
    progress: bool = False,
    pbar_position: int = 0,
) -> pd.Series:
    """
    检测T+1涨停情况，用于分类标签生成。
    
    参数
    ----
    feat_df : 包含价格数据的DataFrame
    limit_up_th : 涨停阈值（默认0.098，即9.8%）
    eps_bp : 容差基点（默认10bp，即0.1%）
    progress : 是否显示进度条
    pbar_position : 进度条位置
    
    返回
    ----
    t1_limit_up : Series，True表示T+1涨停（开盘无法买入）
    """
    df = feat_df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    
    # 选择价格列
    close_col = "close_adj" if "close_adj" in df.columns else "close"
    open_col = "open_adj" if "open_adj" in df.columns else "open"
    
    if close_col not in df.columns or open_col not in df.columns:
        raise KeyError("feat_df 需包含 close/open 或 close_adj/open_adj 列")
    
    # 计算T+1开盘相对T日收盘的涨幅
    df["t1_open"] = df.groupby("symbol")[open_col].shift(-1)
    df["t1_chg"] = df["t1_open"] / (df[close_col] + 1e-12) - 1.0
    
    # 检测涨停
    eps = eps_bp / 10000.0  # 转换为小数
    limit_threshold = limit_up_th - eps
    
    # 涨停判断：T+1开盘涨幅 >= 涨停阈值
    t1_limit_up = df["t1_chg"] >= limit_threshold
    
    # 处理NaN值
    t1_limit_up = t1_limit_up.fillna(False)
    
    # 创建MultiIndex Series，确保日期格式一致
    date_strs = df["date"].dt.strftime("%Y-%m-%d")
    t1_limit_up_series = pd.Series(
        t1_limit_up.values,
        index=pd.MultiIndex.from_arrays([df["symbol"], date_strs], names=["symbol", "date"])
    )
    
    return t1_limit_up_series


def make_daily_rank_bins_with_limit_up(
    y: np.ndarray,
    dates: np.ndarray,
    t1_limit_up: np.ndarray,
    num_classes: int,
    *,
    min_per_class: int = 5,
    limit_up_class_id: Optional[int] = None,
) -> np.ndarray:
    """
    生成分类标签，包含涨停类别。
    
    参数
    ----
    y : 收益率数组
    dates : 日期数组
    t1_limit_up : T+1涨停标志数组
    num_classes : 总类别数（包含涨停类别）
    min_per_class : 每类最少样本数
    limit_up_class_id : 涨停类别ID（默认为num_classes-1，即最后一类）
    
    返回
    ----
    y_cls : 分类标签数组，-1表示无效，0到num_classes-1表示各类别
    """
    assert len(y) == len(dates) == len(t1_limit_up)
    
    if limit_up_class_id is None:
        limit_up_class_id = num_classes - 1  # 涨停作为最后一类
    
    C = int(num_classes)
    y_cls = np.full(len(y), -1, dtype=np.int64)
    
    # 先处理涨停样本
    limit_up_mask = t1_limit_up.astype(bool)
    y_cls[limit_up_mask] = limit_up_class_id
    
    # 对非涨停样本进行等频分桶
    dts = pd.to_datetime(dates).to_numpy()
    uniq = np.unique(dts)
    
    for d in uniq:
        idx = np.where(dts == d)[0]
        yi = y[idx]
        li = t1_limit_up[idx]
        
        # 只处理非涨停样本
        non_limit_mask = ~li.astype(bool)
        idx_non_limit = idx[non_limit_mask]
        yi_non_limit = yi[non_limit_mask]
        
        # 过滤有效值
        m = np.isfinite(yi_non_limit)
        idx_valid = idx_non_limit[m]
        yi_valid = yi_non_limit[m]
        n = len(yi_valid)
        
        if n < (C - 1) * min_per_class:  # 注意：减去涨停类别
            continue
        
        # 等频分桶（类别数减1，因为涨停占了一类）
        order = np.argsort(yi_valid)
        ranks = np.empty(n, dtype=np.int64)
        ranks[order] = np.arange(n, dtype=np.int64)
        cls = (ranks * (C - 1)) // n  # 0..C-2，加上涨停类别C-1，总共C个类别
        y_cls[idx_valid] = cls
    
    return y_cls