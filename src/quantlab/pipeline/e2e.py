# quantlab/pipeline/e2e.py
# -*- coding: utf-8 -*-
"""
端到端选股「训练 / 预测」的共享流水线逻辑（单一事实来源）。

把 run_experiment_e2e_modified_v2.py 与 run_predict_e2e_modified_v2.py 之间
重复的「特征列定义 / 特征构建 / 分类标签生成 / 切窗日历 / 训练窗口解析」抽取到此处，
确保训练与预测口径完全一致、永不漂移。

设计原则：
- 不做 I/O 编排（下载/保存由顶层脚本负责），只负责纯计算。
- 行为与原脚本逐字一致：相同的特征列顺序、相同的标签/分桶口径、相同的窗口公式。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from quantlab.utils.misc import safe_build_price_df
from quantlab.features.engine import compute_features
from quantlab.labels.targets import (
    make_target_open_to_h_close_absolute,
    winsorize_by_day,
    detect_t1_limit_up,
    make_daily_rank_bins_with_limit_up,
)


# =========================================================
# 特征列定义（单一来源；训练与预测共用同一顺序）
# =========================================================
BASE_23: List[str] = [
    "ret1", "ma5", "ma20", "vol5", "vol20", "vol_z", "close_open_ratio", "IBS", "RangePct", "BodyPct",
    "UpperShadow", "LowerShadow", "GapOpen", "ATR_Exp", "RVol5", "RVol20", "VWAPDev",
    "DonchianBreak20", "BreakRatio20", "BB_Width", "BB_Pos", "RSI3", "Mom20_cs_z",
]
EXTRAS: List[str] = [
    "Amihud5", "Amihud20", "Parkinson10", "RS10", "LimitUp", "LimitDown", "OneTick", "SuspendedLen",
    "CAPMResVol20", "GapOpen_cs_z", "BB_Pos_cs_z", "ATR_Exp_cs_z", "Amihud20_cs_z", "RSI3_cs_z",
]
TRADABILITY_FEATURES: List[str] = [
    "limit_up_prob", "open_limit_up", "intraday_limit_up", "price_stability",
    "volume_ratio_ma5", "volume_ratio_ma20", "intraday_vol", "gap_size",
    "is_tradable",  # 可交易性标记，用于回测过滤
]


def select_seq_cols(feat_df: pd.DataFrame) -> List[str]:
    """按固定优先级选择实际存在的训练特征列（顺序：BASE_23 -> EXTRAS -> 可交易性）。"""
    seq_cols = (
        [c for c in BASE_23 if c in feat_df.columns]
        + [c for c in EXTRAS if c in feat_df.columns]
        + [c for c in TRADABILITY_FEATURES if c in feat_df.columns]
    )
    if not seq_cols:
        raise RuntimeError("未找到可用特征列 seq_cols")
    return seq_cols


# =========================================================
# 可交易性特征（8 个）
# =========================================================
def add_tradability_features(feat_df: pd.DataFrame) -> pd.DataFrame:
    """添加 8 个可交易性相关特征。"""
    df = feat_df.copy()

    # 1. 涨停相关特征
    if "close" in df.columns and "open" in df.columns:
        df["limit_up_prob"] = (df["close"] / df["close"].shift(1) - 1).clip(0, 0.12)
        df["open_limit_up"] = (df["open"] / df["close"].shift(1) - 1 >= 0.095).astype(int)
        df["intraday_limit_up"] = (df["high"] / df["close"].shift(1) - 1 >= 0.095).astype(int)

    # 2. 流动性特征
    if "volume" in df.columns and "amount" in df.columns:
        df["price_stability"] = df["amount"] / (df["volume"] + 1e-8)
        df["volume_ratio_ma5"] = df["volume"] / (df["volume"].rolling(5).mean() + 1e-8)
        df["volume_ratio_ma20"] = df["volume"] / (df["volume"].rolling(20).mean() + 1e-8)

    # 3. 波动性特征
    if "high" in df.columns and "low" in df.columns and "close" in df.columns:
        df["intraday_vol"] = (df["high"] - df["low"]) / (df["close"] + 1e-8)
        df["gap_size"] = abs(df["open"] - df["close"].shift(1)) / (df["close"].shift(1) + 1e-8)

    return df


# =========================================================
# 分类标签生成：同日横截面等频分桶（稳健、无泄漏）
# =========================================================
def make_daily_rank_bins(
    y: np.ndarray,
    dates: np.ndarray,                  # 形如 ['2022-01-05', ...] 或 datetime64
    num_classes: int,
    *,
    min_per_class: int = 5,             # 每类至少多少个样本，否则该日整体置为 -1
) -> np.ndarray:
    """
    对于每个"交易日"，按 y 的排序进行等频分桶：
        - n = 当日可用样本数，若 n < num_classes * min_per_class -> 当日全部置为 -1（无效）
        - 否则按照秩 rank ∈ [0..n-1] 做 class = floor(rank * num_classes / n)
        - 返回 y_cls ∈ {0..C-1}，无效样本为 -1（整型）
    只依赖"当日横截面"的相对顺序，不会跨日泄漏；等频能缓解类不平衡。
    """
    assert len(y) == len(dates)
    C = int(num_classes)
    y_cls = np.full(len(y), -1, dtype=np.int64)

    dts = pd.to_datetime(dates).to_numpy()
    uniq = np.unique(dts)
    for d in uniq:
        idx = np.where(dts == d)[0]
        yi = y[idx]
        m = np.isfinite(yi)
        idx = idx[m]
        yi = yi[m]
        n = len(yi)
        if n < C * min_per_class:
            continue  # 当日样本太少，全部 -1
        order = np.argsort(yi)              # 升序
        ranks = np.empty(n, dtype=np.int64)
        ranks[order] = np.arange(n, dtype=np.int64)
        cls = (ranks * C) // n              # 0..C-1
        y_cls[idx] = cls
    return y_cls


# =========================================================
# 切窗日历
# =========================================================
def build_e2e_base_dates(
    meta: List[Tuple[str, str]],
    y: np.ndarray,
    windows_cfg: dict,
) -> np.ndarray:
    """
    与滚动实验一致的切窗用交易日序列：默认仅包含至少有一条有效 y 的日期
    （windows.only_valid_y_dates）。
    """
    md = pd.DataFrame(meta, columns=["symbol", "date"])
    md["date"] = pd.to_datetime(md["date"])
    all_u = np.unique(md["date"].values)
    only_valid = bool(windows_cfg.get("only_valid_y_dates", True))
    bd = np.unique(md.loc[~np.isnan(y), "date"].values) if only_valid else all_u
    return np.array(bd, dtype="datetime64[ns]")


# =========================================================
# 特征表构建（训练 / 预测共用）
# =========================================================
def build_feature_table(
    raw_df: pd.DataFrame,
    *,
    feature_groups: Dict,
    f_window: int,
    index_df: pd.DataFrame,
    horizon: int,
    winsor_cfg: Optional[Dict] = None,
    with_label: bool = True,
    progress: bool = True,
    pbar_position: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    构建特征表与价格表，训练/预测共用同一口径。

    - with_label=True（训练）：计算绝对收益标签 y、可交易性特征，并按需对 y 做横截面缩尾。
    - with_label=False（预测）：仅计算基础特征 + 可交易性特征，不生成标签、不缩尾。

    注：``make_target_open_to_h_close_absolute`` 只会把不合格样本的 y 置为 NaN，
    不删除行；价格表的列来自 ``compute_features``，故无论是否含标签，price_df 一致。
    """
    tqdm.write("[Stage] 计算特征...")
    feat_df = compute_features(
        raw_df, window=f_window, feature_groups=feature_groups, index_df=index_df,
        progress=progress, pbar_position=pbar_position,
    )
    feat_df.rename(columns={"code": "symbol"}, inplace=True)
    tqdm.write(f"[Features] 基础特征: {len(feat_df)} 行, {len(feat_df.columns)} 列")

    if with_label:
        tqdm.write("[Stage] 计算标签...")
        feat_df = make_target_open_to_h_close_absolute(
            feat_df, horizon=horizon, filter_t1_tradable=True, filter_t1_st=True, progress=False,
        )

    tqdm.write("[Stage] 增加可交易性特征...")
    feat_df = add_tradability_features(feat_df)
    tqdm.write(f"[Features] 增加可交易性特征后: {len(feat_df)} 行, {len(feat_df.columns)} 列")

    if with_label and winsor_cfg is not None and winsor_cfg.get("enable", True):
        feat_df = winsorize_by_day(
            feat_df, col="y",
            p_low=float(winsor_cfg.get("p_low", 0.01)), p_high=float(winsor_cfg.get("p_high", 0.99)),
            min_n=int(winsor_cfg.get("min_n", 100)), progress=progress, pbar_position=pbar_position,
        )
        tqdm.write("[Winsorize] 标签截尾处理完成")

    price_df = safe_build_price_df(feat_df)
    tqdm.write(f"[Price] 价格表: {len(price_df)} 行")

    return feat_df, price_df


# =========================================================
# 分类标签生成（含 T+1 涨停检测与序列对齐）
# =========================================================
def make_cls_labels(
    y: np.ndarray,
    meta: List[Tuple[str, str]],
    price_df: pd.DataFrame,
    *,
    num_classes: Optional[int],
    limit_up_cfg: Optional[Dict] = None,
) -> Optional[np.ndarray]:
    """
    生成同日横截面分类标签（用于涨停检测/排除）。

    - num_classes 为空或 < 2 时返回 None。
    - 启用 limit_up_detection 时，按 T+1 涨停对齐后使用
      ``make_daily_rank_bins_with_limit_up``；否则退回 ``make_daily_rank_bins``。
    返回与 meta/y 行序一致的 y_cls 数组（无效样本为 -1）。
    """
    if num_classes is None or int(num_classes) < 2:
        tqdm.write("[Label] 未设置 num_classes(>=2)，跳过分类标签生成")
        return None

    nc = int(num_classes)
    y_all = y.copy()
    dates_all = pd.DataFrame(meta, columns=["symbol", "date"])["date"].values

    limit_up_cfg = limit_up_cfg or {}
    y_cls_all: Optional[np.ndarray] = None

    if limit_up_cfg.get("enable", True):
        tqdm.write("[Label] 检测T+1涨停股票...")
        t1_limit_up_series = detect_t1_limit_up(
            price_df,
            limit_up_th=float(limit_up_cfg.get("limit_up_th", 0.098)),
            eps_bp=float(limit_up_cfg.get("eps_bp", 10.0)),
        )

        if t1_limit_up_series is not None and len(t1_limit_up_series) > 0:
            limit_up_count = t1_limit_up_series.sum()
            tqdm.write(f"[Label] 检测到{limit_up_count}只涨停股票")
            tqdm.write("[Label] 开始数据对齐...")

            meta_df = pd.DataFrame(meta, columns=["symbol", "date"])
            meta_df["date"] = pd.to_datetime(meta_df["date"]).dt.strftime("%Y-%m-%d")
            meta_df["meta_idx"] = range(len(meta_df))

            limit_up_df = t1_limit_up_series.reset_index()
            limit_up_df.columns = ["symbol", "date", "is_limit_up"]

            aligned_df = meta_df.merge(limit_up_df, on=["symbol", "date"], how="left")
            aligned_df["is_limit_up"] = aligned_df["is_limit_up"].fillna(False)
            aligned_df = aligned_df.sort_values("meta_idx")
            t1_limit_up_aligned = aligned_df["is_limit_up"].tolist()

            matched_count = len(aligned_df[aligned_df["is_limit_up"].notna()])
            limit_up_matched = aligned_df["is_limit_up"].sum()
            tqdm.write(
                f"[Label] 数据对齐完成: {matched_count}/{len(meta)} 样本匹配，{limit_up_matched}只涨停股票"
            )

            y_cls_all = make_daily_rank_bins_with_limit_up(
                y_all, dates_all, np.array(t1_limit_up_aligned),
                num_classes=nc, min_per_class=1,
            )
            tqdm.write("[Label] 使用带涨停检测的分类标签生成")
        else:
            tqdm.write("[Label] 涨停检测结果为空，使用原始分类标签生成")
            y_cls_all = make_daily_rank_bins(y_all, dates_all, num_classes=nc, min_per_class=1)
    else:
        tqdm.write("[Label] 跳过涨停检测，使用原始分类标签生成")
        y_cls_all = make_daily_rank_bins(y_all, dates_all, num_classes=nc, min_per_class=1)

    n_valid = int((y_cls_all >= 0).sum())
    tqdm.write(f"[Label] 构造分类标签：C={nc}, 有效样本={n_valid}/{len(y_cls_all)}")
    if n_valid > 0:
        class_counts = pd.Series(y_cls_all[y_cls_all >= 0]).value_counts().sort_index()
        tqdm.write(f"[Label] 真实类别分布: {dict(class_counts)}")

    return y_cls_all


# =========================================================
# 预测脚本：训练 / 验证窗口解析
# =========================================================
def resolve_predict_train_windows(
    base_dates: np.ndarray,
    predict_start_dt: pd.Timestamp,
    windows_cfg: dict,
) -> Tuple[int, int, int, int]:
    """
    预测前训练所用的「训练窗 + 验证窗」位置解析（与实验脚本的窗口语义一致）：
        - 验证窗结束日 = 预测开始日往前推 (embargo_days + 1) 个切窗交易日
        - 验证窗长 = val_days，训练窗紧邻验证窗之前，长 train_days
    返回 (train_start_pos, train_end_pos, val_start_pos, val_end_pos)。
    """
    train_days = int(windows_cfg["train_days"])
    val_days = int(windows_cfg["val_days"])
    embargo_days = int(windows_cfg.get("embargo_days", 5))

    predict_date_pos = int(np.searchsorted(base_dates, np.datetime64(pd.to_datetime(predict_start_dt))))
    if predict_date_pos >= len(base_dates):
        raise ValueError(f"预测开始日期 {pd.to_datetime(predict_start_dt)} 晚于所有可用日期")

    val_end_pos = max(0, predict_date_pos - embargo_days - 1)
    val_start_pos = max(0, val_end_pos - val_days + 1)
    train_end_pos = max(0, val_start_pos - 1)
    train_start_pos = max(0, train_end_pos - train_days + 1)
    return train_start_pos, train_end_pos, val_start_pos, val_end_pos
