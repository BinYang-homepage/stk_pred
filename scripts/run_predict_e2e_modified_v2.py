#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
端到端选股预测脚本 (Modified v2)
- 基于run_experiment_e2e.py的逻辑
- 使用端到端训练的模型进行预测
- 支持双重过滤（真实涨停+预测涨停）
- 使用绝对收益标签

修改说明 (相比run_predict_e2e_fixed.py):
1. 验证集长度与切窗日历与 run_experiment_e2e_modified_v2 一致（windows.val_days / only_valid_y_dates）
2. 早停与 train_by_day_e2e 与实验脚本一致
3. symbol 映射缺失时自动写回 sym2id.json（与实验脚本一致）
"""

from __future__ import annotations

import sys
from pathlib import Path

_scripts_dir = Path(__file__).resolve().parent
if str(_scripts_dir) not in sys.path:
    sys.path.insert(0, str(_scripts_dir))
import ensure_conda_env  # noqa: E402
ensure_conda_env.maybe_reexec_in_conda_env()

import argparse
import os
import json
import yaml
import glob
from datetime import datetime
import hashlib
from pathlib import Path
from typing import Optional, Dict, List, Tuple

# 设置项目路径
import setup_path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

# ==== 依赖 ====
from quantlab.utils.io import ensure_dir
from quantlab.utils.time import resolve_end_date
from quantlab.utils.misc import (
    set_global_seed,
    dump_config_used,
    safe_build_price_df,
    concat_daily_returns,
)
from quantlab.utils.scaling import StreamingStandardizer
from quantlab.data import baostock_loader as dl
from quantlab.data.baostock_loader import fetch_and_cache_symbol, fetch_index_series
from quantlab.data.universe import list_universe_mainboard, drop_st_rows_by_daily_is_st

from quantlab.features.engine import compute_features
from quantlab.labels.targets import make_target_open_to_h_close_absolute, winsorize_by_day, detect_t1_limit_up, make_daily_rank_bins_with_limit_up
from quantlab.preprocess.sequences import build_sequences

from quantlab.models.transformer_ts import TSTransformer
from quantlab.training.infer import predict_in_batches

# 训练函数与 symbol 映射仍来自实验脚本（含 portfolio_loss 等训练逻辑）
from run_experiment_e2e_modified_v2 import (
    train_by_day_e2e,
    e2e_resolve_symbol_ids,
)
# 特征/标签/窗口等共享流水线（训练/预测单一事实来源）
from quantlab.pipeline.e2e import (
    BASE_23,
    EXTRAS,
    TRADABILITY_FEATURES,
    select_seq_cols,
    add_tradability_features,
    make_daily_rank_bins,
    build_e2e_base_dates,
    build_feature_table,
    make_cls_labels,
    resolve_predict_train_windows,
)


# =========================================================
# 特征构建函数（与run_experiment_e2e.py完全一致，但跳过标签）
# =========================================================
def build_features_for_predict(
    raw_df: pd.DataFrame,
    *,
    feature_groups: Dict,
    f_window: int,
    index_df: pd.DataFrame,
    winsor_cfg: Dict,
    progress: bool = True,
    pbar_position: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    预测阶段特征构建：与训练共用 ``build_feature_table``，但 with_label=False
    （不生成标签、不缩尾）。horizon 在无标签时未使用，传 0 占位。
    """
    return build_feature_table(
        raw_df,
        feature_groups=feature_groups,
        f_window=f_window,
        index_df=index_df,
        horizon=0,
        winsor_cfg=winsor_cfg,
        with_label=False,
        progress=progress,
        pbar_position=pbar_position,
    )


def _next_trade_date_from_calendar(
    d: pd.Timestamp,
    all_dates: pd.DatetimeIndex,
    date_to_idx: Dict[pd.Timestamp, int],
    n: int = 1,
) -> Optional[pd.Timestamp]:
    """与 ``topk_t1.tplus1_topk_backtest_holdH`` 中 ``next_trade_date`` 一致。"""
    d = pd.Timestamp(d).normalize()
    i = date_to_idx.get(d)
    if i is None:
        i = int(all_dates.searchsorted(d, side="right"))
    j = i + int(n)
    return pd.Timestamp(all_dates[j]).normalize() if 0 <= j < len(all_dates) else None


def _non_st_symbols_strict_on_day(price_df: pd.DataFrame, day: pd.Timestamp) -> Optional[set]:
    """
    某日截面上「明确非 ST」代码：仅 ``isST==0``（TuShare 含 1=ST、2=退市整理期；不能用 ``!=1``）。
    若该日无价格截面或无 isST 列，返回 None（调用方跳过该层过滤并打日志）。
    """
    day = pd.Timestamp(day).normalize()
    dtcol = pd.to_datetime(price_df["date"], errors="coerce").dt.normalize()
    sub = price_df[dtcol == day]
    if sub.empty or "isST" not in sub.columns:
        return None
    st = pd.to_numeric(sub["isST"], errors="coerce")
    ok = st.eq(0) & st.notna()
    return set(sub.loc[ok, "symbol"].astype(str))


# =========================================================
# 预测序列构建函数（完全符合run_experiment_e2e.py的要求）
# =========================================================
def build_sequences_for_predict(
    df: pd.DataFrame,
    *,
    seq_cols: List[str],
    seq_len: int,
    predict_start: str,
    predict_end: str,
    min_valid_ratio: float = 0.75,
    progress: bool = True,
    pbar_position: int = 0,
    update_every: int = 2000,
) -> Tuple[np.ndarray, List[Tuple[str, str]]]:
    """
    为预测构建序列，不需要y列，但完全符合run_experiment_e2e.py的缺失值处理逻辑
    使用全局数据构建序列，然后过滤出预测日期范围内的序列
    """
    predict_start_dt = pd.to_datetime(predict_start)
    predict_end_dt = pd.to_datetime(predict_end)
    
    # 使用全局数据构建序列（与run_experiment_e2e.py保持一致）
    df_filtered = df.copy()
    
    # 调试信息
    tqdm.write(f"[Debug] 预测日期范围: {predict_start_dt.date()} ~ {predict_end_dt.date()}")
    tqdm.write(f"[Debug] 数据范围: {df_filtered['date'].min().date()} ~ {df_filtered['date'].max().date()}")
    tqdm.write(f"[Debug] 股票数: {df_filtered['symbol'].nunique()}")
    
    if len(df_filtered) == 0:
        return np.array([]), []
    
    # 基础列检查
    must_cols = {"date", "symbol"}
    if not must_cols.issubset(df_filtered.columns):
        missing = sorted(list(must_cols - set(df_filtered.columns)))
        raise ValueError(f"df 缺少必要列: {missing}")
    
    # 特征列检查
    missing_feat = [c for c in seq_cols if c not in df_filtered.columns]
    if missing_feat:
        raise ValueError(f"df 缺少特征列: {missing_feat}")
    
    # 分组准备
    df_filtered = df_filtered.copy()
    df_filtered["date"] = pd.to_datetime(df_filtered["date"])
    # 防御：确保特征列为数值
    df_filtered[seq_cols] = df_filtered[seq_cols].apply(pd.to_numeric, errors="coerce")
    
    gb = df_filtered.groupby("symbol", sort=False)
    
    # 预估总窗口数
    sizes = gb.size().to_dict()
    total_windows = int(sum(max(n - seq_len + 1, 0) for n in sizes.values()))
    
    tqdm.write(f"[Debug] 预估总窗口数: {total_windows}")
    tqdm.write(f"[Debug] 开始构建序列，请耐心等待...")
    
    pbar = tqdm(
        total=total_windows,
        desc="构建预测序列",
        unit="窗口",
        position=pbar_position,
        leave=True,  # 保留进度条，方便查看进度
        dynamic_ncols=True,
        mininterval=0.5,  # 减少更新间隔
        smoothing=0.1,
        disable=not progress,
    )
    
    X, meta = [], []
    upd_bucket = 0  # 聚合更新量，降低 tqdm 刷新频率
    processed_symbols = 0
    total_symbols = len(gb)
    
    # 只在开始时输出一次，不再重复输出
    tqdm.write(f"[Debug] 开始处理 {total_symbols} 只股票...")
    
    for sym, g in gb:
        processed_symbols += 1
        if processed_symbols % 500 == 0:  # 减少输出频率，每500只股票输出一次
            tqdm.write(f"[Debug] 已处理 {processed_symbols}/{total_symbols} 只股票 ({processed_symbols/total_symbols*100:.1f}%)")
        g = g.sort_values("date").reset_index(drop=True)
        
        # 取矩阵
        mat = g[seq_cols].to_numpy(dtype=float, copy=True)  # [T, F]
        dates = g["date"].to_numpy()
        
        start = seq_len - 1
        if start >= len(g):
            continue
        
        for i in range(start, len(g)):
            # 检查序列结束日期是否在预测日期范围内
            seq_end_date = pd.to_datetime(dates[i])
            seq_end_date_only = seq_end_date.date()
            predict_start_date_only = predict_start_dt.date()
            predict_end_date_only = predict_end_dt.date()
            
            if predict_start_dt is not None and predict_end_dt is not None:
                if seq_end_date_only < predict_start_date_only or seq_end_date_only > predict_end_date_only:
                    upd_bucket += 1
                    if upd_bucket >= update_every:
                        pbar.update(upd_bucket); upd_bucket = 0
                    continue
            
            # 当前窗口视图（避免额外拷贝）
            seq = mat[i - seq_len + 1 : i + 1]  # [L, F]
            
            # 计算一次掩码：finite==True，其余(含±inf和NaN)均为缺失
            mask = np.isfinite(seq)
            
            # 若某列全缺失 → 跳过
            if (mask.sum(axis=0) == 0).any():
                upd_bucket += 1
                if upd_bucket >= update_every:
                    pbar.update(upd_bucket); upd_bucket = 0
                continue
            
            # 有效比例过滤（按元素计）
            if mask.mean() < min_valid_ratio:
                upd_bucket += 1
                if upd_bucket >= update_every:
                    pbar.update(upd_bucket); upd_bucket = 0
                continue
            
            # 将非有限值置 NaN 以便用 NaN 中位数填补
            seq_filled = seq.copy()
            seq_filled[~mask] = np.nan
            
            # 列中位数（忽略 NaN），依然为 NaN 的列置 0
            med = np.nanmedian(seq_filled, axis=0)
            med[~np.isfinite(med)] = 0.0
            
            # 填补
            nan_pos = np.isnan(seq_filled)
            if nan_pos.any():
                seq_filled[nan_pos] = med[np.where(nan_pos)[1]]
            
            X.append(seq_filled.astype(np.float32, copy=False))
            # 统一更干净的日期格式；主脚本里会再 pd.to_datetime
            meta.append((sym, pd.Timestamp(dates[i]).strftime("%Y-%m-%d")))
            
            upd_bucket += 1
            if upd_bucket >= update_every:
                pbar.update(upd_bucket); upd_bucket = 0
    
    if upd_bucket > 0:
        pbar.update(upd_bucket)
    pbar.close()
    
    if len(X) == 0:
        return np.empty((0, seq_len, len(seq_cols)), dtype=np.float32), []
    
    # 序列已经在构建时进行了日期过滤，直接使用
    X_filtered = X
    meta_filtered = meta
    
    # 调试：输出日期范围信息
    predict_start_dt_parsed = pd.to_datetime(predict_start_dt)
    predict_end_dt_parsed = pd.to_datetime(predict_end_dt)
    
    # 统计所有序列的日期分布
    all_dates = [pd.to_datetime(date_str) for _, date_str in meta]
    min_date = min(all_dates) if all_dates else None
    max_date = max(all_dates) if all_dates else None
    
    tqdm.write(f"[Debug] 构建的序列总数: {len(X)}")
    tqdm.write(f"[Debug] 预测日期范围内的序列数: {len(X_filtered)}")
    tqdm.write(f"[Debug] 过滤比例: {len(X_filtered)/len(X)*100:.1f}%" if len(X) > 0 else "[Debug] 过滤比例: 0%")
    
    # 检查构建的序列样本
    if len(X) > 0:
        tqdm.write(f"[Debug] 检查前10个构建的序列:")
        for i in range(min(10, len(meta))):
            symbol, date_str = meta[i]
            date_dt = pd.to_datetime(date_str)
            in_range = predict_start_dt <= date_dt <= predict_end_dt
            tqdm.write(f"[Debug]   {i+1}. {symbol} @ {date_str} (在预测范围内: {in_range})")
        
        # 检查序列日期范围
        all_dates = [pd.to_datetime(date_str) for _, date_str in meta]
        min_date = min(all_dates) if all_dates else None
        max_date = max(all_dates) if all_dates else None
        tqdm.write(f"[Debug] 所有序列的日期范围: {min_date.date() if min_date else 'None'} ~ {max_date.date() if max_date else 'None'}")
        tqdm.write(f"[Debug] 预测日期范围: {predict_start_dt.date()} ~ {predict_end_dt.date()}")
    
    # Debug: 输出预测序列的详细信息
    if len(X_filtered) > 0:
        # 转换为numpy数组进行统计
        X_array = np.stack(X_filtered)
        tqdm.write(f"[Debug] 预测序列特征统计:")
        tqdm.write(f"[Debug]   - 特征均值: {X_array.mean(axis=(0,1))[:5]}")  # 前5个特征的均值
        tqdm.write(f"[Debug]   - 特征标准差: {X_array.std(axis=(0,1))[:5]}")  # 前5个特征的标准差
        tqdm.write(f"[Debug]   - 特征范围: min={X_array.min():.6f}, max={X_array.max():.6f}")
        
        # 输出前几个序列的元数据
        tqdm.write(f"[Debug] 前5个预测序列的元数据:")
        for i in range(min(5, len(meta_filtered))):
            symbol, date_str = meta_filtered[i]
            tqdm.write(f"[Debug]   {i+1}. {symbol} @ {date_str}")
        
        # 输出每日序列数量分布
        daily_counts = {}
        for symbol, date_str in meta_filtered:
            daily_counts[date_str] = daily_counts.get(date_str, 0) + 1
        tqdm.write(f"[Debug] 每日序列数量分布: {dict(sorted(daily_counts.items()))}")
        
        # 详细特征对比：保存前几个序列的特征值用于对比
        tqdm.write(f"[Debug] 详细特征对比 - 前3个序列的特征值:")
        for i in range(min(3, len(X_array))):
            symbol, date_str = meta_filtered[i]
            features = X_array[i]  # [seq_len, n_features]
            tqdm.write(f"[Debug]   {i+1}. {symbol} @ {date_str}:")
            tqdm.write(f"[Debug]     - 序列形状: {features.shape}")
            tqdm.write(f"[Debug]     - 前5个特征的最后一天值: {features[-1, :5]}")
            tqdm.write(f"[Debug]     - 前5个特征的均值: {features[:, :5].mean(axis=0)}")
            tqdm.write(f"[Debug]     - 前5个特征的标准差: {features[:, :5].std(axis=0)}")
            tqdm.write(f"[Debug]     - 序列中是否有NaN: {np.isnan(features).any()}")
            tqdm.write(f"[Debug]     - 序列中是否有Inf: {np.isinf(features).any()}")
    
    if len(X_filtered) == 0:
        tqdm.write(f"[Debug] 序列构建完成，但没有找到预测日期范围内的序列")
        return np.empty((0, seq_len, len(seq_cols)), dtype=np.float32), []
    
    # 简化输出，避免重复信息
    tqdm.write(f"[Debug] 最终序列数: {len(X_filtered)}")
    
    return np.stack(X_filtered).astype(np.float32, copy=False), meta_filtered

# =========================================================
# 标准化器函数
# =========================================================
def save_scaler(stdzr, path_npz: str, *, seq_cols, seq_len: int):
    """保存标准化器"""
    seq_cols_json = json.dumps(list(seq_cols), ensure_ascii=False).encode("utf-8")
    # 使用非压缩格式，速度更快；seq_cols 用 JSON 字节避免依赖 pickle
    np.savez(
        path_npz,
        mean=stdzr.mean_.astype(np.float32),
        std=stdzr.std_.astype(np.float32),
        eps=np.array([stdzr.eps], dtype=np.float32),
        seq_cols_json=np.frombuffer(seq_cols_json, dtype=np.uint8),
        seq_len=np.array([seq_len], dtype=np.int32),
    )


def load_scaler(path_npz: str):
    """加载标准化器（优先无 pickle；兼容旧版 scaler.npz）"""

    def _from_npz(z) -> Tuple[StreamingStandardizer, Dict]:
        stdzr = StreamingStandardizer(eps=float(z["eps"][0]))
        stdzr.mean_ = z["mean"].astype(np.float64)
        stdzr.std_ = z["std"].astype(np.float64)
        if "seq_cols_json" in z.files and z["seq_cols_json"].size > 0:
            seq_cols = json.loads(z["seq_cols_json"].tobytes().decode("utf-8"))
        elif "seq_cols" in z.files:
            seq_cols = list(z["seq_cols"].tolist())
        else:
            raise KeyError("scaler.npz 缺少 seq_cols_json 或 seq_cols")
        meta = {
            "seq_cols": seq_cols,
            "seq_len": int(z["seq_len"][0]),
        }
        return stdzr, meta

    try:
        with np.load(path_npz, allow_pickle=False) as z:
            return _from_npz(z)
    except Exception:
        with np.load(path_npz, allow_pickle=True) as z:
            return _from_npz(z)


def _load_torch_state_dict(path: str):
    """加载 state_dict；新版本 PyTorch 使用 weights_only 降低反序列化风险。"""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _resolve_predict_end_date(predict_cfg: dict, market_end_date: str) -> str:
    """
    预测区间结束日：与 market.end_date 经 resolve_end_date 后的值联动。
    - null / 省略 / 空字符串 → 使用 market_end_date
    - 字符串别名 market_end, follow_market, use_market, same_as_market → 同上
    - 否则按日期解析为 YYYY-MM-DD
    """
    raw = predict_cfg.get("end_date")
    if raw is None:
        return pd.to_datetime(market_end_date).strftime("%Y-%m-%d")
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return pd.to_datetime(market_end_date).strftime("%Y-%m-%d")
        alias = s.lower().replace("-", "_")
        if alias in {"market_end", "follow_market", "use_market", "same_as_market"}:
            return pd.to_datetime(market_end_date).strftime("%Y-%m-%d")
    return pd.to_datetime(raw).strftime("%Y-%m-%d")


# =========================================================
# 主预测函数
# =========================================================
def run_predict_e2e(
    cfg_path: str,
    model_dir: Optional[str] = None,
    force_train: bool = False,
    *,
    predict_only: bool = False,
):
    """端到端预测主函数"""
    
    # 1) 加载配置
    with open(cfg_path, "r", encoding="utf-8") as f:
        C = yaml.safe_load(f)
    
    # 设置随机种子
    set_global_seed(C.get("seed", 2025))
    tqdm.write(f"[Seed] 使用种子: {C.get('seed', 2025)}")
    
    # 记录最佳模型（Portfolio Val最小的模型）
    best_portfolio_val = float('inf')  # 初始化为无穷大
    best_model = None
    
    # 路径配置
    data_dir = C["paths"]["data_dir"]
    # 使用独立的E2E结果目录
    base_results_dir = C["paths"]["results_dir"]
    results_dir = base_results_dir.replace("results", "results_e2e")
    
    # 使用独立的E2E模型目录
    if model_dir is None:
        base_model_dir = C["paths"]["model_dir"]
        model_dir = base_model_dir.replace("production_model", "production_model_e2e")
    tqdm.write(f"[Model] 使用E2E模型目录: {model_dir}")
    tqdm.write(f"[Results] 使用E2E结果目录: {results_dir}")
    
    # 数据源配置
    data_source_cfg = C.get("data_source", "tushare")
    if isinstance(data_source_cfg, dict):
        ds_name = str(
            data_source_cfg.get("name") or data_source_cfg.get("source") or data_source_cfg.get("type") or "tushare"
        ).lower()
        ts_token = data_source_cfg.get("tushare_token") or data_source_cfg.get("token") or C.get("tushare_token")
    else:
        ds_name = str(data_source_cfg or "tushare").lower()
        ts_token = C.get("tushare_token")
    
    # 配置下载器
    dl.configure(data_source=ds_name, tushare_token=ts_token)
    
    # 市场配置
    market_cfg = C["market"]
    start_date = market_cfg["start_date"]
    end_date = resolve_end_date(start_date, market_cfg["end_date"], data_source_cfg)
    index_code = market_cfg["index_code"]
    drop_st = market_cfg.get("drop_st", True)
    universe_max = market_cfg.get("universe_max", None)
    
    # 特征配置
    feature_groups = C["features"].get("groups", {})
    seq_len = C["features"]["seq_len"]
    
    # 标签配置
    horizon = C["labels"]["horizon"]
    num_classes = C["model"].get("num_classes", None)
    task = str(C["model"].get("task", "regression")).lower()
    winsor_cfg = C["labels"]["winsor"]
    limit_up_cfg = C["labels"]["limit_up_detection"]
    
    # 训练配置
    train_cfg = C["train"]
    embargo_days = C["windows"].get("embargo_days", 5)
    
    # 预测配置
    predict_cfg = C["predict"]
    top_k = predict_cfg["top_k"]
    force_train_cli = bool(force_train)
    if predict_only:
        force_train_effective = False
        tqdm.write("[Mode] --predict-only：不强制重训（覆盖 predict.force_train）")
    else:
        force_train_effective = force_train_cli or bool(predict_cfg.get("force_train", False))
    
    # 模型路径
    model_path = os.path.join(model_dir, "model.pth")
    scaler_path = os.path.join(model_dir, "scaler.npz")
    meta_path = os.path.join(model_dir, "train_meta.json")
    
    # 检查模型状态 - 简单粗暴：有模型就用，没有就训练
    model_exists = all(os.path.exists(p) for p in [model_path, scaler_path, meta_path])
    if predict_only and not model_exists:
        raise RuntimeError(
            f"--predict-only 需要已存在模型文件: {model_path}, {scaler_path}, {meta_path}"
        )
    
    if model_exists and not force_train_effective:
        tqdm.write("[Mode] 发现模型，直接进行预测")
        goto_prediction = True
    else:
        tqdm.write("[Mode] 需要训练模型")
        goto_prediction = False
    
    if force_train_effective:
        src = "CLI --force-train" if force_train_cli else "predict.force_train（配置）"
        tqdm.write(f"[Mode] 强制重新训练（{src}）")
        goto_prediction = False
    
    # ===== 训练分支 =====
    if not goto_prediction:
        # 使用与run_experiment_e2e.py相同的全局数据范围
        start_date = C["market"]["start_date"]
        end_date_cfg = C["market"].get("end_date")
        
        # 统一收尾 end_date（与run_experiment_e2e.py完全一致）
        end_date = resolve_end_date(
            start_date=start_date, end_date_cfg=end_date_cfg, data_source_cfg=data_source_cfg
        )
        if pd.to_datetime(end_date) < pd.to_datetime(start_date):
            end_date = start_date
        tqdm.write(f"[Stage] 数据区间: {start_date} ~ {end_date}  (data_source={ds_name})")
        
        # 计算训练阶段的数据日期范围（缓冲含 train+val+embargo，与实验切窗需求一致）
        predict_start_date = pd.to_datetime(predict_cfg["start_date"])
        win = C["windows"]
        train_buf = int(win["train_days"])
        val_buf = int(win["val_days"])
        embargo_buf = int(win["embargo_days"])
        
        # 先获取指数数据来提取交易日信息（使用全局数据范围）
        tqdm.write("[Stage] 获取指数数据（用于提取交易日）...")
        index_df = fetch_index_series(index_code, start_date, end_date, data_dir)
        
        # 从指数数据中提取交易日
        trading_days = sorted(index_df["date"].unique())
        tqdm.write(f"[Data] 从指数数据提取交易日数: {len(trading_days)} 天")
        
        # 找到预测开始日期对应的交易日索引
        predict_start_idx = None 
        for i, date in enumerate(trading_days):
            if pd.to_datetime(date) >= predict_start_date:
                predict_start_idx = i
                break
        
        if predict_start_idx is None:
            raise RuntimeError(f"无法找到预测开始日期 {predict_start_date.date()} 对应的交易日")
        
        # 计算精确的训练数据开始日期（基于交易日）
        # 数据终止日期 = 预测开始日期往前推1个交易日（确保训练数据不包含预测日期）
        data_end_idx = max(0, predict_start_idx - 1)
        # 数据开始日期：覆盖 train+val+embargo 窗口 + 序列长度 + 冗余
        data_start_idx = max(0, data_end_idx - (train_buf + val_buf + embargo_buf + seq_len + 100))
        
        actual_data_start_date = pd.to_datetime(trading_days[data_start_idx])
        actual_data_end_date = pd.to_datetime(trading_days[data_end_idx])
        
        tqdm.write(f"[Data] 训练数据范围: {actual_data_start_date.date()} ~ {actual_data_end_date.date()}")
        tqdm.write(f"[Data] 实际交易日数: {data_end_idx - data_start_idx + 1} 天")
        
        # 加载股票池（使用全局数据范围，确保包含预测日期）
        tqdm.write("[Stage] 拉取股票池（全局数据范围）")
        symbols = list_universe_mainboard(
            universe_max, start_date, data_dir, end_date=end_date,
            data_source=ds_name, tushare_token=ts_token
        )
        tqdm.write(f"[Universe] 原始股票池: {len(symbols)} codes")
        if drop_st:
            tqdm.write(
                "[Stage] market.drop_st=true：合并日线后按 isST 剔除 ST 日（与实验脚本一致）"
            )
        else:
            tqdm.write("[Stage] market.drop_st=false：保留 *ST 日行情")
        
        # 下载/缓存个股（跨代码进度条）
        tqdm.write("[Stage] 获取价格数据（全局数据）...")
        frames = []
        for code in tqdm(symbols, desc="Fetch symbols", unit="stk", dynamic_ncols=True, mininterval=0.2, leave=True):
            df = fetch_and_cache_symbol(code, start_date, end_date, data_dir, force_refresh=False)
            if df is None or df.empty:
                continue
            df = df[df["date"] >= pd.to_datetime(start_date)].copy()
            frames.append(df)
        if not frames:
            raise RuntimeError("下载失败：未获得任何个股数据")
        raw_df = pd.concat(frames, ignore_index=True).sort_values(["code", "date"]).reset_index(drop=True)
        if drop_st:
            raw_df, n_st_rows = drop_st_rows_by_daily_is_st(raw_df)
            if n_st_rows:
                tqdm.write(f"[ST] 按日剔除 isST=1 行: {n_st_rows}，剩余 {len(raw_df)} 行")
            elif "isST" not in raw_df.columns:
                tqdm.write("[ST][Warning] 无 isST 列，无法按日剔除 ST 日")
        tqdm.write(f"[Data] 价格数据: {len(raw_df)} 行")
        
        # 指数数据已经在上面获取过了，这里不需要重复获取
        
        # 构建特征 & 标签 & 价格表（与实验脚本共用同一口径）
        tqdm.write("[Stage] 计算特征 & 标签...")
        feat_df, price_df = build_feature_table(
            raw_df,
            feature_groups=feature_groups,
            f_window=C["features"]["window"],
            index_df=index_df,
            horizon=horizon,
            winsor_cfg=winsor_cfg,
            with_label=True,
            progress=True,
            pbar_position=0,
        )

        # 选择训练特征列（与实验脚本同一顺序/口径）
        tqdm.write("[Stage] 选择训练特征列...")
        seq_cols = select_seq_cols(feat_df)
        tqdm.write(f"[Features] 选择的训练特征列数: {len(seq_cols)}")
        tqdm.write(f"[Features] 训练特征列: {seq_cols[:5]}...")  # 显示前5个特征列
        
        # 构建序列样本
        tqdm.write("[Stage] 构建序列样本")
        dfH = feat_df[["date","symbol"] + seq_cols + ["y"]].copy()
        X, y, meta = build_sequences(
            dfH, seq_cols, seq_len=seq_len, min_valid_ratio=0.75, progress=True, pbar_position=0, update_every=2000
        )
        if len(meta) == 0:
            raise RuntimeError("无可用序列样本，请检查数据/参数。")
        tqdm.write(f"[Sequences] 样本特征维度: {X.shape}")
        
        # 生成分类标签（与实验脚本共用逻辑：num_classes>=2 才构造）
        limit_up_cfg = C.get("labels", {}).get("limit_up_detection", {})
        y_cls_all = make_cls_labels(
            y, meta, price_df, num_classes=num_classes, limit_up_cfg=limit_up_cfg
        )

        # 从已生成的序列样本中提取训练窗口样本（与 run_experiment_e2e_modified_v2 同一套 base_dates / 窗口公式）
        start_predict_dt = pd.to_datetime(predict_cfg["start_date"])
        train_days = int(C["windows"]["train_days"])
        val_days = int(C["windows"]["val_days"])
        embargo_days = int(C["windows"].get("embargo_days", 5))

        meta_df = pd.DataFrame({
            "idx": list(range(len(meta))),
            "symbol": [m[0] for m in meta],
            "date": pd.to_datetime([m[1] for m in meta]),
        })

        base_dates = build_e2e_base_dates(meta, y, C["windows"])
        tqdm.write(
            f"[Windows] 切窗日历 only_valid_y_dates={bool(C['windows'].get('only_valid_y_dates', True))}, "
            f"base_dates={len(base_dates)} 个交易日"
        )

        use_symbol = bool(C.get("symbols", {}).get("use", False))
        sym2id = None
        sid_all = None
        vocab_size = None
        if use_symbol:
            sym2id, sid_all = e2e_resolve_symbol_ids(meta_df, C, data_dir)
            assert sym2id is not None and sid_all is not None
            vocab_size = max(sym2id.values()) + 1
            tqdm.write(f"[Symbol] 词汇表大小: {vocab_size}")

        _groups_raw = meta_df.groupby("date").indices
        groups = {np.datetime64(k, 'ns'): v for k, v in _groups_raw.items()}

        train_start_pos, train_end_pos, val_start_pos, val_end_pos = resolve_predict_train_windows(
            base_dates, start_predict_dt, C["windows"]
        )

        train_start_date = pd.to_datetime(base_dates[train_start_pos])
        train_end_date = pd.to_datetime(base_dates[train_end_pos])
        val_start_date = pd.to_datetime(base_dates[val_start_pos])
        val_end_date = pd.to_datetime(base_dates[val_end_pos])

        tqdm.write(f"[Training] 训练样本范围: {train_start_date.date()} ~ {train_end_date.date()} ({train_days}个交易日)")
        tqdm.write(f"[Validation] 验证样本范围: {val_start_date.date()} ~ {val_end_date.date()} ({val_days}个交易日)")

        tqdm.write("[Stage] 提取训练样本...")
        tqdm.write(f"[Debug] base_dates 长度: {len(base_dates)}")
        tqdm.write(f"[Debug] train_start_pos: {train_start_pos}, train_end_pos: {train_end_pos}")
        tqdm.write(f"[Debug] 训练日期范围: {base_dates[train_start_pos]} ~ {base_dates[train_end_pos]}")

        idx_tr = np.concatenate([groups[d] for d in base_dates[train_start_pos:train_end_pos+1]], axis=0)
        X_tr, y_tr = X[idx_tr], y[idx_tr]

        tqdm.write(f"[Debug] 训练样本索引数量: {len(idx_tr)}")
        tqdm.write(f"[Debug] 训练样本特征形状: {X_tr.shape}")
        tqdm.write(f"[Debug] 训练样本标签形状: {y_tr.shape}")

        m1 = ~np.isnan(y_tr)
        X_tr, y_tr = X_tr[m1], y_tr[m1]
        meta_tr = [meta[i] for i in idx_tr[m1]]

        if len(X_tr) == 0:
            raise ValueError(f"没有找到有效的训练数据，训练样本范围: {train_start_date.date()} ~ {train_end_date.date()}")

        tqdm.write(f"[Training] 有效训练样本数: {len(X_tr)}")

        tqdm.write(f"[Debug] X_tr.shape: {X_tr.shape}")
        tqdm.write(f"[Debug] len(seq_cols): {len(seq_cols)}")
        assert X_tr.shape[-1] == len(seq_cols), f"特征维度不匹配: {X_tr.shape[-1]} != {len(seq_cols)}"

        y_tr_cls = None
        if y_cls_all is not None:
            y_tr_cls = y_cls_all[idx_tr][m1]

        tqdm.write(f"[Training] 训练样本数: {len(X_tr)}")
        train_dates_for_idx = [m[1] for m in meta_tr]
        tqdm.write(f"[Training] 实际训练样本日期范围: {min(train_dates_for_idx)} ~ {max(train_dates_for_idx)}")
        tqdm.write(f"[Training] 训练样本覆盖天数: {len(set(train_dates_for_idx))} 天")

        tqdm.write("[Stage] 提取验证样本...")
        tqdm.write(f"[Debug] val_start_pos: {val_start_pos}, val_end_pos: {val_end_pos}")
        tqdm.write(f"[Debug] 验证日期范围: {base_dates[val_start_pos]} ~ {base_dates[val_end_pos]}")

        idx_va = np.concatenate([groups[d] for d in base_dates[val_start_pos:val_end_pos+1]], axis=0)
        X_va, y_va = X[idx_va], y[idx_va]

        tqdm.write(f"[Debug] 验证样本索引数量: {len(idx_va)}")
        tqdm.write(f"[Debug] 验证样本特征形状: {X_va.shape}")
        tqdm.write(f"[Debug] 验证样本标签形状: {y_va.shape}")

        m2 = ~np.isnan(y_va)
        X_va, y_va = X_va[m2], y_va[m2]
        meta_va = [meta[i] for i in idx_va[m2]]

        if len(X_va) == 0:
            raise ValueError(f"没有找到有效的验证数据，验证样本范围: {val_start_date.date()} ~ {val_end_date.date()}")

        tqdm.write(f"[Validation] 有效验证样本数: {len(X_va)}")

        y_va_cls = None
        if y_cls_all is not None:
            y_va_cls = y_cls_all[idx_va][m2]

        val_dates_for_idx = [m[1] for m in meta_va]
        tqdm.write(f"[Validation] 实际验证样本日期范围: {min(val_dates_for_idx)} ~ {max(val_dates_for_idx)}")
        tqdm.write(f"[Validation] 验证样本覆盖天数: {len(set(val_dates_for_idx))} 天")

        if use_symbol and sid_all is not None:
            sid_tr = sid_all[idx_tr][m1]
            sid_va = sid_all[idx_va][m2]
        else:
            sid_tr = None
            sid_va = None

        # 数据标准化
        tqdm.write("[Stage] 数据标准化...")
        stdzr = StreamingStandardizer()
        stdzr.fit_windows(X_tr, chunk_rows=250_000)
        X_tr_s = stdzr.transform_windows(X_tr, chunk_rows=250_000)
        X_va_s = stdzr.transform_windows(X_va, chunk_rows=250_000)

        # 训练模型（与实验脚本一致：建模型前重置 torch 种子）
        tqdm.write("[Stage] 开始训练模型...")
        torch.manual_seed(C.get("seed", 2025))

        model_cfg = dict(C["model"])

        model = TSTransformer(
            n_features=X_tr.shape[-1],
            d_model=model_cfg["d_model"],
            nhead=model_cfg["nhead"],
            num_layers=model_cfg["num_layers"],
            dim_feedforward=model_cfg["dim_feedforward"],
            dropout=model_cfg["dropout"],
            feature_se=bool(model_cfg.get("feature_se", True)),
            use_symbol=use_symbol,
            symbol_vocab_size=(vocab_size if use_symbol else None),
            task=task,
            num_classes=(num_classes if task in {"multiclass","multi"} else None),
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tqdm.write(f"[Device] 使用设备: {device}")
        if torch.cuda.is_available():
            tqdm.write(f"[Device] GPU: {torch.cuda.get_device_name()}")
            tqdm.write(f"[Device] GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB")
        tqdm.write(f"[Device] PyTorch版本: {torch.__version__}")

        if use_symbol and sid_tr is not None:
            tqdm.write(f"[Symbol] 已构造训练/验证 symbol_ids（与全样本映射一致）")
        else:
            tqdm.write("[Symbol] 未启用 symbol embedding，跳过 symbol_ids")
        
        # 训练（与run_experiment_e2e_modified_v2.py完全一致的调用方式）
        pair_cfg = dict(C.get("pairwise", {}))
        
        # 调试信息：检查验证集数据
        tqdm.write(f"[Debug] 验证集数据检查:")
        tqdm.write(f"[Debug] X_va_s.shape: {X_va_s.shape}")
        tqdm.write(f"[Debug] y_va.shape: {y_va.shape}")
        tqdm.write(f"[Debug] len(meta_va): {len(meta_va)}")
        tqdm.write(f"[Debug] y_va_cls: {y_va_cls is not None}")
        tqdm.write(f"[Debug] train_cfg: {train_cfg}")
        tqdm.write(f"[Debug] patience: {train_cfg.get('patience', 'None')}")
        
        model, best_val_portfolio, valid_negative_portfolio = train_by_day_e2e(
            model=model,
            X_tr=X_tr_s,  # 使用标准化后的数据
            y_tr=y_tr,  # 使用正确对齐的标签
            X_va=X_va_s,  # 使用验证集
            y_va=y_va,  # 使用验证集标签
            meta_tr=meta_tr,
            meta_va=meta_va,
            train_cfg=train_cfg,
            pair_cfg=pair_cfg,      # 使用副本
            model_cfg=model_cfg,    # 使用副本（已在上面创建）
            device=str(device),     # 使用检测到的设备
            symbol_ids_tr=(sid_tr if use_symbol else None),  # 添加 symbol_ids_tr
            symbol_ids_va=(sid_va if use_symbol else None),  # 添加 symbol_ids_va
            y_tr_cls=y_tr_cls,
            y_va_cls=y_va_cls,
        )
        
        # 保存模型（train_by_day_e2e内部已处理早停，模型已是最佳状态）
        tqdm.write("[Stage] 保存模型...")
        ensure_dir(model_dir)
        torch.save(model.state_dict(), model_path)
        
        # 保存标准化器
        tqdm.write("[Stage] 保存标准化器...")
        tqdm.write(f"[Debug] 标准化器参数大小: mean={stdzr.mean_.shape}, std={stdzr.std_.shape}")
        tqdm.write(f"[Debug] 特征列数量: {len(seq_cols)}")
        tqdm.write(f"[Debug] 开始保存到: {scaler_path}")
        save_scaler(stdzr, scaler_path, seq_cols=seq_cols, seq_len=seq_len)
        tqdm.write("[Debug] 标准化器保存完成")
        
        # 保存训练元数据
        tqdm.write("[Stage] 保存训练元数据...")
        tqdm.write(f"[Debug] 训练日期数量: {len(train_dates_for_idx)}")
        tqdm.write(f"[Debug] 特征列数量: {len(seq_cols)}")
        train_meta = {
            "seq_cols": seq_cols,
            "seq_len": seq_len,
        }
        tqdm.write(f"[Debug] 开始写入元数据到: {meta_path}")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(train_meta, f, ensure_ascii=False, indent=2)
        tqdm.write("[Debug] 训练元数据保存完成")
        
        tqdm.write(f"[Success] 端到端模型训练完成并保存到: {model_dir}")
        
        # 训练完成后，进入预测阶段
        goto_prediction = True
    
    # ===== 预测阶段 =====
    if goto_prediction:
        predict_end_effective = _resolve_predict_end_date(predict_cfg, end_date)
        tqdm.write(
            f"[Predict] 预测结束日: {predict_end_effective} "
            f"（market 解析 end_date={end_date}；predict.end_date 空/别名则与此一致）"
        )

        # 加载模型元数据
        with open(meta_path, 'r', encoding='utf-8') as f:
            train_meta = json.load(f)
        
        tqdm.write(f"[Info] 加载模型: seq_len={train_meta.get('seq_len')}")
        
        # 尝试使用现有的数据文件，如果不存在则重新下载
        tqdm.write("[Stage] 检查现有数据文件...")
        
        # 检查是否有现有的数据文件
        data_files = []
        if os.path.exists(data_dir):
            for file in os.listdir(data_dir):
                if file.endswith('.csv') and 'price' in file.lower():
                    data_files.append(os.path.join(data_dir, file))
        
        # 是否强制重新下载预测专用数据（默认 True：避免误用训练阶段的全局数据）。
        # 可在 predict.force_redownload=false 时复用 data_dir 下已缓存的 *price*.csv 面板。
        force_redownload = bool(predict_cfg.get("force_redownload", True))

        # 预测阶段数据日期范围（两个分支都需要：用于指数拉取/特征构建对齐）
        predict_start_date = pd.to_datetime(predict_cfg["start_date"])
        predict_end_date = pd.to_datetime(predict_end_effective)
        seq_len = train_meta.get("seq_len", 60)
        buffer_days = 100  # 冗余天数，确保覆盖预测日期范围
        data_start_date = (predict_start_date - pd.Timedelta(days=seq_len + buffer_days)).strftime('%Y-%m-%d')
        data_end_date = predict_end_effective

        if data_files and not force_redownload:
            tqdm.write(f"[Data] 发现 {len(data_files)} 个现有数据文件，直接使用")
            # 使用现有数据文件
            frames = []
            for file_path in tqdm(data_files, desc="Load existing data", unit="file", dynamic_ncols=True, mininterval=0.2, leave=True):
                try:
                    df = pd.read_csv(file_path)
                    if 'date' in df.columns and 'code' in df.columns:
                        df['date'] = pd.to_datetime(df['date'])
                        frames.append(df)
                except Exception as e:
                    tqdm.write(f"[Warning] 无法读取文件 {file_path}: {e}")
                    continue
            
            if frames:
                raw_df = pd.concat(frames, ignore_index=True).sort_values(["code", "date"]).reset_index(drop=True)
                if drop_st:
                    raw_df, n_st_rows = drop_st_rows_by_daily_is_st(raw_df)
                    if n_st_rows:
                        tqdm.write(f"[ST] 按日剔除 isST=1 行: {n_st_rows}，剩余 {len(raw_df)} 行")
                    elif "isST" not in raw_df.columns:
                        tqdm.write("[ST][Warning] 无 isST 列，无法按日剔除 ST 日")
                tqdm.write(f"[Data] 从现有文件加载价格数据: {len(raw_df)} 行")
            else:
                raise RuntimeError("无法从现有文件加载数据")
        else:
            tqdm.write(f"[Data] 预测数据范围: {data_start_date} ~ {data_end_date}")
            tqdm.write(f"[Data] 数据范围计算: 预测开始日期 {predict_start_date.strftime('%Y-%m-%d')} 往前推 {seq_len + buffer_days} 天，预测结束日期 {predict_end_effective}")
            
            # 没有现有数据文件，需要重新下载（使用优化的数据范围）
            tqdm.write("[Stage] 没有现有数据文件，重新下载...")
            symbols = list_universe_mainboard(
                universe_max, data_start_date, data_dir, end_date=data_end_date,
                data_source=ds_name, tushare_token=ts_token
            )
            tqdm.write(f"[Universe] 原始股票池: {len(symbols)} codes")
            if drop_st:
                tqdm.write("[Stage] market.drop_st=true：合并日线后按 isST 剔除 ST 日")
            else:
                tqdm.write("[Stage] market.drop_st=false：保留 *ST 日行情")
            
            # 下载/缓存个股（跨代码进度条）
            tqdm.write("[Stage] 获取价格数据（预测用）...")
            frames = []
            for code in tqdm(symbols, desc="Fetch symbols", unit="stk", dynamic_ncols=True, mininterval=0.2, leave=True):
                df = fetch_and_cache_symbol(code, data_start_date, data_end_date, data_dir, force_refresh=False)
                if df is None or df.empty:
                    continue
                df = df[df["date"] >= pd.to_datetime(data_start_date)].copy()
                frames.append(df)
            if not frames:
                raise RuntimeError("下载失败：未获得任何个股数据")
            raw_df = pd.concat(frames, ignore_index=True).sort_values(["code", "date"]).reset_index(drop=True)
            if drop_st:
                raw_df, n_st_rows = drop_st_rows_by_daily_is_st(raw_df)
                if n_st_rows:
                    tqdm.write(f"[ST] 按日剔除 isST=1 行: {n_st_rows}，剩余 {len(raw_df)} 行")
                elif "isST" not in raw_df.columns:
                    tqdm.write("[ST][Warning] 无 isST 列，无法按日剔除 ST 日")
            tqdm.write(f"[Data] 价格数据: {len(raw_df)} 行")
        
        # 获取指数数据（预测分支需要）
        tqdm.write("[Stage] 获取指数数据（预测用）...")
        index_df = fetch_index_series(index_code, data_start_date, data_end_date, data_dir)
        
        # 构建特征（与run_experiment_e2e.py完全一致，但跳过标签）
        feat_df, price_df = build_features_for_predict(
            raw_df,
            feature_groups=feature_groups,
            f_window=C["features"]["window"],
            index_df=index_df,
            winsor_cfg=winsor_cfg,
            progress=True,
            pbar_position=0
        )
        
        # 构建预测序列
        tqdm.write("[Stage] 构建预测序列...")
        seq_len = train_meta.get("seq_len", seq_len)
        
        # 使用训练时保存的特征列
        tqdm.write("[Stage] 使用训练时保存的特征列...")
        seq_cols = train_meta["seq_cols"]
        tqdm.write(f"[Features] 训练时保存的特征列数: {len(seq_cols)}")
        tqdm.write(f"[Features] 训练时保存的特征列: {seq_cols[:5]}...")  # 显示前5个特征列
        
        # 特征列必须与训练一致，否则与 scaler/权重维度错配
        missing_cols = [col for col in seq_cols if col not in feat_df.columns]
        if missing_cols:
            preview = missing_cols[:20]
            more = f" ... 等共 {len(missing_cols)} 列" if len(missing_cols) > 20 else ""
            raise RuntimeError(
                "预测数据缺少训练时使用的特征列，无法与模型/scaler 对齐。"
                f" 缺失列（节选）: {preview}{more}"
            )
        
        tqdm.write(f"[Features] 预测时使用的特征列数: {len(seq_cols)}")
        
        # 调试信息
        predict_start = predict_cfg["start_date"]
        predict_end = predict_end_effective
        tqdm.write(f"[Debug] 预测日期范围: {predict_start} ~ {predict_end}")
        tqdm.write(f"[Debug] 数据日期范围: {feat_df['date'].min()} ~ {feat_df['date'].max()}")
        
        # 检查预测日期范围内是否有数据
        predict_start_dt = pd.to_datetime(predict_start)
        predict_end_dt = pd.to_datetime(predict_end)
        dates_in_range = feat_df[(feat_df['date'] >= predict_start_dt) & (feat_df['date'] <= predict_end_dt)]['date'].unique()
        tqdm.write(f"[Debug] 预测日期范围内的交易日: {len(dates_in_range)} 天")
        if len(dates_in_range) > 0:
            tqdm.write(f"[Debug] 具体日期: {sorted([str(d.date()) for d in dates_in_range])}")
        else:
            tqdm.write(f"[Debug] 警告：预测日期范围内没有数据！")
        
        # 检查预测日期是否合理（不应该是未来日期）
        current_date = datetime.now().date()
        predict_start_date = pd.to_datetime(predict_start).date()
        if predict_start_date > current_date:
            tqdm.write(f"[Warning] 预测开始日期 {predict_start} 是未来日期！当前日期: {current_date}")
            tqdm.write(f"[Warning] 建议使用历史日期进行预测测试")
        
        # 构建预测序列（使用专门为预测设计的函数，内存友好）
        tqdm.write("[Stage] 构建预测序列...")
        X_pred, meta_pd = build_sequences_for_predict(
            feat_df, seq_cols=seq_cols, seq_len=seq_len, 
            predict_start=predict_start, predict_end=predict_end,
            min_valid_ratio=0.75, progress=True, pbar_position=1, update_every=2000
        )
        
        tqdm.write(f"[Debug] 预测序列数: {len(X_pred)}")
        
        # 验证预测序列的特征维度与训练序列一致
        if len(X_pred) > 0:
            tqdm.write(f"[Debug] 预测序列特征形状: {X_pred.shape}")
            tqdm.write(f"[Debug] 预测序列特征维度: {X_pred.shape[-1]}")
            # 注意：这里不能直接比较 X_tr，因为它在不同的作用域中
            tqdm.write(f"[Debug] 预测序列特征维度: {X_pred.shape[-1]}")
        
        # 显示预测序列的日期范围
        if len(meta_pd) > 0:
            pred_dates = [meta[1] for meta in meta_pd]
            pred_dates_series = pd.to_datetime(pred_dates)
            pred_date_min = pred_dates_series.min()
            pred_date_max = pred_dates_series.max()
            tqdm.write(f"[Info] 预测序列日期范围: {pred_date_min.date()} ~ {pred_date_max.date()}")
            tqdm.write(f"[Info] 预测序列覆盖的预测日期数: {len(set(pred_dates))}")
        else:
            tqdm.write(f"[Warning] 没有生成任何预测序列")
        
        if len(X_pred) == 0:
            tqdm.write("[Error] 没有生成预测序列，无法进行预测")
            return
        
        # 检查是否使用 symbol embedding（须先加载映射再生成 sid_pred）
        use_symbol = bool(C.get("symbols", {}).get("use", False))
        sym2id = None
        vocab_size = None
        sid_pred = None
        if use_symbol:
            meta_sym = pd.DataFrame({"symbol": [m[0] for m in meta_pd]})
            sym2id, sid_pred = e2e_resolve_symbol_ids(meta_sym, C, data_dir)
            assert sym2id is not None and sid_pred is not None
            vocab_size = max(sym2id.values()) + 1
            tqdm.write(f"[Symbol] 词汇表大小: {vocab_size}，预测样本 symbol_ids 已解析")
        else:
            tqdm.write("[Symbol] 未启用 symbol embedding，跳过 symbol_ids 生成")
        
        # 加载标准化器
        tqdm.write("[Debug] 加载标准化器...")
        stdzr, scaler_meta = load_scaler(scaler_path)
        tqdm.write(f"[Debug] 标准化器特征数量: {len(scaler_meta['seq_cols'])}")
        tqdm.write(f"[Debug] 标准化器序列长度: {scaler_meta['seq_len']}")
        tqdm.write(f"[Debug] 预测数据特征数量: {X_pred.shape[-1]}")
        tqdm.write(f"[Debug] 预测数据序列长度: {X_pred.shape[1]}")
        if X_pred.shape[-1] != len(scaler_meta["seq_cols"]):
            raise RuntimeError(
                f"预测特征维 {X_pred.shape[-1]} 与 scaler 维 {len(scaler_meta['seq_cols'])} 不一致"
            )
        if list(seq_cols) != list(scaler_meta["seq_cols"]):
            if set(seq_cols) != set(scaler_meta["seq_cols"]):
                raise RuntimeError("train_meta 与 scaler 的 seq_cols 集合不一致，无法对齐")
            tqdm.write(
                "[Warning] train_meta 与 scaler 的 seq_cols 顺序不一致，"
                "已按 scaler 列序重排预测张量。"
            )
            perm = [seq_cols.index(c) for c in scaler_meta["seq_cols"]]
            X_pred = X_pred[..., perm]
        
        X_pred_s = stdzr.transform_windows(X_pred, chunk_rows=250_000)
        
        # Debug: 输出标准化后的预测数据特征统计
        tqdm.write(f"[Debug] 标准化后预测数据特征统计:")
        tqdm.write(f"[Debug]   - 特征均值: {X_pred_s.mean(axis=(0,1))[:5]}")  # 前5个特征的均值
        tqdm.write(f"[Debug]   - 特征标准差: {X_pred_s.std(axis=(0,1))[:5]}")  # 前5个特征的标准差
        tqdm.write(f"[Debug]   - 特征范围: min={X_pred_s.min():.6f}, max={X_pred_s.max():.6f}")
        
        # Debug: 输出前几个预测序列的详细特征值用于对比
        tqdm.write(f"[Debug] 详细特征对比 - 前3个预测序列的特征值:")
        for i in range(min(3, len(X_pred_s))):
            symbol, date_str = meta_pd[i]
            features = X_pred_s[i]  # [seq_len, n_features]
            tqdm.write(f"[Debug]   {i+1}. {symbol} @ {date_str}:")
            tqdm.write(f"[Debug]     - 序列形状: {features.shape}")
            tqdm.write(f"[Debug]     - 前5个特征的最后一天值: {features[-1, :5]}")
            tqdm.write(f"[Debug]     - 前5个特征的均值: {features[:, :5].mean(axis=0)}")
            tqdm.write(f"[Debug]     - 前5个特征的标准差: {features[:, :5].std(axis=0)}")
            tqdm.write(f"[Debug]     - 序列中是否有NaN: {np.isnan(features).any()}")
            tqdm.write(f"[Debug]     - 序列中是否有Inf: {np.isinf(features).any()}")
        
        # 保存输入特征用于对比
        tqdm.write(f"[Debug] 保存输入特征用于对比...")
        feature_save_path = Path(results_dir) / f"predict_input_features.npz"
        meta_json = json.dumps(meta_pd, ensure_ascii=False).encode("utf-8")
        seq_cols_json = json.dumps(seq_cols, ensure_ascii=False).encode("utf-8")
        np.savez_compressed(
            feature_save_path,
            X_pred_s=X_pred_s,
            meta_json=np.frombuffer(meta_json, dtype=np.uint8),
            seq_cols_json=np.frombuffer(seq_cols_json, dtype=np.uint8),
        )
        tqdm.write(f"[Debug] 输入特征已保存到: {feature_save_path}")
        
        # 加载模型
        tqdm.write(f"[Model] 初始化模型: n_features={X_pred.shape[-1]}, task={task}, num_classes={num_classes}")
        
        # 创建模型配置副本（与run_experiment_e2e.py一致）
        model_cfg = dict(C["model"])
        
        model = TSTransformer(
            n_features=X_pred.shape[-1],  # 使用实际预测数据的特征维度（与run_experiment_e2e.py一致）
            d_model=model_cfg["d_model"],
            nhead=model_cfg["nhead"],
            num_layers=model_cfg["num_layers"],
            dim_feedforward=model_cfg["dim_feedforward"],
            dropout=model_cfg["dropout"],
            feature_se=bool(model_cfg.get("feature_se", True)),
            use_symbol=use_symbol,
            symbol_vocab_size=(vocab_size if use_symbol else None),
            task=task,
            num_classes=(num_classes if task in {"multiclass","multi"} else None),
        )
        model.load_state_dict(_load_torch_state_dict(model_path))
        model.eval()
        
        # 设备检测
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tqdm.write(f"[Device] 使用设备: {device}")
        if torch.cuda.is_available():
            tqdm.write(f"[Device] GPU: {torch.cuda.get_device_name()}")
        tqdm.write(f"[Device] PyTorch版本: {torch.__version__}")
        model = model.to(device)
        
        # 预测（与run_experiment_e2e.py验证阶段完全一致）
        tqdm.write("[Stage] 开始预测...")
        with torch.no_grad():
            pred_scores = predict_in_batches(
                model=model,
                X=X_pred_s,
                device=device,
                batch_size=8192,  # 与验证阶段保持一致
                progress=False, desc="Predict",
                symbol_ids=(sid_pred if use_symbol else None),  # 添加 symbol_ids
                use_logits_as_score=False,  # 多任务时默认用回归头作为排序分
                return_pred_cls=True,
            )
        
        # 创建预测结果DataFrame
        if isinstance(pred_scores, tuple):
            pred, pred_cls = pred_scores
        else:
            pred = pred_scores
            pred_cls = None
        
        pred_df = pd.DataFrame({
            "symbol": [meta[0] for meta in meta_pd],
            "date": pd.to_datetime([meta[1] for meta in meta_pd]),
            "pred": pred.astype(float),
        })
        
        if pred_cls is not None:
            pred_df["pred_cls"] = pred_cls.astype(int)
        
        tqdm.write(f"[Prediction] 预测完成: {len(pred_df)} 条记录")
        
        # Debug: 输出预测结果的详细信息
        if len(pred_df) > 0:
            tqdm.write(f"[Debug] 预测结果统计:")
            tqdm.write(f"[Debug]   - 预测分数范围: {pred_df['pred'].min():.6f} ~ {pred_df['pred'].max():.6f}")
            tqdm.write(f"[Debug]   - 预测分数均值: {pred_df['pred'].mean():.6f}")
            tqdm.write(f"[Debug]   - 预测分数标准差: {pred_df['pred'].std():.6f}")
            tqdm.write(f"[Debug]   - 预测日期范围: {pred_df['date'].min().date()} ~ {pred_df['date'].max().date()}")
            tqdm.write(f"[Debug]   - 预测符号数: {len(pred_df['symbol'].unique())}")
            tqdm.write(f"[Debug]   - 预测日期数: {len(pred_df['date'].unique())}")
            
            # 输出前几个预测结果（仅一次，Top-5）
            tqdm.write(f"[Debug] 前5个预测结果:")
            for i in range(min(5, len(pred_df))):
                row = pred_df.iloc[i]
                tqdm.write(f"[Debug]   {i+1}. {row['symbol']} @ {row['date'].date()}: pred={row['pred']:.6f}")

            # 每日预测数量分布（精简摘要）
            daily_counts_series = pred_df.groupby('date').size()
            num_pred_days = int(daily_counts_series.shape[0])
            min_cnt = int(daily_counts_series.min()) if num_pred_days > 0 else 0
            max_cnt = int(daily_counts_series.max()) if num_pred_days > 0 else 0
            tqdm.write(f"[Debug] 每日预测数量: {num_pred_days} 天，min={min_cnt}, max={max_cnt}")
        
        # 选股（drop_st 时与 topk_t1：信号日次日开盘买入前剔除 isST 一致）
        tqdm.write("[Stage] 开始选股...")
        if drop_st:
            tqdm.write(
                "[Stage] market.drop_st=true：信号日与 T+1 买入日截面上仅保留 isST==0"
                "（含退市整理期 is_st=2；对齐 TuShare daily_basic 与回测可买口径）"
            )
        results = []
        px_all_dates = pd.DatetimeIndex(sorted(pd.to_datetime(price_df["date"].unique())))
        px_date_to_idx = {pd.Timestamp(x).normalize(): i for i, x in enumerate(px_all_dates)}
        dtcol_px0 = pd.to_datetime(price_df["date"], errors="coerce").dt.normalize()
        
        for date in pred_df["date"].unique():
            date_str = date.strftime("%Y-%m-%d")
            date_pred = pred_df[pred_df["date"] == date].copy()
            if drop_st:
                sig_dn = pd.Timestamp(date).normalize()
                sub_sig = price_df[dtcol_px0 == sig_dn]
                allowed_sig = _non_st_symbols_strict_on_day(price_df, sig_dn)
                n0 = len(date_pred)
                if allowed_sig is not None:
                    date_pred = date_pred[date_pred["symbol"].astype(str).isin(allowed_sig)]
                    if n0 and len(date_pred) < n0:
                        tqdm.write(
                            f"[ST] {date_str}: 信号日 {sig_dn.date()} isST==0 过滤 {n0}→{len(date_pred)}"
                        )
                elif not sub_sig.empty and n0:
                    tqdm.write(
                        f"[ST][Warning] {date_str}: 信号日 {sig_dn.date()} 无 isST 列，未做信号日 ST 过滤"
                    )

                buy_dt = _next_trade_date_from_calendar(
                    pd.Timestamp(date), px_all_dates, px_date_to_idx, n=1
                )
                if buy_dt is not None:
                    buy_dn = pd.Timestamp(buy_dt).normalize()
                    sub_panel = price_df[dtcol_px0 == buy_dn]
                    allowed_buy = _non_st_symbols_strict_on_day(price_df, buy_dt)
                    n_before = len(date_pred)
                    if allowed_buy is not None:
                        date_pred = date_pred[date_pred["symbol"].astype(str).isin(allowed_buy)]
                    if sub_panel.empty and n_before:
                        tqdm.write(
                            f"[ST][Warning] {date_str}: 买入日 {buy_dn.date()} 无价格截面，"
                            "未做买入日 ST 过滤"
                        )
                    elif allowed_buy is not None and n_before and len(date_pred) < n_before:
                        tqdm.write(
                            f"[ST] {date_str}: 买入日 {buy_dn.date()} isST==0 过滤 {n_before}→{len(date_pred)}"
                        )
                else:
                    tqdm.write(
                        f"[ST][Warning] {date_str}: 无 T+1 交易日，仅使用信号日 isST==0 过滤"
                    )
            if len(date_pred) == 0:
                tqdm.write(f"[Warning] {date_str}: ST/可交易过滤后无候选，跳过当日选股")
                continue
            
            # 使用与run_experiment_e2e.py一致的选股策略
            if task == "regression":
                # 回归任务：直接按预测值排序选股（不逐日打印，统一在末尾汇总）
                valid_stocks = date_pred.copy()
                valid_stocks = valid_stocks.sort_values("pred", ascending=False)
            elif task in {"multiclass", "multi"} and "pred_cls" in date_pred.columns:
                # 多分类任务：使用固定选择策略（与run_experiment_e2e.py一致）
                target_class = C.get("backtest", {}).get("target_class")
                if target_class is None:
                    target_class = num_classes - 2  # 默认为倒数第二类
                
                # 确保目标类别在有效范围内
                if target_class >= num_classes - 1:
                    target_class = num_classes - 2  # 回退到倒数第二类
                    tqdm.write(f"[Tradable] {date_str}: 目标类别超出范围，回退到类别{target_class}")
                
                # 先选择目标类别，再按预测值排序（不逐日打印，统一在末尾汇总）
                valid_stocks = date_pred[date_pred["pred_cls"] == target_class].copy()
                valid_stocks = valid_stocks.sort_values("pred", ascending=False)
            else:
                # 回退策略：排除预测涨停股票，按预测值排序
                valid_mask = pd.Series([True] * len(date_pred), index=date_pred.index)
                if "pred_cls" in date_pred.columns and num_classes is not None:
                    limit_up_class = num_classes - 1
                    pred_limit_up_mask = date_pred["pred_cls"] == limit_up_class
                    valid_mask = valid_mask & (~pred_limit_up_mask)
                
                valid_stocks = date_pred[valid_mask].copy()
                valid_stocks = valid_stocks.sort_values("pred", ascending=False)
            
            if len(valid_stocks) < top_k:
                # 如果有效股票不足，使用所有股票
                valid_stocks = date_pred.copy()
                valid_stocks = valid_stocks.sort_values("pred", ascending=False)
                tqdm.write(f"[Warning] {date_str}: 有效股票不足{top_k}只，使用所有股票")
            
            selected = valid_stocks.head(top_k)
            
            # 记录结果
            for rank, (_, row) in enumerate(selected.iterrows(), 1):
                results.append({
                    "date": date_str,
                    "symbol": row["symbol"],
                    "pred": row["pred"],
                    "pred_cls": row.get("pred_cls", None),
                    "rank": rank,
                })
        
        # 保存结果
        tqdm.write("[Stage] 保存结果...")
        results_df = pd.DataFrame(results)
        
        # Debug: 输出选股结果的详细信息
        if len(results_df) > 0:
            tqdm.write(f"[Debug] 选股结果统计:")
            tqdm.write(f"[Debug]   - 选股总数: {len(results_df)}")
            tqdm.write(f"[Debug]   - 选股日期范围: {results_df['date'].min()} ~ {results_df['date'].max()}")
            tqdm.write(f"[Debug]   - 选股符号数: {len(results_df['symbol'].unique())}")
            tqdm.write(f"[Debug]   - 选股分数范围: {results_df['pred'].min():.6f} ~ {results_df['pred'].max():.6f}")
            tqdm.write(f"[Debug]   - 选股分数均值: {results_df['pred'].mean():.6f}")
            
            # 输出每日选股数量分布（精简摘要）
            sel_counts_series = results_df.groupby('date').size()
            num_sel_days = int(sel_counts_series.shape[0])
            min_sel = int(sel_counts_series.min()) if num_sel_days > 0 else 0
            max_sel = int(sel_counts_series.max()) if num_sel_days > 0 else 0
            tqdm.write(f"[Debug] 每日选股数量: {num_sel_days} 天，min={min_sel}, max={max_sel}")
            
            # 输出前几个选股结果
            tqdm.write(f"[Debug] 前5个选股结果:")
            for i in range(min(5, len(results_df))):
                row = results_df.iloc[i]
                tqdm.write(f"[Debug]   {i+1}. {row['symbol']} @ {row['date']}: pred={row['pred']:.6f}, rank={row['rank']}")
        
        if results_df.empty:
            tqdm.write("[Warning] 没有生成任何预测结果")
            return
        
        # 创建输出目录
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(results_dir, f"predict_e2e_{timestamp}")
        ensure_dir(output_dir)
        
        # 保存选股结果
        predictions_path = os.path.join(output_dir, "predictions.csv")
        results_df.to_csv(predictions_path, index=False, float_format="%.6f")
        
        # 保存所有预测结果
        all_predictions_df = pred_df.copy()
        sort_cols = ["date", "pred"]
        sort_asc = [True, False]
        if "pred_cls" in all_predictions_df.columns:
            sort_cols = ["date", "pred_cls", "pred"]
            sort_asc = [True, False, False]
        all_predictions_df = all_predictions_df.sort_values(sort_cols, ascending=sort_asc)
        all_predictions_path = os.path.join(output_dir, "all_predictions.csv")
        all_predictions_df.to_csv(all_predictions_path, index=False, float_format="%.6f")
        
        # 生成报告
        report_path = os.path.join(output_dir, "prediction_report.md")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(f"# 端到端预测报告\n\n")
            f.write(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(f"**预测日期范围**: {predict_cfg['start_date']} ~ {predict_end_effective}\n\n")
            f.write(f"**选股数量**: {top_k}\n\n")
            f.write(f"**预测样本数**: {len(pred_df)}\n\n")
            f.write(f"**选股结果数**: {len(results_df)}\n\n")
            f.write(f"## 输出文件\n\n")
            sort_desc = "按日期、pred_cls、pred 排序" if "pred_cls" in pred_df.columns else "按日期、pred 排序"
            f.write(f"- 所有股票预测结果: `all_predictions.csv` ({sort_desc})\n")
            f.write(f"- 选股结果: `predictions.csv` (Top-K选股，含当日排名)\n")
        
        tqdm.write(f"[Success] 预测完成，结果保存到: {output_dir}")
        tqdm.write(f"[Files] predictions.csv: {len(results_df)} 条选股记录")
        tqdm.write(f"[Files] all_predictions.csv: {len(all_predictions_df)} 条预测记录")


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_cfg = os.path.join(script_dir, "default_e2e.yaml")
    parser = argparse.ArgumentParser(description="端到端选股预测 (E2E modified v2)")
    parser.add_argument("--config", default=default_cfg, help="YAML 配置文件路径")
    parser.add_argument("--model-dir", default=None, help="模型目录（默认由配置推导 production_model_e2e）")
    parser.add_argument(
        "--force-train",
        action="store_true",
        help="忽略已有 checkpoint，强制重新训练",
    )
    parser.add_argument(
        "--predict-only",
        action="store_true",
        help="已有 model/scaler/train_meta 时跳过训练（覆盖 predict.force_train）",
    )
    args = parser.parse_args()
    run_predict_e2e(
        cfg_path=args.config,
        model_dir=args.model_dir,
        force_train=args.force_train,
        predict_only=args.predict_only,
    )
