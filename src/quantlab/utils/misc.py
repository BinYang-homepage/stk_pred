# quantlab/utils/misc.py
# -*- coding: utf-8 -*-
from __future__ import annotations
import os
import yaml
import random
import numpy as np
import pandas as pd
from typing import List

try:
    import torch
    _TORCH_AVAILABLE = True
except Exception:
    torch = None
    _TORCH_AVAILABLE = False


__all__ = [
    "set_global_seed",
    "dump_config_used",
    "safe_build_price_df",
    "concat_daily_returns",
]


def set_global_seed(seed: int):
    """设置 Python/NumPy/（可用则含）PyTorch 的全局随机种子，尽量保证可复现。"""
    os.environ["PYTHONHASHSEED"] = str(int(seed))
    random.seed(seed)
    np.random.seed(seed)
    if _TORCH_AVAILABLE:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            # 为了确定性
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def dump_config_used(C: dict, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config_used.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(C, f, allow_unicode=True, sort_keys=False)


def safe_build_price_df(feat_df: pd.DataFrame) -> pd.DataFrame:
    """
    从特征表中提取用于回测的价格面板，统一列与类型，并尽量容错：
      返回列按顺序：
        ['date','symbol','open','close','roll_vol20','is_tradable','isST','volume_shares']
      - 若缺 'volume_shares' 则用 'volume' 回退
      - 'is_tradable' 缺失时默认 1，'isST' 缺失时默认 0
      - 全部数值列转为 numeric，日期转为 datetime
      - 排序去重，删除缺失日期/代码的行
    """
    if feat_df is None or len(feat_df) == 0:
        return pd.DataFrame(columns=[
            "date", "symbol", "open", "close", "roll_vol20", "is_tradable", "isST", "volume_shares"
        ])

    cols_wanted = [
        "date", "symbol", "open", "close",
        "roll_vol20", "is_tradable", "isST",
        "volume_shares", "volume"
    ]
    df = feat_df[[c for c in cols_wanted if c in feat_df.columns]].copy()

    # 日期/代码
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if "symbol" in df.columns:
        df["symbol"] = df["symbol"].astype(str)

    # volume_shares 回退
    if "volume_shares" not in df.columns:
        if "volume" in df.columns:
            df["volume_shares"] = pd.to_numeric(df["volume"], errors="coerce")
        else:
            df["volume_shares"] = np.nan

    # 数值列统一
    for c in ["open", "close", "roll_vol20", "volume_shares"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # 交易性/ST 标记：缺省合理默认
    if "is_tradable" not in df.columns:
        df["is_tradable"] = 1
    if "isST" not in df.columns:
        df["isST"] = 0
    df["is_tradable"] = pd.to_numeric(df["is_tradable"], errors="coerce").fillna(1).astype(int)
    df["isST"] = pd.to_numeric(df["isST"], errors="coerce").fillna(0).astype(int)

    # 清洗与标准列序
    df = df.dropna(subset=["date", "symbol"]).drop_duplicates(subset=["date", "symbol"], keep="last")
    df = df.sort_values(["date", "symbol"]).reset_index(drop=True)

    ordered = ["date", "symbol", "open", "close", "roll_vol20", "is_tradable", "isST", "volume_shares"]
    # 保证所有列存在
    for c in ordered:
        if c not in df.columns:
            df[c] = np.nan if c not in ("is_tradable", "isST") else (1 if c == "is_tradable" else 0)
    return df[ordered]


def concat_daily_returns(dlist: List[pd.DataFrame]) -> pd.DataFrame:
    """
    将多条 ['date','ret'] 日收益序列等权合成：
      - 自动忽略空/缺序列
      - 对每条序列的首个“有效日收益≈0”置为 NaN（避免起始日重复计 0）
      - 对齐日期后求行均值；最终缺失填 0
    """
    if not dlist:
        return pd.DataFrame(columns=["date", "ret"])

    dfs = []
    for i, df in enumerate(dlist, 1):
        if df is None or len(df) == 0:
            continue
        tmp = df.copy()
        if "date" not in tmp.columns or "ret" not in tmp.columns:
            continue
        tmp = tmp.dropna(subset=["date"])
        tmp["date"] = pd.to_datetime(tmp["date"], errors="coerce")
        tmp["ret"] = pd.to_numeric(tmp["ret"], errors="coerce")
        tmp = tmp[["date", "ret"]].dropna(subset=["date"]).set_index("date").sort_index()

        # 首个有效值 ~ 0 的处理
        first_idx = tmp["ret"].first_valid_index()
        if first_idx is not None:
            v = float(tmp.loc[first_idx, "ret"])
            if abs(v) < 1e-15:
                tmp.loc[first_idx, "ret"] = np.nan

        tmp.columns = [f"ret_{i}"]
        dfs.append(tmp)

    if not dfs:
        return pd.DataFrame(columns=["date", "ret"])

    wide = pd.concat(dfs, axis=1)
    ret = wide.mean(axis=1, skipna=True)
    out = ret.reset_index()
    out.columns = ["date", "ret"]
    out = out.sort_values("date").reset_index(drop=True)
    out["ret"] = pd.to_numeric(out["ret"], errors="coerce").fillna(0.0)
    return out
