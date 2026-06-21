# quantlab/preprocess/sequences.py
from __future__ import annotations
from typing import List, Tuple
import numpy as np
import pandas as pd
from tqdm.auto import tqdm


def build_sequences(
    df: pd.DataFrame,
    seq_cols: List[str],
    seq_len: int = 30,
    min_valid_ratio: float = 0.75,
    *,
    progress: bool = True,
    pbar_position: int = 0,
    update_every: int = 2000,   # 合并 tqdm 更新，减少刷新频率
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[str, str]]]:
    """
    构建时序样本：
      输入 df: ['date','symbol'] + seq_cols + ['y']
      输出:
        - X: [N, L, F] float32
        - y: [N] float32
        - meta: [(symbol, date_str)] 与每个样本一一对应

    规则：
      - 对每个 symbol，按日期排序，滑动窗口长度 L=seq_len
      - 若某列在窗口内“全缺失”(含 ±inf) → 跳过
      - 若窗口有效值比例 < min_valid_ratio → 跳过
      - 缺失用该窗口“列中位数(忽略 NaN)”填补（中位数本身为 NaN 则置 0）
      - 标签 y 若为 NaN/±inf → 跳过
    """
    # ---- 基础列检查 ----
    must_cols = {"date", "symbol", "y"}
    if not must_cols.issubset(df.columns):
        missing = sorted(list(must_cols - set(df.columns)))
        raise ValueError(f"df 缺少必要列: {missing}")

    # ---- 特征列检查 ----
    missing_feat = [c for c in seq_cols if c not in df.columns]
    if missing_feat:
        raise ValueError(f"df 缺少特征列: {missing_feat}")

    # ---- 分组准备 ----
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    # 防御：确保特征列为数值
    df[seq_cols] = df[seq_cols].apply(pd.to_numeric, errors="coerce")

    gb = df.groupby("symbol", sort=False)

    # 预估总窗口数
    sizes = gb.size().to_dict()
    total_windows = int(sum(max(n - seq_len + 1, 0) for n in sizes.values()))

    pbar = tqdm(
        total=total_windows,
        desc="Sequences",
        unit="win",
        position=pbar_position,
        leave=True,
        dynamic_ncols=True,
        mininterval=0.2,
        smoothing=0.2,
        disable=not progress,
    )

    X, y, meta = [], [], []
    upd_bucket = 0  # 聚合更新量，降低 tqdm 刷新频率

    for sym, g in gb:
        g = g.sort_values("date").reset_index(drop=True)

        # 取矩阵与标签
        mat = g[seq_cols].to_numpy(dtype=float, copy=True)  # [T, F]
        label = g["y"].to_numpy(dtype=float)
        dates = g["date"].to_numpy()

        start = seq_len - 1
        if start >= len(g):
            continue

        for i in range(start, len(g)):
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

            # 标签有效性
            yi = label[i]
            if not np.isfinite(yi):
                upd_bucket += 1
                if upd_bucket >= update_every:
                    pbar.update(upd_bucket); upd_bucket = 0
                continue

            X.append(seq_filled.astype(np.float32, copy=False))
            y.append(np.float32(yi))
            # 统一更干净的日期格式；主脚本里会再 pd.to_datetime
            meta.append((sym, pd.Timestamp(dates[i]).strftime("%Y-%m-%d")))

            upd_bucket += 1
            if upd_bucket >= update_every:
                pbar.update(upd_bucket); upd_bucket = 0

    if upd_bucket > 0:
        pbar.update(upd_bucket)
    pbar.close()

    if len(X) == 0:
        return (
            np.empty((0, seq_len, len(seq_cols)), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            [],
        )

    return np.stack(X).astype(np.float32, copy=False), np.asarray(y, dtype=np.float32), meta
