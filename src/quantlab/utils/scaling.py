# quantlab/utils/scaling.py
from __future__ import annotations
from typing import Tuple, Optional
import numpy as np


class StreamingStandardizer:
    """
    针对 [N, L, F] 或 [N, F] 的大样本做“分块”标准化（数值稳定，内存友好）。

    - fit_windows(X, chunk_rows, reset=True):
        逐块更新每个特征的 count / sum / sumsq（float64 累积，稳定）。
        忽略 NaN/±inf（不参与统计）。
    - transform_windows(X, chunk_rows):
        分块按 (x - mean) / std 输出 float32；输入中的 NaN/±inf 原样保留为 NaN。

    备注：
    - 将 [N, L, F] 展平为 [N*L, F] 做统计与变换，相当于“跨时间整体标准化”；
    - 对标准差过小（< eps）的特征，std 置为 1，仅做居中不缩放；
    - 若某列全为缺失，统计后 mean=0, std=1（不会把该列变成 NaN）。
    """

    def __init__(self, eps: float = 1e-6):
        self.eps = float(eps)
        self.count_: Optional[np.ndarray] = None   # [F] int64
        self.sum_:   Optional[np.ndarray] = None   # [F] float64
        self.sumsq_: Optional[np.ndarray] = None   # [F] float64
        self.mean_:  Optional[np.ndarray] = None   # [F] float64
        self.std_:   Optional[np.ndarray] = None   # [F] float64

    # ----------------- 基础工具 -----------------
    def reset(self):
        """清空统计量，便于复用同一实例做新一轮拟合。"""
        self.count_ = self.sum_ = self.sumsq_ = self.mean_ = self.std_ = None

    def _ensure_init(self, F: int):
        if self.count_ is None:
            self.count_ = np.zeros(F, dtype=np.int64)
            self.sum_   = np.zeros(F, dtype=np.float64)
            self.sumsq_ = np.zeros(F, dtype=np.float64)

    @staticmethod
    def _flatten(X: np.ndarray) -> Tuple[np.ndarray, int]:
        """把 [N,L,F] 或 [N,F] 视图化为 [R,F]（不复制内存）。"""
        if X.ndim == 3:
            N, L, F = X.shape
            return X.reshape(N * L, F), F
        if X.ndim == 2:
            return X, X.shape[1]
        raise ValueError("X must be a 2D or 3D array.")

    # ----------------- 统计与拟合 -----------------
    def partial_fit_rows(self, X2D: np.ndarray):
        """对 [R,F] 二维数组做一次增量统计。NaN/±inf 会被忽略。"""
        R, F = X2D.shape
        self._ensure_init(F)

        mask = np.isfinite(X2D)                         # [R,F]
        cnt = mask.sum(axis=0).astype(np.int64)         # [F]
        if cnt.sum() == 0:
            return

        Xv = np.where(mask, X2D, 0.0)                   # 无穷/NaN 置 0 再求和
        s  = Xv.sum(axis=0, dtype=np.float64)           # [F]
        ss = (Xv * Xv).sum(axis=0, dtype=np.float64)    # [F]

        self.count_ += cnt
        self.sum_   += s
        self.sumsq_ += ss

    def fit_windows(self, X: np.ndarray, chunk_rows: int = 250_000, *, reset: bool = True):
        """在 [N,L,F] 或 [N,F] 上分块拟合；仅保存统计量，不保留数据。"""
        if reset:
            self.reset()

        flat, F = self._flatten(X)
        self._ensure_init(F)

        n = flat.shape[0]
        for start in range(0, n, chunk_rows):
            end = min(start + chunk_rows, n)
            self.partial_fit_rows(flat[start:end])

        # 计算 mean/std
        cnt = np.maximum(self.count_, 1)                # 防零
        mean = self.sum_ / cnt
        var  = self.sumsq_ / cnt - mean * mean
        var[var < 0] = 0.0                              # 数值误差保护
        std = np.sqrt(var)
        std = np.where(std < self.eps, 1.0, std)        # 小方差 → 仅居中

        self.mean_ = mean
        self.std_  = std
        return self

    # ----------------- 变换 -----------------
    def transform_windows(self, X: np.ndarray, chunk_rows: int = 250_000) -> np.ndarray:
        """分块标准化并返回新数组（float32）。"""
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Call fit_windows(...) before transform_windows(...).")

        flat, _ = self._flatten(X)
        n = flat.shape[0]

        out = np.empty_like(flat, dtype=np.float32)
        mean = self.mean_.astype(np.float32, copy=False)  # [F]
        std  = self.std_.astype(np.float32,  copy=False)  # [F]

        for start in range(0, n, chunk_rows):
            end = min(start + chunk_rows, n)
            # 尽量避免复制；需要时才降精度
            chunk = flat[start:end].astype(np.float32, copy=False)

            with np.errstate(invalid="ignore", divide="ignore"):
                out_chunk = (chunk - mean) / std  # NaN/±inf 会自然变成 NaN

            out[start:end] = out_chunk

        return out.reshape(X.shape)

    # ----------------- 取统计量 -----------------
    def get_stats(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """返回 (mean_, std_, count_) 的拷贝（可能为 None）。"""
        m = None if self.mean_  is None else self.mean_.copy()
        s = None if self.std_   is None else self.std_.copy()
        c = None if self.count_ is None else self.count_.copy()
        return m, s, c
