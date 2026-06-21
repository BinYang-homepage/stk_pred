# quantlab/models/feature_se.py
from __future__ import annotations
import torch
import torch.nn as nn


class FeatureSE(nn.Module):
    """
    Squeeze-Excitation over feature channels at each timestep.
    Input : [B, L, F]
    Output: [B, L, F] (recalibrated)

    参数
    ----
    n_features : 通道数 F
    r          : 压缩比，越大越轻量（默认 8）
    dropout    : 中间层 dropout
    centered   : 若为 True，则将 sigmoid 的 [0,1] 映射到 [0,2]（gate=2*sigmoid(...)），
                 使默认初始化下门控均值≈1，更接近恒等映射。
    """
    def __init__(self, n_features: int, r: int = 8, dropout: float = 0.0, centered: bool = True):
        super().__init__()
        hidden = max(1, int(n_features // r))
        # 对时间维做 GAP（通道在 dim=1）
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_features),
            nn.Sigmoid(),  # 输出 ∈ [0,1]
        )
        self.centered = bool(centered)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, F]
        # 转为 [B, F, L] 以便对时间维做池化
        s = x.permute(0, 2, 1).contiguous()  # [B, F, L]
        z = self.squeeze(s).squeeze(-1)      # [B, F]

        # 与权重 dtype 对齐，防止混合精度/半精度下隐式 cast
        z = z.to(dtype=self.fc[0].weight.dtype)

        w = self.fc(z)                       # [B, F], ∈ [0,1]
        if self.centered:
            # 将 [0,1] 线性映射到 [0,2]，默认初始化（bias≈0）下均值≈1，更接近恒等
            w = 2.0 * w

        # 广播回时间维： [B, L, F]
        return x * w.unsqueeze(1)
