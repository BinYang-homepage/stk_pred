# quantlab/models/transformer_ts.py
from __future__ import annotations
import math
import torch
import torch.nn as nn
from typing import Optional


class FeatureSE(nn.Module):
    def __init__(self, n_features: int, r: int = 2, dropout: float = 0.0, centered: bool = True):
        super().__init__()
        hidden = max(1, int(n_features // r))
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_features),
            nn.Sigmoid(),
        )
        self.centered = bool(centered)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.permute(0, 2, 1).contiguous()  # [B, F, L]
        z = self.squeeze(s).squeeze(-1)      # [B, F]
        z = z.to(dtype=self.fc[0].weight.dtype)
        w = self.fc(z)                       # [B, F] in [0,1]
        if self.centered:
            w = 2.0 * w
        return x * w.unsqueeze(1)            # [B, L, F]


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        self.d_model = int(d_model)
        self.register_buffer("pe", self._build_pe(max_len), persistent=False)

    @torch.no_grad()
    def _build_pe(self, max_len: int) -> torch.Tensor:
        pe = torch.zeros(max_len, self.d_model, dtype=torch.float32)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, self.d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / self.d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe.unsqueeze(0)  # [1, L, d]

    def _maybe_extend(self, need_len: int):
        if need_len <= self.pe.size(1):
            return
        new_len = max(need_len, int(self.pe.size(1) * 1.5))
        new_pe = self._build_pe(new_len).to(self.pe.device)
        self.register_buffer("pe", new_pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.size(1)
        self._maybe_extend(L)
        return x + self.pe[:, :L].to(dtype=x.dtype, device=x.device)


class TSTransformer(nn.Module):
    """
    共享编码器 + 可选 symbol 嵌入 + 回归/分类/多任务头
    - 输入: x [B, L, F]，可选 symbol_ids [B]
    - 输出:
        task == "regression"  -> [B]
        task == "multiclass"  -> [B, C] (logits)
        task == "multi"       -> {"reg":[B], "logits":[B,C]}
    """
    def __init__(
        self,
        n_features: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        feature_se: bool = True,
        *,
        # —— 新增：控制是否使用股票代码嵌入
        use_symbol: bool = False,
        symbol_vocab_size: Optional[int] = None,
        symbol_emb_dim: Optional[int] = None,
        # —— 新增：任务类型与类别数
        task: str = "regression",          # "regression" | "multiclass" | "multi"
        num_classes: Optional[int] = None, # 对于 multiclass/multi 必需
    ):
        super().__init__()
        assert d_model % nhead == 0, "d_model 必须能被 nhead 整除。"
        self.task = str(task).lower()
        assert self.task in {"regression", "multiclass", "multi"}

        # 输入投影
        self.input_fc = nn.Linear(n_features, d_model)
        self.in_drop = nn.Dropout(dropout)

        # 可选 symbol 嵌入
        self.use_symbol = bool(use_symbol)
        if self.use_symbol:
            if symbol_vocab_size is None:
                raise ValueError("use_symbol=True 但未提供 symbol_vocab_size。")
            emb_dim = int(symbol_emb_dim or max(8, d_model // 4))
            self.symbol_emb = nn.Embedding(int(symbol_vocab_size), emb_dim)
            self.symbol_proj = nn.Linear(emb_dim, d_model)
        else:
            self.symbol_emb = None
            self.symbol_proj = None

        self.pos = PositionalEncoding(d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, norm_first=False
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        self.se = FeatureSE(n_features=d_model, r=8, dropout=dropout) if feature_se else nn.Identity()
        self.pool = nn.AdaptiveAvgPool1d(1)  # GAP over time

        # 头部
        self.reg_head = None
        self.cls_head = None
        if self.task in {"regression", "multi"}:
            self.reg_head = nn.Sequential(
                nn.Linear(d_model, 64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, 1),
            )
        if self.task in {"multiclass", "multi"}:
            if num_classes is None or int(num_classes) <= 1:
                raise ValueError("multiclass/multi 任务需要 num_classes >= 2")
            self.num_classes = int(num_classes)
            self.cls_head = nn.Sequential(
                nn.Linear(d_model, 64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, self.num_classes),
            )
        else:
            self.num_classes = None

        self._reset_parameters()

    def _reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def _encode(self, x: torch.Tensor, symbol_ids: Optional[torch.Tensor]) -> torch.Tensor:
        # 与权重 dtype 对齐
        x = x.to(dtype=self.input_fc.weight.dtype)
        z = self.input_fc(x)  # [B, L, d]
        z = self.in_drop(z)

        if self.use_symbol and (symbol_ids is not None):
            # [B, d] -> [B, 1, d] -> broadcast 到 L
            emb = self.symbol_emb(symbol_ids.to(z.device))
            emb = self.symbol_proj(emb).unsqueeze(1)
            z = z + emb

        z = self.pos(z)
        z = self.encoder(z)
        z = self.se(z)
        z = z.permute(0, 2, 1)       # [B, d, L]
        z = self.pool(z).squeeze(-1) # [B, d]
        return z

    def forward(self, x: torch.Tensor, symbol_ids: Optional[torch.Tensor] = None):
        h = self._encode(x, symbol_ids)
        if self.task == "regression":
            return self.reg_head(h).squeeze(-1)              # [B]
        elif self.task == "multiclass":
            return self.cls_head(h)                          # [B, C]
        else:  # "multi"
            out = {}
            if self.reg_head is not None:
                out["reg"] = self.reg_head(h).squeeze(-1)    # [B]
            if self.cls_head is not None:
                out["logits"] = self.cls_head(h)             # [B, C]
            return out
