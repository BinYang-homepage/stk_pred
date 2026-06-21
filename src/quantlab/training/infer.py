# quantlab/training/infer.py
# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import Optional, Tuple, List
import numpy as np
import torch
from tqdm.auto import tqdm


def _resolve_device(device: str) -> torch.device:
    dev = str(device or "cpu").lower()
    if dev.startswith("cuda") and torch.cuda.is_available():
        return torch.device(dev)
    return torch.device("cpu")


@torch.inference_mode()
def predict_in_batches(
    model: torch.nn.Module,
    X: np.ndarray,
    device: str = "cpu",
    batch_size: int = 8192,
    *,
    progress: bool = False,
    desc: str = "Infer",
    symbol_ids: Optional[np.ndarray] = None,
    use_logits_as_score: bool = False,     # multi: False→回归分；True→分类期望分
    return_pred_cls: bool = False,         # ← 新增：需要时一并返回类别 argmax
) -> np.ndarray | Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    批量推理（内存友好）：
      - regression: 返回 [N] 回归分
      - multiclass: 返回 [N] 期望分（softmax·linspace(-1,1)）；若 return_pred_cls=True，再返回 [N] argmax 类别
      - multi     : 根据 use_logits_as_score 选择分数；若 return_pred_cls=True，且存在 logits，再返回 argmax 类别
    """
    dev = _resolve_device(device)
    batch_size = int(batch_size) if batch_size and batch_size > 0 else len(X)

    was_training = model.training
    model.eval()

    p0 = next(model.parameters(), None)
    param_dtype = p0.dtype if p0 is not None else torch.float32

    n = len(X)
    score_batches: List[np.ndarray] = []
    cls_batches: List[np.ndarray] = []
    use_cuda = (dev.type == "cuda")

    iterator = range(0, n, batch_size)
    if progress:
        iterator = tqdm(iterator, desc=desc, unit="batch", dynamic_ncols=True, mininterval=0.2, smoothing=0.2)

    def logits_to_score(logits: torch.Tensor, num_classes: int) -> torch.Tensor:
        probs = torch.softmax(logits, dim=-1)
        grid = torch.linspace(-1.0, 1.0, steps=num_classes, device=logits.device)
        return probs @ grid

    num_classes = getattr(model, "num_classes", None)

    for start in iterator:
        end = min(start + batch_size, n)
        xb_np = X[start:end]
        xb_t = torch.from_numpy(xb_np)
        if use_cuda:
            xb_t = xb_t.pin_memory()
        xb = xb_t.to(device=dev, dtype=param_dtype, non_blocking=use_cuda)

        sb = None
        if symbol_ids is not None:
            sb_np = symbol_ids[start:end]
            sb_t = torch.from_numpy(sb_np.astype(np.int64, copy=False))
            if use_cuda:
                sb_t = sb_t.pin_memory()
            sb = sb_t.to(device=dev, non_blocking=use_cuda)

        y = model(xb, symbol_ids=sb)

        # 计算“用于排序的分数”
        if isinstance(y, dict):
            # multi
            if (not use_logits_as_score) and ("reg" in y):
                out_score_t = y["reg"]
            elif ("logits" in y) and (num_classes is not None):
                out_score_t = logits_to_score(y["logits"], int(num_classes))
            else:
                # 兜底
                out_score_t = y.get("reg", None)
                if out_score_t is None and "logits" in y:
                    lg = y["logits"]
                    out_score_t = lg.argmax(dim=-1).float()
        else:
            # 单头
            if y.ndim == 2 and y.shape[-1] == 1:
                out_score_t = y.squeeze(-1)  # [B,1] -> [B]
            elif y.ndim == 2:  # [B,C] logits
                if num_classes is None:
                    num_classes = y.shape[-1]
                out_score_t = logits_to_score(y, int(num_classes))
            else:
                out_score_t = y  # 回归 [B]

        score_batches.append(out_score_t.detach().to("cpu", dtype=torch.float32).numpy())

        # 需要时，收集 pred_cls
        if return_pred_cls:
            cls_t = None
            if isinstance(y, dict) and ("logits" in y):
                cls_t = y["logits"].argmax(dim=-1)
            elif isinstance(y, torch.Tensor) and y.ndim == 2 and y.shape[-1] > 1:
                cls_t = y.argmax(dim=-1)
            if cls_t is not None:
                cls_batches.append(cls_t.detach().to("cpu").numpy())
            else:
                # 没有分类头：随后返回 None
                pass

    if was_training:
        model.train()

    scores = np.concatenate(score_batches, axis=0) if score_batches else np.empty((0,), dtype=np.float32)
    if not return_pred_cls:
        return scores

    pred_cls = np.concatenate(cls_batches, axis=0) if cls_batches else None
    return scores, pred_cls
