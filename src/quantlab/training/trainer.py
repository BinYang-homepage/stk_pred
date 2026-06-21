# quantlab/training/trainer.py
from __future__ import annotations
from typing import Dict, List, Tuple, Optional
from time import perf_counter
import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


# --------------------------- 小工具 ---------------------------
def _build_day_groups(meta: List[Tuple[str, str]]):
    from collections import defaultdict
    groups = defaultdict(list)
    for i, (_sym, d) in enumerate(meta):
        groups[d].append(i)
    return {k: np.asarray(v, dtype=np.int64) for k, v in groups.items()}

def _safe_mean(xs) -> float:
    return float(np.nanmean(xs)) if xs else float("nan")


# ---------- 按日期构造时间权重 ----------
def _build_time_weights(
    day_keys: List[str],
    halflife: float = 0.0,
    *,
    min_weight: float = 0.0,
    normalize_mean_to_1: bool = True,
) -> Dict[str, float]:
    if halflife is None or float(halflife) <= 0.0:
        return {}
    uniq = list(pd.unique(pd.Series(day_keys)))
    pairs = [(d_str, pd.to_datetime(d_str, errors="coerce")) for d_str in uniq]
    pairs = [p for p in pairs if not pd.isna(p[1])]
    pairs.sort(key=lambda x: x[1])
    n = len(pairs)
    if n == 0:
        return {}
    lam = math.log(2.0) / float(halflife)
    pos = np.arange(n, dtype=np.float64)
    w_raw = np.exp((pos - (n - 1)) * lam)
    if min_weight is not None and min_weight > 0.0:
        w_raw = np.maximum(w_raw, float(min_weight))
    if normalize_mean_to_1:
        m = float(w_raw.mean()) if w_raw.size > 0 else 1.0
        if m > 0:
            w_raw = w_raw / m
    return {pairs[i][0]: float(w_raw[i]) for i in range(n)}


# --------------------------- 排序类损失 ---------------------------
def rankic_loss(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    px = pred - pred.mean()
    yx = y - y.mean()
    pstd = px.std() + 1e-8
    ystd = yx.std() + 1e-8
    corr = torch.mean((px / pstd) * (yx / ystd))
    return 1.0 - corr


def _pairwise_hinge_extreme(
    pred: torch.Tensor,
    y: torch.Tensor,
    *,
    k_max: int = 5,
    k_frac: float = 1/3,
    margin_scale: float = 0.0,
    hard_mining: bool = False,
    weight_by_y: bool = False,
) -> torch.Tensor:
    n = y.shape[0]
    if n < 5:
        return pred.new_tensor(0.0)
    k = int(min(k_max, max(1, math.floor(k_frac * n))))
    if k <= 0:
        return pred.new_tensor(0.0)

    _, idx_sorted = torch.sort(y, descending=True)
    top_idx = idx_sorted[:k]
    bot_idx = idx_sorted[-k:]

    p_top = pred[top_idx].unsqueeze(1)
    p_bot = pred[bot_idx].unsqueeze(0)
    diff = p_top - p_bot

    margin = float(margin_scale) * (y.std() + 1e-9)
    hinge = torch.clamp(margin - diff, min=0.0)

    if hard_mining:
        mask = (hinge > 0).float()
        if mask.sum() > 0:
            hinge = hinge * mask

    if weight_by_y:
        wt = (y[top_idx].abs().unsqueeze(1) + y[bot_idx].abs().unsqueeze(0))
        wt = wt / (wt.mean() + 1e-9)
        hinge = hinge * wt

    return hinge.mean()


def _pairwise_hinge_pred_guided(
    pred: torch.Tensor,
    y: torch.Tensor,
    *,
    k_max: int = 5,
    k_frac: float = 1/3,
    margin_scale: float = 0.0,
    hard_mining: bool = False,
    weight_by_y: bool = False,
    detach_pred: bool = True,
) -> torch.Tensor:
    n = y.shape[0]
    if n < 5:
        return pred.new_tensor(0.0)
    k = int(min(k_max, max(1, math.floor(k_frac * n))))
    if k <= 0:
        return pred.new_tensor(0.0)

    s = pred.detach() if detach_pred else pred
    _, idx_sorted = torch.sort(s, descending=True)
    top_idx = idx_sorted[:k]
    bot_idx = idx_sorted[-k:]

    p_top = pred[top_idx].unsqueeze(1)
    p_bot = pred[bot_idx].unsqueeze(0)
    p_diff = p_top - p_bot

    y_top = y[top_idx].unsqueeze(1)
    y_bot = y[bot_idx].unsqueeze(0)
    y_diff = y_top - y_bot
    t = torch.sign(y_diff)

    mask = (t != 0).float()
    if mask.sum() == 0:
        return pred.new_tensor(0.0)

    margin = float(margin_scale) * (y.std() + 1e-9)
    hinge = torch.relu(margin - t * p_diff)

    if weight_by_y:
        w = y_diff.abs() / (y_diff.abs().mean() + 1e-9)
        hinge = hinge * w

    if hard_mining:
        viol = (hinge > 0).float()
        if viol.sum() > 0:
            hinge = hinge * viol

    return (hinge * mask).sum() / (mask.sum() + 1e-9)


def _listwise_portfolio_loss(
    pred: torch.Tensor,
    y: torch.Tensor,
    *,
    tau: float = 0.15,
    k: Optional[int] = None,
    normalize_y: bool = True,
) -> torch.Tensor:
    n = y.shape[0]
    if n < 5:
        return pred.new_tensor(0.0)

    p = pred
    if k is not None and k > 0 and k < n:
        _, idx = torch.topk(p, k=k, dim=0, largest=True, sorted=False)
        p = p[idx]; y = y[idx]

    if normalize_y:
        y = (y - y.mean()) / (y.std() + 1e-9)

    w = torch.softmax(p / max(tau, 1e-6), dim=0)        # 投资权重
    loss = -torch.sum(w * y)                            # 负的“期望收益”
    return loss


# --------------------------- 分类辅助 ---------------------------
def _expected_score_from_logits(logits: torch.Tensor, num_classes: int) -> torch.Tensor:
    """
    将分类 logits 映射为连续“期望分数” ∈ [-1,1]：
        score = softmax(logits) · linspace(-1,1,C)
    """
    probs = torch.softmax(logits, dim=-1)                          # [B, C]
    grid = torch.linspace(-1.0, 1.0, steps=num_classes, device=logits.device)  # [C]
    return probs @ grid                                            # [B]


# --------------------------- 训练主函数 ---------------------------
def train_by_day(
    model: nn.Module,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    meta_tr: List[Tuple[str, str]],
    X_va: np.ndarray,
    y_va: np.ndarray,
    meta_va: List[Tuple[str, str]],
    train_cfg: Optional[Dict] = None,
    pair_cfg: Optional[Dict] = None,
    device: str = "cuda",
    *,
    # —— 新增：可选 symbol 与 分类标签
    symbol_ids_tr: Optional[np.ndarray] = None,
    symbol_ids_va: Optional[np.ndarray] = None,
    y_tr_cls: Optional[np.ndarray] = None,   # int64, 取值 0..C-1；无效标 -1
    y_va_cls: Optional[np.ndarray] = None,
) -> nn.Module:
    """
    以“交易日”为最小 batch 的训练方式（兼容 回归/分类/多任务）。
    损失结构：
        L = alpha_rankic * RankIC
          + alpha_pair   * Pairwise
          + gamma_list   * Listwise
          + mse_weight   * MSE(可选)
          + ce_weight    * CrossEntropy(分类头可选)
          + consis_w     * (1 - corr(reg, cls_score)) (当两头共存时)
    """
    # ---- 默认配置 ----
    train_cfg = dict({
        "epochs": 30,
        "lr": 1e-4,
        "weight_decay": 1e-5,
        "patience": 0,
        "alpha_rankic": 0.7,
        "clip_norm": 0.0,
        # 时间权重
        "time_decay_halflife": 0.0,
        "time_decay_min_weight": 0.0,
        "time_decay_normalize": True,
        "time_decay_apply_in_val": False,
        # 分类支
        "class_weights": None,        # e.g. [1.0,1.1,0.9]
        "label_smoothing": 0.0,
        # 多任务附加权重（未提供时按场景兜底）
        "mse_weight": None,           # None -> 如果有回归头则 0.0
        "ce_weight": None,            # None -> 如果有分类头且给了 y_cls 则 0.1，否则 0.0
        "consistency_weight": 0.05,   # 有双头时可生效；无则无效
    }, **(train_cfg or {}))

    pair_cfg = dict({
        # y-guided pairwise
        "alpha": 0.3,
        "k_max": 50,
        "k_frac": 1/3,
        "margin_scale": 0.0,
        "hard_mining": False,
        "weight_by_y": False,
        # pred-guided
        "beta_pred": 0.0,
        "pred_guided_type": "logistic",
        "pred_k_max": None,
        "pred_k_frac": None,
        "pred_margin_scale": 0.0,
        "pred_hard_mining": False,
        "pred_weight_by_y": False,
        "pred_detach": True,
        "pred_warmup_epochs": 0,
        # listwise
        "gamma_listwise": 0.0,
        "list_tau": 0.15,
        "list_k": None,
        "list_normalize_y": True,
    }, **(pair_cfg or {}))

    # 与 alpha_rankic 对齐
    if "alpha" in pair_cfg and pair_cfg["alpha"] is not None:
        alpha_pair = float(pair_cfg["alpha"])
        alpha_rankic = float(train_cfg["alpha_rankic"])
        if abs(alpha_rankic + alpha_pair - 1.0) > 1e-6:
            train_cfg["alpha_rankic"] = 1.0 - alpha_pair
    alpha_rankic = float(train_cfg["alpha_rankic"])
    alpha_pair = 1.0 - alpha_rankic

    beta_pred = float(pair_cfg.get("beta_pred", 0.0))
    pred_type = str(pair_cfg.get("pred_guided_type", "logistic")).lower()
    pred_k_max = int(pair_cfg["pred_k_max"]) if pair_cfg.get("pred_k_max") is not None else int(pair_cfg["k_max"])
    pred_k_frac = float(pair_cfg["pred_k_frac"]) if pair_cfg.get("pred_k_frac") is not None else float(pair_cfg["k_frac"])
    pred_margin_scale = float(pair_cfg.get("pred_margin_scale", 0.0))
    pred_hard_mining = bool(pair_cfg.get("pred_hard_mining", False))
    pred_weight_by_y = bool(pair_cfg.get("pred_weight_by_y", False))
    pred_detach = bool(pair_cfg.get("pred_detach", True))
    pred_warmup = int(pair_cfg.get("pred_warmup_epochs", 0))

    # listwise
    gamma_list = float(pair_cfg.get("gamma_listwise", 0.0))
    list_tau = float(pair_cfg.get("list_tau", 0.15))
    list_k = int(pair_cfg["list_k"]) if pair_cfg.get("list_k") is not None else None
    list_normy = bool(pair_cfg.get("list_normalize_y", True))

    # 设备 & 优化器
    use_cuda = torch.cuda.is_available() and str(device).lower().startswith("cuda")
    device = torch.device("cuda" if use_cuda else "cpu")
    model.to(device)
    opt = optim.Adam(model.parameters(), lr=float(train_cfg["lr"]), weight_decay=float(train_cfg["weight_decay"]))

    # 分组（按天）
    grp_tr = _build_day_groups(meta_tr)
    grp_va = _build_day_groups(meta_va)
    days_tr = list(grp_tr.keys())
    days_va = list(grp_va.keys())

    # 时间权重
    hl = float(train_cfg.get("time_decay_halflife", 0.0) or 0.0)
    w_tr = _build_time_weights(
        days_tr, hl,
        min_weight=float(train_cfg.get("time_decay_min_weight", 0.0) or 0.0),
        normalize_mean_to_1=bool(train_cfg.get("time_decay_normalize", True)),
    )
    apply_val_tw = bool(train_cfg.get("time_decay_apply_in_val", False))
    w_va = _build_time_weights(
        days_va, hl,
        min_weight=float(train_cfg.get("time_decay_min_weight", 0.0) or 0.0),
        normalize_mean_to_1=False
    ) if apply_val_tw else {k: 1.0 for k in days_va}

    # 早停
    patience = int(train_cfg.get("patience", 0))
    early_stop_enabled = patience > 0
    if early_stop_enabled:
        best_state, best_val, wait, best_epoch = None, float("inf"), 0, 0
    else:
        best_state = None

    # 分类的权重/平滑
    class_weights = train_cfg.get("class_weights", None)
    class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device) if class_weights is not None else None
    label_smoothing = float(train_cfg.get("label_smoothing", 0.0) or 0.0)

    # 多任务权重（按场景兜底）
    has_reg_head = hasattr(model, "reg_head") and (model.reg_head is not None)
    has_cls_head = hasattr(model, "cls_head") and (model.cls_head is not None)
    mse_weight = train_cfg.get("mse_weight", None)
    if mse_weight is None:
        mse_weight = 0.0 if has_reg_head else 0.0
    ce_weight = train_cfg.get("ce_weight", None)
    if ce_weight is None:
        ce_weight = 0.1 if (has_cls_head and (y_tr_cls is not None)) else 0.0
    consis_w = float(train_cfg.get("consistency_weight", 0.05) or 0.0)

    # 训练循环
    for ep in range(1, int(train_cfg["epochs"]) + 1):
        if use_cuda:
            torch.cuda.synchronize()
        t0 = perf_counter()

        # ---- Train ----
        model.train()
        np.random.shuffle(days_tr)
        tr_losses = []
        tr_rank_losses, tr_pair_losses, tr_pred_losses, tr_list_losses = [], [], [], []
        tr_mse_losses, tr_ce_losses, tr_con_losses = [], [], []
        tr_rows = 0

        use_pred_guided_this_ep = (beta_pred > 0.0) and (ep > pred_warmup)

        for d in days_tr:
            idxs = grp_tr[d]
            xb = torch.tensor(X_tr[idxs], dtype=torch.float32, device=device)
            yb = torch.tensor(y_tr[idxs], dtype=torch.float32, device=device).reshape(-1)
            sb = torch.tensor(symbol_ids_tr[idxs], dtype=torch.long, device=device) if (symbol_ids_tr is not None) else None
            yb_cls = torch.tensor(y_tr_cls[idxs], dtype=torch.long, device=device) if (y_tr_cls is not None) else None

            if xb.shape[0] < 5 or torch.isfinite(yb).sum() < 5:
                continue

            opt.zero_grad()
            out = model(xb, symbol_ids=sb)

            # 解析输出
            if isinstance(out, dict):
                pred_reg = out.get("reg", None)
                logits = out.get("logits", None)
            elif out.ndim == 2:  # [B,C]
                pred_reg, logits = None, out
            else:                # [B]
                pred_reg, logits = out, None

            # 供排序类损失使用的“连续打分”
            if pred_reg is not None:
                score = pred_reg
            elif logits is not None and hasattr(model, "num_classes") and model.num_classes:
                score = _expected_score_from_logits(logits, model.num_classes)
            else:
                score = yb  # 不该发生，仅兜底避免 crash

            # 排序类损失
            l_rank = rankic_loss(score, yb)
            l_pair = _pairwise_hinge_extreme(
                score, yb,
                k_max=int(pair_cfg["k_max"]),
                k_frac=float(pair_cfg["k_frac"]),
                margin_scale=float(pair_cfg["margin_scale"]),
                hard_mining=bool(pair_cfg["hard_mining"]),
                weight_by_y=bool(pair_cfg["weight_by_y"]),
            )
            if use_pred_guided_this_ep and (pred_reg is not None):
                if pred_type == "hinge":
                    l_pred = _pairwise_hinge_pred_guided(
                        pred_reg, yb,
                        k_max=pred_k_max, k_frac=pred_k_frac,
                        margin_scale=pred_margin_scale,
                        hard_mining=pred_hard_mining,
                        weight_by_y=pred_weight_by_y,
                        detach_pred=pred_detach,
                    )
                else:
                    # logistic 版本这里与 hinge 效果接近，简化为 hinge 以减少分支
                    l_pred = _pairwise_hinge_pred_guided(
                        pred_reg, yb,
                        k_max=pred_k_max, k_frac=pred_k_frac,
                        margin_scale=0.0,
                        hard_mining=pred_hard_mining,
                        weight_by_y=pred_weight_by_y,
                        detach_pred=pred_detach,
                    )
            else:
                l_pred = score.new_tensor(0.0)

            l_list = _listwise_portfolio_loss(score, yb, tau=list_tau, k=list_k, normalize_y=list_normy) if gamma_list > 0 else score.new_tensor(0.0)

            # 任务特定损失
            l_mse = pred_reg.new_tensor(0.0) if pred_reg is not None else score.new_tensor(0.0)
            if pred_reg is not None and mse_weight > 0.0:
                l_mse = F.mse_loss(pred_reg, yb)

            l_ce = score.new_tensor(0.0)
            if (logits is not None) and (yb_cls is not None) and (ce_weight > 0.0):
                # 忽略 y=-1
                loss_ce = F.cross_entropy(
                    logits, yb_cls,
                    weight=class_weights, ignore_index=-1,
                    label_smoothing=float(label_smoothing),
                    reduction="mean",
                )
                l_ce = loss_ce

            l_con = score.new_tensor(0.0)
            if (pred_reg is not None) and (logits is not None) and (consis_w > 0.0):
                s_cls = _expected_score_from_logits(logits, model.num_classes)
                pr = pred_reg - pred_reg.mean()
                ps = s_cls - s_cls.mean()
                corr = torch.mean((pr / (pr.std() + 1e-9)) * (ps / (ps.std() + 1e-9)))
                l_con = 1.0 - corr

            # 汇总
            loss = (
                alpha_rankic * l_rank +
                alpha_pair   * l_pair +
                float(beta_pred) * l_pred +
                float(gamma_list) * l_list +
                float(mse_weight) * l_mse +
                float(ce_weight)  * l_ce +
                float(consis_w)   * l_con
            )

            w = float(w_tr.get(d, 1.0))
            (loss * w).backward()

            clip_norm = float(train_cfg.get("clip_norm", 0.0))
            if clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)

            opt.step()

            tr_losses.append(float((loss * w).detach().cpu()))
            tr_rank_losses.append(float(l_rank.detach().cpu()))
            tr_pair_losses.append(float(l_pair.detach().cpu()))
            tr_pred_losses.append(float(l_pred.detach().cpu()))
            tr_list_losses.append(float(l_list.detach().cpu()))
            tr_mse_losses.append(float(l_mse.detach().cpu()))
            tr_ce_losses.append(float(l_ce.detach().cpu()))
            tr_con_losses.append(float(l_con.detach().cpu()))
            tr_rows += xb.shape[0]

        tr_mean = _safe_mean(tr_losses)

        # ---- Validation ----
        model.eval()
        va_losses = []
        va_rank_losses, va_pair_losses, va_pred_losses, va_list_losses = [], [], [], []
        va_mse_losses, va_ce_losses, va_con_losses = [], [], []
        va_rows = 0

        with torch.no_grad():
            for d in days_va:
                idxs = grp_va[d]
                xb = torch.tensor(X_va[idxs], dtype=torch.float32, device=device)
                yb = torch.tensor(y_va[idxs], dtype=torch.float32, device=device).reshape(-1)
                sb = torch.tensor(symbol_ids_va[idxs], dtype=torch.long, device=device) if (symbol_ids_va is not None) else None
                yb_cls = torch.tensor(y_va_cls[idxs], dtype=torch.long, device=device) if (y_va_cls is not None) else None

                if xb.shape[0] < 5 or torch.isfinite(yb).sum() < 5:
                    continue

                out = model(xb, symbol_ids=sb)
                if isinstance(out, dict):
                    pred_reg = out.get("reg", None)
                    logits = out.get("logits", None)
                elif out.ndim == 2:
                    pred_reg, logits = None, out
                else:
                    pred_reg, logits = out, None

                if pred_reg is not None:
                    score = pred_reg
                elif logits is not None and hasattr(model, "num_classes") and model.num_classes:
                    score = _expected_score_from_logits(logits, model.num_classes)
                else:
                    score = yb

                l_rank = rankic_loss(score, yb)
                l_pair = _pairwise_hinge_extreme(
                    score, yb,
                    k_max=int(pair_cfg["k_max"]),
                    k_frac=float(pair_cfg["k_frac"]),
                    margin_scale=float(pair_cfg["margin_scale"]),
                    hard_mining=bool(pair_cfg["hard_mining"]),
                    weight_by_y=bool(pair_cfg["weight_by_y"]),
                )

                if (beta_pred > 0.0) and (pred_reg is not None) and (ep > pred_warmup):
                    l_pred = _pairwise_hinge_pred_guided(
                        pred_reg, yb,
                        k_max=pred_k_max, k_frac=pred_k_frac,
                        margin_scale=pred_margin_scale,
                        hard_mining=pred_hard_mining,
                        weight_by_y=pred_weight_by_y,
                        detach_pred=pred_detach,
                    )
                else:
                    l_pred = score.new_tensor(0.0)

                l_list = _listwise_portfolio_loss(score, yb, tau=list_tau, k=list_k, normalize_y=list_normy) if gamma_list > 0 else score.new_tensor(0.0)

                l_mse = score.new_tensor(0.0)
                if pred_reg is not None and mse_weight > 0.0:
                    l_mse = F.mse_loss(pred_reg, yb)

                l_ce = score.new_tensor(0.0)
                if (logits is not None) and (yb_cls is not None) and (ce_weight > 0.0):
                    l_ce = F.cross_entropy(
                        logits, yb_cls, weight=class_weights, ignore_index=-1,
                        label_smoothing=float(label_smoothing), reduction="mean",
                    )

                l_con = score.new_tensor(0.0)
                if (pred_reg is not None) and (logits is not None) and (consis_w > 0.0):
                    s_cls = _expected_score_from_logits(logits, model.num_classes)
                    pr = pred_reg - pred_reg.mean()
                    ps = s_cls - s_cls.mean()
                    corr = torch.mean((pr / (pr.std() + 1e-9)) * (ps / (ps.std() + 1e-9)))
                    l_con = 1.0 - corr

                loss = (
                    alpha_rankic * l_rank +
                    alpha_pair   * l_pair +
                    float(beta_pred) * l_pred +
                    float(gamma_list) * l_list +
                    float(mse_weight) * l_mse +
                    float(ce_weight)  * l_ce +
                    float(consis_w)   * l_con
                )

                w = float(w_va.get(d, 1.0))
                va_losses.append(float((loss * w).detach().cpu()))
                va_rank_losses.append(float(l_rank.detach().cpu()))
                va_pair_losses.append(float(l_pair.detach().cpu()))
                va_pred_losses.append(float(l_pred.detach().cpu()))
                va_list_losses.append(float(l_list.detach().cpu()))
                va_mse_losses.append(float(l_mse.detach().cpu()))
                va_ce_losses.append(float(l_ce.detach().cpu()))
                va_con_losses.append(float(l_con.detach().cpu()))
                va_rows += xb.shape[0]

        va_mean = _safe_mean(va_losses)

        if use_cuda:
            torch.cuda.synchronize()
        ep_secs = perf_counter() - t0

        print(
            f"[Epoch {ep}] tr_loss={tr_mean:.6f}  va_loss={va_mean:.6f}  "
            f"tr(rank/pair/pred/list/mse/ce/con)={_safe_mean(tr_rank_losses):.6f}/{_safe_mean(tr_pair_losses):.6f}/{_safe_mean(tr_pred_losses):.6f}/{_safe_mean(tr_list_losses):.6f}/{_safe_mean(tr_mse_losses):.6f}/{_safe_mean(tr_ce_losses):.6f}/{_safe_mean(tr_con_losses):.6f}  "
            f"va(rank/pair/pred/list/mse/ce/con)={_safe_mean(va_rank_losses):.6f}/{_safe_mean(va_pair_losses):.6f}/{_safe_mean(va_pred_losses):.6f}/{_safe_mean(va_list_losses):.6f}/{_safe_mean(va_mse_losses):.6f}/{_safe_mean(va_ce_losses):.6f}/{_safe_mean(va_con_losses):.6f}  "
            f"time={ep_secs:.2f}s  rows(tr/va)={tr_rows}/{va_rows}"
        )

        # 早停
        if early_stop_enabled:
            if va_mean < best_val:
                best_val = va_mean
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_epoch = ep
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    print(f"Early stopping at epoch {ep}. Best @ epoch {best_epoch} (val={best_val:.6f}).")
                    if best_state is not None:
                        model.load_state_dict(best_state)
                    return model

    if early_stop_enabled and best_state is not None:
        model.load_state_dict(best_state)
        print(f"[Best] epoch={best_epoch}, val_loss={best_val:.6f}")
    else:
        print("[Info] Using last-epoch weights (no early stopping).")

    return model
