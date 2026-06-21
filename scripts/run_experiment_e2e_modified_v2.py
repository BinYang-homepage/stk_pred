#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
端到端选股收益损失函数实验脚本 - 优化版本
- 基于run_experiment_tradable.py
- 使用portfolio loss替代RankIC loss
- 支持Top-K、加权、夏普比率等组合损失类型
- 排除开盘涨停股票

=== 相对于run_experiment_e2e.py的优化 ===
1. 固定随机种子：每个round使用相同的固定种子(2025)，确保结果可重复
2. 模型保存功能：支持保存训练好的模型、标准化器和训练元数据
3. 输出目录优化：使用run_modified_时间戳命名，避免与原始脚本冲突
4. 内存管理优化：改进变量作用域，避免UnboundLocalError
5. 代码结构优化：移除重复的json导入，优化变量定义位置
6. 调试信息增强：添加训练样本日期范围等关键信息的输出
7. 兼容性改进：确保与预测脚本run_predict_e2e_fixed.py的完全一致性

主要用途：
- 验证训练样本和模型的一致性
- 为预测脚本提供可复现的基准模型
- 支持模型参数的完整保存和加载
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
import time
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
from quantlab.data import baostock_loader as dl
from quantlab.data.baostock_loader import fetch_and_cache_symbol, fetch_index_series
from quantlab.data.universe import list_universe_mainboard, drop_st_rows_by_daily_is_st

from quantlab.features.engine import compute_features
from quantlab.labels.targets import make_target_open_to_h_close_excess, make_target_open_to_h_close_absolute, winsorize_by_day, detect_t1_limit_up, make_daily_rank_bins_with_limit_up
from quantlab.preprocess.sequences import build_sequences

from quantlab.models.transformer_ts import TSTransformer
from quantlab.training.trainer import train_by_day
from quantlab.training.infer import predict_in_batches

from quantlab.backtest.topk_t1 import tplus1_topk_backtest_holdH, equal_weight_benchmark

from quantlab.report.plots import plot_cum_curves
from quantlab.report.summary import (
    compute_rank_ic_hit,
    compute_ic_series,
    daily_returns_from_nav,
    compute_performance,
    compute_long_short_series,
    write_round_report,
    write_overall_report,
)

# 共享流水线（训练/预测单一事实来源）。
# 这里同时把 add_tradability_features / make_daily_rank_bins / build_e2e_base_dates
# 导入到本模块命名空间，保持对 run_predict_e2e_modified_v2 的旧 import 兼容。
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
)

# =========================================================
# 端到端组合损失函数
# =========================================================
def portfolio_loss(
    pred: torch.Tensor,
    y: torch.Tensor,
    y_cls: torch.Tensor = None,
    pred_cls: torch.Tensor = None,
    loss_type: str = "topk",
    k: int = 10,
    num_classes: int = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    计算端到端选股收益损失（可微版本）。

    关键修复：旧实现用 ``torch.topk`` 硬选 + ``y.detach().requires_grad_(True)``，
    导致 portfolio 项对模型参数的梯度恒为 0（topk 选择不可微、且 y 与计算图断开），
    实际并未提供任何训练信号。

    现改为「soft top-k」：对有效股票的 pred 施加温度 softmax 得到组合权重 w，
    用 ``sum(w * y)`` 近似 Top-K 平均收益。w 依赖 pred → 对模型可微；
    temperature 越小越接近硬性 Top-K 选择（更尖锐），越大越平滑。
    """
    eps = 1e-8
    tau = max(float(temperature), 1e-6)

    def _valid_mask(use_pred_cls: bool) -> torch.Tensor:
        mask = torch.ones(pred.size(0), dtype=torch.bool, device=pred.device)
        if num_classes is not None:
            limit_up_class = num_classes - 1  # 涨停类别是最后一个类别
            # 过滤1：排除真实涨停股票（y_cls 为涨停类别）
            if y_cls is not None:
                mask = mask & (y_cls != limit_up_class)
            # 过滤2：排除预测涨停股票（pred_cls 为涨停类别）
            if use_pred_cls and pred_cls is not None:
                mask = mask & (pred_cls != limit_up_class)
        return mask

    def _soft_weights(valid_pred: torch.Tensor) -> torch.Tensor:
        """温度 softmax 组合权重；越小越接近 Top-K 硬选择。"""
        return torch.softmax(valid_pred / tau, dim=0)

    if loss_type == "topk":
        valid_mask = _valid_mask(use_pred_cls=True)
        if valid_mask.sum() == 0:
            return torch.tensor(0.01, device=pred.device, requires_grad=True)
        valid_pred = pred[valid_mask]
        valid_y = y[valid_mask]

        w = _soft_weights(valid_pred)                 # 对 pred 可微
        portfolio_return = torch.sum(w * valid_y)     # 近似 Top-K 平均收益
        return -portfolio_return                       # 最大化收益 = 最小化负收益

    elif loss_type == "weighted":
        # 加权组合收益损失（全体股票按 softmax 加权）
        weights = torch.softmax(pred / tau, dim=0)
        portfolio_return = torch.sum(weights * y)
        return -portfolio_return

    elif loss_type == "sharpe":
        # 夏普比率损失（soft 加权，可微），同样排除真实涨停股票
        valid_mask = _valid_mask(use_pred_cls=False)
        if valid_mask.sum() == 0:
            return torch.tensor(0.01, device=pred.device, requires_grad=True)
        valid_pred = pred[valid_mask]
        valid_y = y[valid_mask]

        w = _soft_weights(valid_pred)
        portfolio_return = torch.sum(w * valid_y)
        # 加权方差（对 pred 可微）
        portfolio_var = torch.sum(w * (valid_y - portfolio_return) ** 2)
        portfolio_risk = torch.sqrt(portfolio_var + eps)
        sharpe_ratio = portfolio_return / (portfolio_risk + eps)
        return -sharpe_ratio

    else:
        raise ValueError(f"不支持的组合损失类型: {loss_type}")

# =========================================================
# 端到端训练函数
# =========================================================
def train_by_day_e2e(
    model: TSTransformer,
    X_tr: torch.Tensor, y_tr: torch.Tensor, meta_tr: pd.DataFrame,
    X_va: torch.Tensor, y_va: torch.Tensor, meta_va: pd.DataFrame,
    train_cfg: Optional[Dict] = None, model_cfg: Optional[Dict] = None, pair_cfg: Optional[Dict] = None,
    device: str = "cpu",
    symbol_ids_tr: Optional[torch.Tensor] = None,
    symbol_ids_va: Optional[torch.Tensor] = None,
    y_tr_cls: Optional[torch.Tensor] = None,
    y_va_cls: Optional[torch.Tensor] = None,
) -> Tuple[TSTransformer, float, bool]:
    """
    端到端训练函数，使用portfolio loss替代RankIC loss
    """
    from quantlab.training.trainer import _build_day_groups, _safe_mean
    
    if train_cfg is None:
        train_cfg = {}
    if model_cfg is None:
        model_cfg = {}
    
    # 设置默认训练配置
    epochs = train_cfg.get("epochs", 20)
    lr = train_cfg.get("lr", 0.0005)
    weight_decay = train_cfg.get("weight_decay", 0.0001)
    patience = int(train_cfg.get("patience", -1))
    
    # 端到端损失配置
    loss_function_type = train_cfg.get("loss_function_type", "portfolio")
    portfolio_loss_type = train_cfg.get("portfolio_loss_type", "topk")
    portfolio_k = train_cfg.get("portfolio_k", 10)
    portfolio_tau = float(train_cfg.get("portfolio_tau", 1.0))  # soft top-k 温度
    
    # 其他损失权重
    ce_weight = train_cfg.get("ce_weight", 1.0)
    consistency_weight = train_cfg.get("consistency_weight", 0.1)
    
    # 获取类别数量
    num_classes = model_cfg.get("num_classes", None)
    
    print(f"[Debug] 端到端训练配置: epochs={epochs}, lr={lr}, patience={patience}")
    print(f"[Debug] Portfolio配置: type={portfolio_loss_type}, k={portfolio_k}")
    
    # 记录初始模型参数用于调试
    initial_params = []
    for param in model.parameters():
        initial_params.append(param.data.clone().to(device))
    
    # 构建日期组
    day_groups_tr = _build_day_groups(meta_tr)
    day_groups_va = _build_day_groups(meta_va)
    
    # 将模型移动到指定设备
    model = model.to(device)
    
    # 优化器
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # 早停机制（基于验证集的 portfolio 指标，取更小更好，且需 < 0 才计为有效改进）
    use_early_stop = patience is not None and patience > 0
    best_val_portfolio = None  # type: Optional[float]
    epochs_since_improve = 0
    best_state_dict = None
    
    model.train()
    total_days_tr = len(day_groups_tr)
    total_days_va = len(day_groups_va)
    print(f"[Debug] 训练交易日数: {total_days_tr}, 验证交易日数: {total_days_va}")
    
    for epoch in range(epochs):
        epoch_start_time = time.time()
        
        # 训练
        train_losses = []
        train_portfolio_losses = []
        train_rankic_losses = []
        train_ce_losses = []
        train_con_losses = []
        
        # 使用进度条显示训练进度
        from tqdm import tqdm
        day_progress = tqdm(
            day_groups_tr.items(), 
            total=total_days_tr,
            desc=f"Epoch {epoch+1}/{epochs}",
            unit="day",
            leave=True,
            ncols=120,
            dynamic_ncols=True
        )
        
        for day, indices in day_progress:
            
            Xb = torch.from_numpy(X_tr[indices]).to(device)
            yb = torch.from_numpy(y_tr[indices]).to(device)
            yb_cls = torch.from_numpy(y_tr_cls[indices]).to(device) if y_tr_cls is not None else None
            sidb = torch.from_numpy(symbol_ids_tr[indices]).to(device) if symbol_ids_tr is not None else None
            
            opt.zero_grad()
            
            # 前向传播
            if model.task == "regression":
                score = model(Xb, symbol_ids=sidb).squeeze(-1)
                logits = None
                pred_cls = None
            elif model.task == "multiclass":
                logits = model(Xb, symbol_ids=sidb)
                score = torch.softmax(logits, dim=-1)[:, -1]  # 取最后一个类别作为分数
                pred_cls = torch.argmax(logits, dim=-1)  # 获取预测类别
            else:  # "multi"
                out = model(Xb, symbol_ids=sidb)
                score = out["reg"]  # 使用回归输出作为分数
                logits = out["logits"]  # 获取分类logits
                pred_cls = torch.argmax(logits, dim=-1)  # 获取预测类别
            
            # 计算损失
            if loss_function_type == "portfolio":
                l_portfolio = portfolio_loss(score, yb, yb_cls, pred_cls, portfolio_loss_type, portfolio_k, num_classes, portfolio_tau)
                # 添加RankIC损失来改善排序
                l_rankic = 1.0 - torch.corrcoef(torch.stack([score, yb]))[0, 1]
                l_rankic = torch.clamp(l_rankic, 0.0, 2.0)
            else:
                # 使用RankIC损失（原始逻辑）
                l_portfolio = 1.0 - torch.corrcoef(torch.stack([score, yb]))[0, 1]
                l_portfolio = torch.clamp(l_portfolio, 0.0, 2.0)
                l_rankic = torch.tensor(0.0, device=device)
            
            # 其他损失
            l_ce = torch.tensor(0.0, device=device)
            l_con = torch.tensor(0.0, device=device)
            
            # 只有在multiclass/multi模式下且有logits时才计算CE损失
            if model.task in {"multiclass", "multi"} and yb_cls is not None and logits is not None:
                criterion_ce = torch.nn.CrossEntropyLoss()
                l_ce = criterion_ce(logits, yb_cls.long())
            
            # 汇总损失 - 支持多种损失组合
            portfolio_weight = train_cfg.get("portfolio_weight", 1.0)  # Portfolio损失权重
            rankic_weight = train_cfg.get("rankic_weight", 0.0)  # RankIC损失权重
            ce_weight = train_cfg.get("ce_weight", 1.0)  # CE损失权重
            consistency_weight = train_cfg.get("consistency_weight", 0.1)  # 一致性损失权重
            
            # 计算总损失
            total_loss = 0.0
            loss_components = []
            
            if portfolio_weight > 0:
                total_loss += portfolio_weight * l_portfolio
                loss_components.append(f"Portfolio({portfolio_weight:.2f}×{l_portfolio.item():.4f})")
            
            if rankic_weight > 0:
                total_loss += rankic_weight * l_rankic
                loss_components.append(f"RankIC({rankic_weight:.2f}×{l_rankic.item():.4f})")
            
            if ce_weight > 0 and l_ce.item() > 0:
                total_loss += ce_weight * l_ce
                loss_components.append(f"CE({ce_weight:.2f}×{l_ce.item():.4f})")
            
            if consistency_weight > 0:
                total_loss += consistency_weight * l_con
                loss_components.append(f"Consistency({consistency_weight:.2f}×{l_con.item():.4f})")
            
            loss = total_loss
            
            # 反向传播
            loss.backward()
            if float(train_cfg.get("clip_norm", 0.0)) > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["clip_norm"]))
            opt.step()
            
            train_losses.append(loss.item())
            train_portfolio_losses.append(l_portfolio.item())
            train_rankic_losses.append(l_rankic.item())
            train_ce_losses.append(l_ce.item())
            train_con_losses.append(l_con.item())
            
            # 进度条只显示进度，不显示损失信息（避免与epoch结束时重复）
        
        # 验证（支持无验证集的情况）
        if total_days_va > 0:
            model.eval()
            val_losses = []
            val_portfolio_losses = []
            val_rankic_losses = []
            val_ce_losses = []
            val_con_losses = []
            
            with torch.no_grad():
                val_day_count = 0
                for day, indices in day_groups_va.items():
                    val_day_count += 1
                    if val_day_count % 20 == 0:  # 每20个交易日显示一次进度
                        print(f"[Debug] Epoch {epoch+1}/{epochs}, 验证交易日 {val_day_count}/{total_days_va}")
                    
                    Xb = torch.from_numpy(X_va[indices]).to(device)
                    yb = torch.from_numpy(y_va[indices]).to(device)
                    yb_cls = torch.from_numpy(y_va_cls[indices]).to(device) if y_va_cls is not None else None
                    sidb = torch.from_numpy(symbol_ids_va[indices]).to(device) if symbol_ids_va is not None else None
                    
                    if model.task == "regression":
                        score = model(Xb, symbol_ids=sidb).squeeze(-1)
                        logits = None
                        pred_cls = None
                    elif model.task == "multiclass":
                        logits = model(Xb, symbol_ids=sidb)
                        score = torch.softmax(logits, dim=-1)[:, -1]
                        pred_cls = torch.argmax(logits, dim=-1)  # 获取预测类别
                    else:  # "multi"
                        out = model(Xb, symbol_ids=sidb)
                        score = out["reg"]  # 使用回归输出作为分数
                        logits = out["logits"]  # 获取分类logits
                        pred_cls = torch.argmax(logits, dim=-1)  # 获取预测类别
                    
                    if loss_function_type == "portfolio":
                        l_portfolio = portfolio_loss(score, yb, yb_cls, pred_cls, portfolio_loss_type, portfolio_k, num_classes, portfolio_tau)
                        # 添加RankIC损失来改善排序
                        l_rankic = 1.0 - torch.corrcoef(torch.stack([score, yb]))[0, 1]
                        l_rankic = torch.clamp(l_rankic, 0.0, 2.0)
                    else:
                        l_portfolio = 1.0 - torch.corrcoef(torch.stack([score, yb]))[0, 1]
                        l_portfolio = torch.clamp(l_portfolio, 0.0, 2.0)
                        l_rankic = torch.tensor(0.0, device=device)
                    
                    l_ce = torch.tensor(0.0, device=device)
                    l_con = torch.tensor(0.0, device=device)
                    
                    # 只有在multiclass/multi模式下且有logits时才计算CE损失
                    if model.task in {"multiclass", "multi"} and yb_cls is not None and logits is not None:
                        criterion_ce = torch.nn.CrossEntropyLoss()
                        l_ce = criterion_ce(logits, yb_cls.long())
                    
                    # 计算总损失（验证部分）
                    total_loss = 0.0
                    
                    if portfolio_weight > 0:
                        total_loss += portfolio_weight * l_portfolio
                    
                    if rankic_weight > 0:
                        total_loss += rankic_weight * l_rankic
                    
                    if ce_weight > 0 and l_ce.item() > 0:
                        total_loss += ce_weight * l_ce
                    
                    if consistency_weight > 0:
                        total_loss += consistency_weight * l_con
                    
                    loss = total_loss
                    
                    val_losses.append(loss.item())
                    val_portfolio_losses.append(l_portfolio.item())
                    val_rankic_losses.append(l_rankic.item())
                    val_ce_losses.append(l_ce.item())
                    val_con_losses.append(l_con.item())
            
            model.train()
        else:
            # 无验证集时，设置验证损失为0
            val_losses = [0.0]
            val_portfolio_losses = [0.0]
            val_rankic_losses = [0.0]
            val_ce_losses = [0.0]
            val_con_losses = [0.0]
        
        # 计算平均损失
        avg_train_loss = _safe_mean(train_losses)
        avg_train_portfolio = _safe_mean(train_portfolio_losses)
        avg_train_rankic = _safe_mean(train_rankic_losses)
        avg_train_ce = _safe_mean(train_ce_losses)
        avg_train_con = _safe_mean(train_con_losses)
        
        avg_val_loss = _safe_mean(val_losses)
        avg_val_portfolio = _safe_mean(val_portfolio_losses)
        avg_val_rankic = _safe_mean(val_rankic_losses)
        avg_val_ce = _safe_mean(val_ce_losses)
        avg_val_con = _safe_mean(val_con_losses)
        
        epoch_end_time = time.time()
        epoch_duration = epoch_end_time - epoch_start_time
        
        # 打印训练信息
        if total_days_va > 0:
            print(f"Epoch {epoch+1}/{epochs}: Train Loss = {avg_train_loss:.6f}, Val Loss = {avg_val_loss:.6f} (耗时: {epoch_duration:.2f}s)")
            print(f"  Portfolio: Train = {avg_train_portfolio:.6f}, Val = {avg_val_portfolio:.6f} | RankIC: Train = {avg_train_rankic:.6f}, Val = {avg_val_rankic:.6f} | CE: Train = {avg_train_ce:.6f}, Val = {avg_val_ce:.6f} | Consistency: Train = {avg_train_con:.6f}, Val = {avg_val_con:.6f}")
        else:
            print(f"Epoch {epoch+1}/{epochs}: Train Loss = {avg_train_loss:.6f} (耗时: {epoch_duration:.2f}s)")
            print(f"  Portfolio: {avg_train_portfolio:.6f} | RankIC: {avg_train_rankic:.6f} | CE: {avg_train_ce:.6f} | Consistency: {avg_train_con:.6f}")
        
        
        # 早停检查
        if use_early_stop and total_days_va > 0:
            current_metric = float(avg_val_portfolio)
            improved = False
            
            # 预热期：前3个epoch不参与最优模型选择
            warmup_epochs = 3
            if epoch >= warmup_epochs:
                # 预热期后，只有当Portfolio Val < 0时才进行最优模型选择
                if best_val_portfolio is None and current_metric < 0:
                    # 设置初始基准（预热期后且Portfolio Val < 0的第一个epoch）
                    best_val_portfolio = current_metric
                    improved = True
                    best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    epochs_since_improve = 0
                    print(f"[EarlyStop] Epoch {epoch+1}: 预热期后初始基准 Val-Portfolio={current_metric:.6f}，已保存当前模型")
                elif best_val_portfolio is not None:
                    # 已有基准，正常进行最优模型选择
                    if current_metric < best_val_portfolio:  # 更小更好
                        best_val_portfolio = current_metric
                        improved = True
                        best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        epochs_since_improve = 0
                        print(f"[EarlyStop] Epoch {epoch+1}: 新的最优 Val-Portfolio={current_metric:.6f}，已保存当前模型")
                    else:
                        epochs_since_improve += 1
                        print(f"[EarlyStop] Epoch {epoch+1}: 未改进({current_metric:.6f}), 距离耐心阈值剩余 {max(patience-epochs_since_improve,0)}")
                else:
                    # 预热期后但Portfolio Val >= 0，不设置基准
                    print(f"[EarlyStop] Epoch {epoch+1}: 预热期后但Portfolio Val({current_metric:.6f})>=0，不设置基准")
            else:
                # 预热期内，不保存模型，不进行早停计数
                print(f"[EarlyStop] Epoch {epoch+1}: 预热期内，Portfolio Val={current_metric:.6f}，不参与最优模型选择")
            
            # 早停计数条件：预热期后，一旦设置了初始基准，就开始早停计数
            if epoch >= warmup_epochs and best_val_portfolio is not None and best_val_portfolio < 0:
                # 预热期后且已设置初始基准且Portfolio Val < 0，进行早停计数
                if epochs_since_improve >= patience:
                    print(f"[EarlyStop] 触发早停：连续 {patience} 个epoch未取得有效改进")
                    break
            # 预热期内不进行早停计数
    
    # 恢复最佳模型（如启用早停且存在最佳快照）
    if use_early_stop and best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        print("[EarlyStop] 已恢复至验证集最优(Val-Portfolio最小)的模型参数")
    
    # 检查模型参数是否真的更新了
    param_changed = False
    for i, (initial_param, current_param) in enumerate(zip(initial_params, model.parameters())):
        if not torch.allclose(initial_param, current_param.data, atol=1e-6):
            param_changed = True
            break
    
    print(f"[Debug] 模型参数是否更新: {param_changed}")
    
    # 检查是否在预热期后达到了Portfolio Val < 0
    # 只有当best_val_portfolio不为None且小于0时，才表示在预热期后达到了Portfolio Val < 0
    valid_negative_portfolio = (best_val_portfolio is not None and best_val_portfolio < 0)
    
    return model, best_val_portfolio, valid_negative_portfolio

# =========================================================
# 固定 symbol -> id 映射
# =========================================================
def _load_symbol_id_map(C: dict, data_dir: str) -> dict[str, int]:
    """
    优先从 C['symbols']['map_path'] 读取，否则用 {data_dir}/symbol_map/sym2id.json。
    要求 JSON: { "sh.600000": 123, ... }；id 必须是非负整数且连续（或至少最大值+1作为 vocab）。
    """
    cfg_path = None
    if "symbols" in C and isinstance(C["symbols"], dict):
        cfg_path = C["symbols"].get("map_path")
    map_path = cfg_path or os.path.join(data_dir, "symbol_map", "sym2id.json")
    if not os.path.exists(map_path):
        raise FileNotFoundError(f"未找到 symbol 映射文件: {map_path}。请先运行 symbol_map.py 生成。")
    with open(map_path, "r", encoding="utf-8") as f:
        mp = json.load(f)
    mp_norm: Dict[str, int] = {}
    for k, v in mp.items():
        sk = str(k)
        iv = int(v)
        if iv < 0:
            raise ValueError(f"映射 id 不应为负数: {k}:{v}")
        mp_norm[sk] = iv
    tqdm.write(f"[Symbols] Loaded {len(mp_norm)} symbol ids from {map_path}")
    return mp_norm


def e2e_resolve_symbol_ids(
    meta_df: pd.DataFrame,
    C: dict,
    data_dir: str,
) -> Tuple[Optional[dict], Optional[np.ndarray]]:
    """
    为序列样本解析 symbol -> id；缺失代码则写回 sym2id.json（训练/预测与实验脚本行为一致）。
    meta_df 须含列 'symbol'，行顺序与 meta/y 一致。
    """
    use_symbol = bool(C.get("symbols", {}).get("use", False))
    if not use_symbol:
        tqdm.write("[Info] symbols.use=false，跳过 symbol 映射文件读取")
        return None, None
    sym2id = _load_symbol_id_map(C, data_dir)
    s = meta_df["symbol"]
    sid = s.map(lambda x: sym2id.get(str(x), None)).to_numpy()
    miss_mask = pd.isna(sid)
    if miss_mask.any():
        missing_syms = sorted(s.loc[miss_mask].unique().tolist())
        show = ", ".join([str(x) for x in missing_syms[:10]])
        tqdm.write(f"[Warn] symbol_to_id 映射缺失 {miss_mask.sum()} 条样本（约 {miss_mask.mean()*100:.2f}%）。")
        tqdm.write(f"[Warn] 示例缺失 symbol: {show} ...")
        tqdm.write(f"[Auto-Fix] 自动更新映射文件，添加 {len(missing_syms)} 个缺失的 symbol...")
        max_id = max(sym2id.values()) if sym2id else 0
        for i, sym in enumerate(missing_syms):
            sym2id[str(sym)] = max_id + 1 + i
        cfg_path = None
        if "symbols" in C and isinstance(C["symbols"], dict):
            cfg_path = C["symbols"].get("map_path")
        map_path = cfg_path or os.path.join(data_dir, "symbol_map", "sym2id.json")
        os.makedirs(os.path.dirname(map_path), exist_ok=True)
        sym2id_sorted = {"<UNK>": 0} if "<UNK>" in sym2id else {}
        for k in sorted([k for k in sym2id.keys() if k != "<UNK>"]):
            sym2id_sorted[k] = sym2id[k]
        if "<UNK>" not in sym2id_sorted:
            sym2id_sorted["<UNK>"] = 0
        with open(map_path, "w", encoding="utf-8") as f:
            json.dump(sym2id_sorted, f, ensure_ascii=False, indent=2)
        tqdm.write(f"[Auto-Fix] 已更新映射文件: {map_path}")
        tqdm.write(f"[Auto-Fix] 映射总数: {len(sym2id_sorted)-1} 个股票（不含<UNK>）")
        sid = s.map(lambda x: sym2id.get(str(x), None)).to_numpy()
        miss_mask = pd.isna(sid)
        if miss_mask.any():
            raise RuntimeError(f"更新映射后仍有 {miss_mask.sum()} 条样本缺失映射，请检查代码。")
    return sym2id, sid.astype(np.int64)


# =========================================================
# 序列缓存（X, y, meta, price）
# =========================================================
def _sorted_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

def _fingerprint_cfg(*, start_date, end_date, index_code, drop_st, universe_max,
                     seq_len, horizon, feature_groups, winsor_cfg, data_source, limit_up_cfg=None):
    key = {
        "start_date": start_date,
        "end_date": end_date,
        "index_code": index_code,
        "drop_st": bool(drop_st),
        "universe_max": universe_max if universe_max is not None else "all",
        "seq_len": int(seq_len),
        "horizon": int(horizon),
        "feature_groups": feature_groups or {},
        "winsor": winsor_cfg or {},
        "data_source": data_source,
        "limit_up_cfg": limit_up_cfg or {},
        "label_type": "absolute",  # 添加标签类型标识，区分绝对收益和相对收益
        # ST：按日 isST 剔行（True）或保留 ST 日（False）；与旧版「简称快照剔代码」区分缓存
        "st_rows_policy": "drop_daily_is_st" if drop_st else "keep",
    }
    s = _sorted_json(key)
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:12], key

def _auto_seq_tag(short_fp: str, seq_len: int, horizon: int) -> str:
    return f"SEQ_L{seq_len}_H{horizon}_{short_fp}"

def _seq_cache_paths(cache_root: str):
    return {
        "info":  os.path.join(cache_root, "info.json"),
        "X":     os.path.join(cache_root, "X.npy"),
        "y":     os.path.join(cache_root, "y.npy"),
        "meta":  os.path.join(cache_root, "meta.csv"),
        "price": os.path.join(cache_root, "price_used.csv"),
    }

def _try_load_sequence_cache(cache_root: str):
    paths = _seq_cache_paths(cache_root)
    if not (os.path.exists(paths["info"]) and os.path.exists(paths["X"]) and
            os.path.exists(paths["y"]) and os.path.exists(paths["meta"])):
        return None
    try:
        with open(paths["info"], "r", encoding="utf-8") as f:
            info = json.load(f)
        X = np.load(paths["X"])
        y = np.load(paths["y"])
        meta_df = pd.read_csv(paths["meta"])
        if not {"symbol", "date"}.issubset(set(meta_df.columns)):
            raise RuntimeError("meta.csv 缺少必需列(symbol,date)")
        meta = list(zip(meta_df["symbol"].astype(str).tolist(),
                        pd.to_datetime(meta_df["date"]).dt.strftime("%Y-%m-%d").tolist()))
        price_df = None
        if os.path.exists(paths["price"]):
            price_df = pd.read_csv(paths["price"])
            price_df["date"] = pd.to_datetime(price_df["date"])
        return {"X": X, "y": y, "meta": meta, "info": info, "price_df": price_df, "paths": paths}
    except Exception as e:
        tqdm.write(f"[Cache] 读取缓存失败：{e}")
        return None

def _save_sequence_cache(cache_root: str, *, X, y, meta, price_df, info: dict, overwrite: bool):
    import shutil
    
    paths = _seq_cache_paths(cache_root)
    ensure_dir(cache_root)
    if (not overwrite) and os.path.exists(paths["info"]):
        tqdm.write(f"[Cache] 已存在：{cache_root}（overwrite=False），跳过写入。")
        return
    
    # 检查磁盘空间
    try:
        # 估算所需空间（字节）
        X_size = X.nbytes
        y_size = y.nbytes
        total_size = X_size + y_size + 100 * 1024 * 1024  # 额外100MB缓冲
        
        # 获取可用磁盘空间
        free_space = shutil.disk_usage(cache_root).free
        
        tqdm.write(f"[Cache] 数据大小: X={X_size/1024**3:.2f}GB, y={y_size/1024**3:.2f}GB")
        tqdm.write(f"[Cache] 可用磁盘空间: {free_space/1024**3:.2f}GB")
        
        if total_size > free_space:
            tqdm.write(f"[Cache] 警告：磁盘空间不足！需要 {total_size/1024**3:.2f}GB，可用 {free_space/1024**3:.2f}GB")
            tqdm.write(f"[Cache] 跳过序列缓存保存，继续执行...")
            return
            
    except Exception as e:
        tqdm.write(f"[Cache] 磁盘空间检查失败: {e}")
        tqdm.write(f"[Cache] 继续尝试保存...")
    
    try:
        np.save(paths["X"], X)
        np.save(paths["y"], y)
        meta_df = pd.DataFrame({"symbol": [m[0] for m in meta], "date": [m[1] for m in meta]})
        meta_df.to_csv(paths["meta"], index=False)
        if price_df is not None and len(price_df) > 0:
            price_df.to_csv(paths["price"], index=False)
        with open(paths["info"], "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=2)
        tqdm.write(f"[Cache] 已写入序列缓存：{cache_root}")
    except OSError as e:
        tqdm.write(f"[Cache] 保存失败（可能是磁盘空间不足）: {e}")
        tqdm.write(f"[Cache] 跳过序列缓存保存，继续执行...")
    except Exception as e:
        tqdm.write(f"[Cache] 保存失败: {e}")
        tqdm.write(f"[Cache] 跳过序列缓存保存，继续执行...")

# =========================================================
# 选股过滤信息报告
# =========================================================
def create_stock_selection_report(val_df_filtered, trades_df, limit_up_filter_stats, 
                                 backtest_stats, trade_stats, config, output_dir):
    """
    创建选股过滤信息报告
    
    Args:
        val_df_filtered: 过滤后的验证数据
        trades_df: 交易记录
        limit_up_filter_stats: 涨停过滤统计
        backtest_stats: 回测统计
        trade_stats: 交易统计
        config: 配置信息
        output_dir: 输出目录
    """
    from datetime import datetime
    
    # 创建详细的选股过滤报告
    report = {
        "report_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "summary": {
            "total_candidates": backtest_stats["total_candidates"],
            "unique_dates": backtest_stats["unique_dates"],
            "avg_candidates_per_date": backtest_stats["avg_candidates_per_date"],
            "total_trades": trade_stats["total_trades"],
            "buy_trades": trade_stats["buy_trades"],
            "avg_stocks_per_day": trade_stats["avg_stocks_per_day"],
            "days_with_less_than_target": trade_stats["days_with_less_than_target"],
            "target_k": config.get("top_k", 2)
        },
        "limit_up_filtering": limit_up_filter_stats,
        "daily_selection_details": {},
        "config": {
            "top_k": config.get("top_k"),
            "vol_floor": config.get("vol_floor"),
            "max_participation": config.get("max_participation"),
            "drop_st": config.get("drop_st"),
            "fee_bp": config.get("fee_bp"),
            "slip_bp": config.get("slip_bp")
        }
    }
    
    # 按日期分析选股情况
    if len(trades_df) > 0:
        buy_trades = trades_df[trades_df["side"] == "BUY"]
        daily_trades = buy_trades.groupby("date").agg({
            "symbol": ["count", "first", "last"],
            "amount": "sum"
        }).round(2)
        
        for date, row in daily_trades.iterrows():
            date_str = str(date)[:10]
            selected_stocks = buy_trades[buy_trades["date"] == date]["symbol"].tolist()
            
            # 获取当日候选股票
            daily_candidates = val_df_filtered[pd.to_datetime(val_df_filtered["date"]).dt.date == pd.to_datetime(date).date()]
            
            report["daily_selection_details"][date_str] = {
                "candidates_count": len(daily_candidates),
                "selected_count": row[("symbol", "count")],
                "selected_stocks": selected_stocks,
                "total_amount": row[("amount", "sum")],
                "limit_up_excluded": limit_up_filter_stats.get(date_str, {}).get("limit_up_excluded", 0),
                "candidates_before_limit_up": limit_up_filter_stats.get(date_str, {}).get("candidates_before", 0)
            }
    
    # 转换numpy类型为Python原生类型
    def convert_numpy_types(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: convert_numpy_types(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy_types(item) for item in obj]
        else:
            return obj
    
    # 转换报告数据
    report_clean = convert_numpy_types(report)
    
    # 保存报告
    report_path = os.path.join(output_dir, "stock_selection_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_clean, f, ensure_ascii=False, indent=2)
    
    # 创建可读的Markdown报告
    md_report_path = os.path.join(output_dir, "stock_selection_report.md")
    create_markdown_report(report, md_report_path)

def create_markdown_report(report_data, output_path):
    """
    创建Markdown格式的选股报告
    """
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"# 选股过滤信息报告\n\n")
        f.write(f"**生成时间**: {report_data['report_time']}\n\n")
        
        # 总体统计
        summary = report_data["summary"]
        f.write(f"## 总体统计\n\n")
        f.write(f"- **总候选股票数**: {summary['total_candidates']}只\n")
        f.write(f"- **交易日期数**: {summary['unique_dates']}天\n")
        f.write(f"- **平均每日候选**: {summary['avg_candidates_per_date']:.1f}只\n")
        f.write(f"- **总交易次数**: {summary['total_trades']}次\n")
        f.write(f"- **买入次数**: {summary['buy_trades']}次\n")
        f.write(f"- **平均每日选股**: {summary['avg_stocks_per_day']:.1f}只（目标{summary['target_k']}只）\n")
        f.write(f"- **选股不足天数**: {summary['days_with_less_than_target']}天\n\n")
        
        # 配置参数
        config = report_data["config"]
        f.write(f"## 配置参数\n\n")
        f.write(f"- **目标选股数量**: {config['top_k']}只\n")
        f.write(f"- **成交量地板**: {float(config['vol_floor']):,.0f}股/日\n")
        f.write(f"- **最大参与率**: {float(config['max_participation'])*100:.1f}%\n")
        f.write(f"- **排除ST股票**: {config['drop_st']}\n")
        f.write(f"- **手续费率**: {config['fee_bp']}bp\n")
        f.write(f"- **滑点**: {config['slip_bp']}bp\n\n")
        
        # 涨停过滤统计
        limit_up_summary = report_data["limit_up_filtering"].get("_summary", {})
        f.write(f"## 涨停过滤统计\n\n")
        f.write(f"- **涨停过滤启用**: {not limit_up_summary.get('limit_up_filter_enabled', True)}\n")
        f.write(f"- **总排除涨停股票**: {limit_up_summary.get('total_limit_up_excluded', 0)}只\n")
        f.write(f"- **分析日期数**: {limit_up_summary.get('total_dates', 0)}天\n\n")
        
        # 每日详情
        f.write(f"## 每日选股详情\n\n")
        f.write(f"| 日期 | 候选股票 | 涨停排除 | 实际选股 | 选股不足 | 选中股票 |\n")
        f.write(f"|------|----------|----------|----------|----------|----------|\n")
        
        daily_details = report_data["daily_selection_details"]
        for date in sorted(daily_details.keys()):
            detail = daily_details[date]
            limit_up_excluded = detail.get("limit_up_excluded", 0)
            candidates_before = detail.get("candidates_before_limit_up", detail["candidates_count"])
            selected_count = detail["selected_count"]
            target_k = report_data["summary"]["target_k"]
            insufficient = "是" if selected_count < target_k else "否"
            selected_stocks = ", ".join(detail["selected_stocks"][:3])  # 只显示前3只
            if len(detail["selected_stocks"]) > 3:
                selected_stocks += "..."
            
            f.write(f"| {date} | {candidates_before} | {limit_up_excluded} | {selected_count} | {insufficient} | {selected_stocks} |\n")
        
        f.write(f"\n## 选股不足分析\n\n")
        
        # 统计选股不足的情况
        insufficient_days = []
        for date, detail in daily_details.items():
            if detail["selected_count"] < report_data["summary"]["target_k"]:
                insufficient_days.append({
                    "date": date,
                    "candidates": detail["candidates_count"],
                    "limit_up_excluded": detail.get("limit_up_excluded", 0),
                    "selected": detail["selected_count"]
                })
        
        if insufficient_days:
            f.write(f"以下{len(insufficient_days)}天选股数量不足：\n\n")
            for day in insufficient_days:
                f.write(f"- **{day['date']}**: 候选{day['candidates']}只，排除涨停{day['limit_up_excluded']}只，实际选股{day['selected']}只\n")
        else:
            f.write(f"所有交易日都达到了目标选股数量。\n")

# =========================================================
# 主流程
# =========================================================
def run_experiment(cfg_path: str):
    # 1) 配置/随机种子/目录
    with open(cfg_path, "r", encoding="utf-8") as f:
        C = yaml.safe_load(f)

    # 设置随机种子
    set_global_seed(C.get("seed", 2025))
    tqdm.write(f"[Seed] 使用种子: {C.get('seed', 2025)}")
    
    # 记录最佳模型（Portfolio Val最小的模型）
    best_portfolio_val = float('inf')  # 初始化为无穷大
    best_model = None
    best_round_id = None

    data_dir = C["paths"]["data_dir"]
    results_dir = C["paths"]["results_dir"]
    ensure_dir(data_dir); ensure_dir(results_dir)

    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(results_dir, f"run_modified_{ts_tag}")
    ensure_dir(run_dir)
    dump_config_used(C, run_dir)

    # 2) 市场/窗口
    start_date   = C["market"]["start_date"]
    end_date_cfg = C["market"].get("end_date")
    index_code   = C["market"]["index_code"]
    drop_st      = bool(C["market"].get("drop_st", True))
    st_rows_policy = "drop_daily_is_st" if drop_st else "keep"  # 与序列缓存 / 指纹一致
    universe_max = C["market"].get("universe_max")

    # 特征/标签/序列
    f_window    = int(C["features"]["window"])
    seq_len     = int(C["features"].get("seq_len", 30))
    feature_groups = C["features"].get("groups", {})
    winsor_cfg  = C["labels"].get("winsor", {"enable": True, "p_low": 0.01, "p_high": 0.99, "min_n": 100})
    horizon     = int(C["labels"]["horizon"])

    # 回测 & 训练
    bt_cfg        = dict(C["backtest"])
    bt_cfg["hold_days"] = horizon  # 使用horizon值作为持有天数，确保与标签预测窗口一致
    model_cfg     = dict(C["model"])
    train_cfg     = dict(C["train"])
    pair_cfg      = dict(C.get("pairwise", {}))

    # ===== 序列缓存配置 =====
    seq_cache_cfg = dict(C.get("sequence_cache", {}) or {})
    seq_cache_enable    = bool(seq_cache_cfg.get("enable", False))
    seq_cache_dir       = seq_cache_cfg.get("dir", os.path.join(results_dir, "_seq_cache"))
    seq_cache_tag_user  = seq_cache_cfg.get("tag")
    seq_cache_overwrite = bool(seq_cache_cfg.get("overwrite", False))
    seq_cache_force_regen = bool(seq_cache_cfg.get("force_regen", False))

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

    # 3) 配置下载器 + Baostock 登录
    dl.configure(data_source=ds_name, tushare_token=ts_token)
    need_bs_logout = False
    if ds_name == "baostock":
        import baostock as bs
        lg = bs.login()
        assert lg.error_code == "0", f"baostock 登录失败: {lg.error_msg}"
        need_bs_logout = True

    # 4) 统一收尾 end_date
    end_date = resolve_end_date(
        start_date=start_date, end_date_cfg=end_date_cfg, data_source_cfg=C.get("data_source", {})
    )
    if pd.to_datetime(end_date) < pd.to_datetime(start_date):
        end_date = start_date
    tqdm.write(f"[Stage] 数据区间: {start_date} ~ {end_date}  (data_source={ds_name})")

    # >>> 缓存指纹
    limit_up_cfg = C.get("labels", {}).get("limit_up_detection", {})
    short_fp, fp_key = _fingerprint_cfg(
            start_date=start_date, end_date=end_date, index_code=index_code, drop_st=drop_st, universe_max=universe_max,
            seq_len=seq_len, horizon=horizon, feature_groups=feature_groups, winsor_cfg=winsor_cfg, data_source=ds_name,
            limit_up_cfg=limit_up_cfg
    )
    auto_tag = _auto_seq_tag(short_fp, seq_len, horizon)
    seq_tag  = str(seq_cache_tag_user or auto_tag)
    cache_root = os.path.join(seq_cache_dir, seq_tag)

    # 5~11) 可能从缓存加载 X,y,meta,price；否则走正常流程并写缓存
    X = y = meta = None
    price_df: Optional[pd.DataFrame] = None

    # 特征列定义统一来自 quantlab.pipeline.e2e（训练/预测单一事实来源）

    if seq_cache_enable and (not seq_cache_force_regen):
        loaded = _try_load_sequence_cache(cache_root)
        if loaded is not None:
            info = loaded["info"]
            ok = (
                int(info.get("seq_len", -1)) == seq_len and
                int(info.get("horizon", -1)) == horizon and
                info.get("data_source") == ds_name and
                info.get("index_code") == index_code and
                info.get("start_date") == start_date and
                info.get("end_date") == end_date and
                info.get("winsor") == winsor_cfg and
                info.get("limit_up_cfg") == limit_up_cfg and
                info.get("feature_groups") == feature_groups and
                info.get("st_rows_policy") == st_rows_policy
            )
            if ok:
                X, y, meta = loaded["X"], loaded["y"], loaded["meta"]
                price_df = loaded.get("price_df", None)
                # 从缓存信息中获取seq_cols
                seq_cols = info.get("seq_cols", [])
                tqdm.write(f"[Cache] 已加载序列缓存：{cache_root}  X.shape={getattr(X,'shape',None)}")
            else:
                tqdm.write("[Cache] 命中但配置不一致，忽略缓存。")

    if X is None or y is None or meta is None:
        # 5) 股票池
        tqdm.write("[Stage] 拉取股票池（主板A，区间覆盖）")
        codes = list_universe_mainboard(
            universe_max, start_date, data_dir, end_date=end_date,
            data_source=ds_name, tushare_token=ts_token
        )
        if not codes:
            raise RuntimeError("universe 为空，请检查数据/网络")
        tqdm.write(f"[Universe] 原始股票池: {len(codes)} codes")
        if drop_st:
            tqdm.write(
                "[Stage] market.drop_st=true：合并日线后按 isST 剔除 ST 日（时点一致）；"
                "不再用简称快照整只剔代码"
            )
        else:
            tqdm.write(
                "[Stage] market.drop_st=false：保留 *ST 日行情；标签仍可按 T+1 isST 置 NaN，回测仍受 drop_st 控制下单"
            )

        # 6) 下载/缓存个股（跨代码进度条）
        if ds_name == "tushare":
            dl.reset_st_tag_failures()
        frames = []
        for code in tqdm(codes, desc="Fetch symbols", unit="stk", dynamic_ncols=True, mininterval=0.2):
            df = fetch_and_cache_symbol(code, start_date, end_date, data_dir, force_refresh=False)
            if df is None or df.empty:
                continue
            df = df[df["date"] >= pd.to_datetime(start_date)].copy()
            frames.append(df)
        if not frames:
            raise RuntimeError("下载失败：未获得任何个股数据")
        if ds_name == "tushare":
            _st_fail = dl.get_st_tag_failures()
            if _st_fail:
                tqdm.write(
                    f"[ST][Warning] {len(_st_fail)} 只股票 stock_st 获取失败、isST 被置 0，"
                    f"可能误纳入 ST 票（样例: {_st_fail[:10]}）"
                )
        raw_df = pd.concat(frames, ignore_index=True).sort_values(["code", "date"]).reset_index(drop=True)
        if drop_st:
            raw_df, n_st_rows = drop_st_rows_by_daily_is_st(raw_df)
            if n_st_rows:
                tqdm.write(f"[ST] 按日剔除 isST=1 行: {n_st_rows}，剩余 {len(raw_df)} 行")
            elif "isST" not in raw_df.columns:
                tqdm.write("[ST][Warning] 无 isST 列，无法按日剔除 ST 日；请检查数据源日线是否含 isST")

        # 7) 指数
        index_df = fetch_index_series(index_code, start_date, end_date, data_dir)

        # 8~9) 特征 & 标签 & 价格表（与预测共用同一口径）
        tqdm.write("[Stage] 计算特征 & 标签")
        feat_df, price_df = build_feature_table(
            raw_df,
            feature_groups=feature_groups,
            f_window=f_window,
            index_df=index_df,
            horizon=horizon,
            winsor_cfg=winsor_cfg,
            with_label=True,
            progress=True,
            pbar_position=0,
        )

        # 检查is_tradable字段的分布
        if "is_tradable" in price_df.columns:
            tradable_counts = price_df["is_tradable"].value_counts()
            tqdm.write(f"[Debug] price_df中is_tradable分布: {dict(tradable_counts)}")
            if len(tradable_counts) > 0 and tradable_counts.get(1, 0) == 0:
                tqdm.write(f"[Warning] price_df中所有股票的is_tradable都是0，可能导致没有交易！")

        # 10) 选择训练特征列（存在即取）
        seq_cols = select_seq_cols(feat_df)

        # 11) 构建序列样本
        tqdm.write("[Stage] 构建序列样本")
        dfH = feat_df[["date","symbol"] + seq_cols + ["y"]].copy()
        X, y, meta = build_sequences(
            dfH, seq_cols, seq_len=seq_len, min_valid_ratio=0.75, progress=True, pbar_position=0, update_every=2000
        )
        if len(meta) == 0:
            raise RuntimeError("无可用序列样本，请检查数据/参数。")
        print(f"样本特征维度: {X.shape}")

        # 写缓存
        if seq_cache_enable:
            info = {
                "tag": seq_tag,
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "short_fp": short_fp,
                "fp_key": fp_key,
                "seq_len": int(seq_len),
                "horizon": int(horizon),
                "seq_cols": seq_cols,
                "data_source": ds_name,
                "index_code": index_code,
                "start_date": start_date,
                "end_date": end_date,
                "winsor": winsor_cfg,
                "limit_up_cfg": limit_up_cfg,
                "feature_groups": feature_groups,
                "st_rows_policy": st_rows_policy,
            }
            _save_sequence_cache(cache_root, X=X, y=y, meta=meta, price_df=price_df,
                                 info=info, overwrite=seq_cache_overwrite)

    # >>> 创建 meta_df（无论 use_symbol 是否为 True 都需要）
    meta_df = pd.DataFrame({
        "idx": list(range(len(meta))),
        "symbol": [m[0] for m in meta],
        "date": pd.to_datetime([m[1] for m in meta]),
    })
    
    # >>> 固定 sym-id（仅在 symbols.use=true 时处理）
    use_symbol = bool(C.get("symbols", {}).get("use", False))
    if use_symbol:
        sym2id, sid_all = e2e_resolve_symbol_ids(meta_df, C, data_dir)
        assert sym2id is not None and sid_all is not None
        vocab_size = max(sym2id.values()) + 1
    else:
        tqdm.write("[Info] symbols.use=false，跳过 symbol 映射文件读取")
        sym2id, sid_all = None, None
        vocab_size = None

    # >>> 生成 y_cls（同日横截面分桶），用于涨停检测和排除（训练/预测共用逻辑）
    task = str(model_cfg.get("task", "regression")).lower()
    num_classes = model_cfg.get("num_classes", None)
    if num_classes is not None and int(num_classes) >= 2:
        num_classes = int(num_classes)
    limit_up_cfg = C.get("labels", {}).get("limit_up_detection", {})
    y_cls_all = make_cls_labels(
        y, meta, price_df, num_classes=num_classes, limit_up_cfg=limit_up_cfg
    )

    # 日期窗口（与 build_e2e_base_dates / 预测训练分支一致）
    base_dates = build_e2e_base_dates(meta, y, C["windows"])
    tqdm.write(
        f"[Windows] 切窗日历 only_valid_y_dates={bool(C['windows'].get('only_valid_y_dates', True))}, "
        f"共 {len(base_dates)} 个交易日"
    )

    run_tag = f"H{horizon}_{ts_tag}"
    RUN_DIR = os.path.join(run_dir, run_tag)
    ensure_dir(RUN_DIR)

    # 预构建 date->indices
    _groups_raw = meta_df.groupby("date").indices  # keys are pandas.Timestamp
    groups = {np.datetime64(k, 'ns'): v for k, v in _groups_raw.items()}

    round_id = 0
    N = len(base_dates)
    train_days   = int(C["windows"]["train_days"])
    val_days     = int(C["windows"]["val_days"])
    test_days    = int(C["windows"]["test_days"])
    embargo_days = int(C["windows"]["embargo_days"])

    # 起点（可选）
    start_pos = 0
    train_start_date_cfg = C["windows"].get("train_start_date", None)
    if train_start_date_cfg:
        ts0 = pd.to_datetime(train_start_date_cfg)
        start_pos = 0 if pd.isna(ts0) else int(np.searchsorted(base_dates, np.datetime64(ts0), side="left"))
        if start_pos >= N:
            tqdm.write(f"[Warn] train_start_date={train_start_date_cfg} 晚于样本末尾，回退到 0。"); start_pos = 0
        if N > 0:
            actual_start = pd.to_datetime(base_dates[start_pos]).date()
            tqdm.write(f"[Windows] roll starts from train_start_date={train_start_date_cfg} -> first train day = {actual_start}")

    # 训练 + 验证 + 禁运 + 测试
    need = train_days + val_days + embargo_days + test_days
    if start_pos + need > N:
        first_day = pd.to_datetime(base_dates[start_pos]).date() if N > 0 else "N/A"
        raise RuntimeError(
            f"窗口不足：从 {first_day} 开始，无法构造 "
            f"Train({train_days}) + Val({val_days}) + Embargo({embargo_days}) + Test({test_days})."
            )

    # 估算轮次 - 修改为仅运行第一个round
    tmp, total_rounds = start_pos, 0
    while tmp + need <= N:
        total_rounds += 1
        tmp += test_days  # 修正：使用test_days而不是val_days
    # 恢复完整运行
    # total_rounds = 1
    rounds_pbar = tqdm(total=total_rounds, desc="Rolling windows (完整运行)", unit="round",
                       dynamic_ncols=True, mininterval=0.2)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    while True:
        pos_tr_s = start_pos
        pos_tr_e = pos_tr_s + train_days - 1
        pos_va_s = pos_tr_e + 1  # 验证集紧邻训练集，无间隔
        pos_va_e = pos_va_s + val_days - 1
        pos_te_s = pos_va_e + embargo_days + 1  # 测试集与验证集间隔embargo_days
        pos_te_e = pos_te_s + test_days - 1
        if pos_te_e >= N:
            break
        
        # 注释掉：恢复完整运行
        # if round_id >= 1:
        #     break

        train_start = pd.to_datetime(base_dates[pos_tr_s])
        train_end   = pd.to_datetime(base_dates[pos_tr_e])
        val_start   = pd.to_datetime(base_dates[pos_va_s])
        val_end     = pd.to_datetime(base_dates[pos_va_e])
        test_start  = pd.to_datetime(base_dates[pos_te_s])
        test_end    = pd.to_datetime(base_dates[pos_te_e])

        round_id += 1
        
        # 调试：显示窗口位置信息
        tqdm.write(f"[Debug] Round {round_id}: start_pos={start_pos}, pos_tr_s={pos_tr_s}, pos_tr_e={pos_tr_e}, pos_va_s={pos_va_s}, pos_va_e={pos_va_e}")
        ROUND_DIR = os.path.join(RUN_DIR, f"round_{round_id:02d}")
        ensure_dir(ROUND_DIR)

        rounds_pbar.set_postfix_str(
            f"Train {train_start.date()}~{train_end.date()} | Val {val_start.date()}~{val_end.date()} | Test {test_start.date()}~{test_end.date()}"
        )
        tqdm.write(
            f"\n[Round {round_id}] Train: {train_start.date()} ~ {train_end.date()} | "
            f"Val: {val_start.date()} ~ {val_end.date()} | Test: {test_start.date()} ~ {test_end.date()} (Val紧邻Train, Test间隔{embargo_days}d)"
        )

        # 拼接索引
        idx_tr = np.concatenate([groups[d] for d in base_dates[pos_tr_s:pos_tr_e+1]], axis=0)
        idx_va = np.concatenate([groups[d] for d in base_dates[pos_va_s:pos_va_e+1]], axis=0)
        idx_te = np.concatenate([groups[d] for d in base_dates[pos_te_s:pos_te_e+1]], axis=0)

        X_tr, y_tr = X[idx_tr], y[idx_tr]
        X_va, y_va = X[idx_va], y[idx_va]
        X_te, y_te = X[idx_te], y[idx_te]
        sid_tr = sid_all[idx_tr] if sid_all is not None else None
        sid_va = sid_all[idx_va] if sid_all is not None else None
        sid_te = sid_all[idx_te] if sid_all is not None else None
        meta_tr = [meta[i] for i in idx_tr]
        meta_va = [meta[i] for i in idx_va]
        meta_te = [meta[i] for i in idx_te]

        # 过滤 NaN y
        m1 = ~np.isnan(y_tr); X_tr, y_tr = X_tr[m1], y_tr[m1]; sid_tr = sid_tr[m1] if sid_tr is not None else None; meta_tr = [meta_tr[i] for i, v in enumerate(m1) if v]
        m2 = ~np.isnan(y_va); X_va, y_va = X_va[m2], y_va[m2]; sid_va = sid_va[m2] if sid_va is not None else None; meta_va = [meta_va[i] for i, v in enumerate(m2) if v]
        m3 = ~np.isnan(y_te); X_te, y_te = X_te[m3], y_te[m3]; sid_te = sid_te[m3] if sid_te is not None else None; meta_te = [meta_te[i] for i, v in enumerate(m3) if v]

        # 分类标签（如需要），同步过滤
        if y_cls_all is not None:
            y_tr_cls = y_cls_all[idx_tr][m1]
            y_va_cls = y_cls_all[idx_va][m2]
            y_te_cls = y_cls_all[idx_te][m3]
        else:
            y_tr_cls = None
            y_va_cls = None
            y_te_cls = None

        with open(os.path.join(ROUND_DIR, "window.txt"), "w", encoding="utf-8") as f:
            f.write(f"Train: {train_start} ~ {train_end}\n")
            f.write(f"Val  : {val_start} ~ {val_end}\n")
            f.write(f"Test : {test_start} ~ {test_end}\n")
            f.write(f"X_tr={len(X_tr)}, X_val={len(X_va)}, X_test={len(X_te)}\n")

        if len(X_tr) == 0 or len(X_va) == 0 or len(X_te) == 0:
            tqdm.write(f"[Skip] 本轮样本不足，跳过。X_tr={len(X_tr)}, X_va={len(X_va)}, X_te={len(X_te)}")
            start_pos += test_days
            rounds_pbar.update(1)
            continue

        # 标准化（Streaming）
        from quantlab.utils.scaling import StreamingStandardizer
        stdzr = StreamingStandardizer()
        stdzr.fit_windows(X_tr, chunk_rows=250_000)
        X_tr_s = stdzr.transform_windows(X_tr, chunk_rows=250_000)
        X_va_s = stdzr.transform_windows(X_va, chunk_rows=250_000)
        X_te_s = stdzr.transform_windows(X_te, chunk_rows=250_000)

        # 模型（为每个round设置固定种子以确保可重复性）
        torch.manual_seed(C.get("seed", 2025))  # 每个round使用相同的固定种子
        use_symbol = bool(C.get("symbols", {}).get("use", False))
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

        # —— 训练
        model, best_val_portfolio, valid_negative_portfolio = train_by_day_e2e(
            model,
            X_tr_s, y_tr, meta_tr,
            X_va_s, y_va, meta_va,
            train_cfg=train_cfg, model_cfg=model_cfg, pair_cfg=pair_cfg, device=("cuda" if torch.cuda.is_available() else "cpu"),
            symbol_ids_tr=(sid_tr if use_symbol else None),
            symbol_ids_va=(sid_va if use_symbol else None),
            y_tr_cls=y_tr_cls,  # 总是传递分类标签，用于排除涨停股票
            y_va_cls=y_va_cls,  # 总是传递分类标签，用于排除涨停股票
        )
        
        # 记录最佳模型（Portfolio Val最小的模型）
        if best_val_portfolio is not None and best_val_portfolio < best_portfolio_val:
            best_portfolio_val = best_val_portfolio
            best_model = model
            best_round_id = round_id
            tqdm.write(f"[Best] Round {round_id}: 更新最佳模型，Portfolio Val = {best_val_portfolio:.6f}")
        
        # 记录训练结果
        if valid_negative_portfolio:
            tqdm.write(f"[Result] Round {round_id}: 在预热期后发现Portfolio Val < 0 ({best_val_portfolio:.6f})")
        else:
            if best_val_portfolio is not None and best_val_portfolio < 0:
                tqdm.write(f"[Result] Round {round_id}: Portfolio Val < 0 ({best_val_portfolio:.6f}) 但在预热期内")
            else:
                portfolio_val_str = f"{best_val_portfolio:.6f}" if best_val_portfolio is not None else "None"
                tqdm.write(f"[Result] Round {round_id}: Portfolio Val >= 0 ({portfolio_val_str})")
        
        # 继续到下一个round

        # —— 注释掉模型保存操作（暂时不保存）
        # tqdm.write("[Stage] 保存模型...")
        # model_dir = os.path.join(run_dir, "saved_models")
        # ensure_dir(model_dir)
        # 
        # # 模型路径
        # model_path = os.path.join(model_dir, "model.pth")
        # scaler_path = os.path.join(model_dir, "scaler.npz")
        # meta_path = os.path.join(model_dir, "train_meta.json")
        # 
        # # 保存模型状态字典
        # torch.save(model.state_dict(), model_path)
        # 
        # # 保存标准化器
        # tqdm.write("[Stage] 保存标准化器...")
        # tqdm.write(f"[Debug] 标准化器参数大小: mean={stdzr.mean_.shape}, std={stdzr.std_.shape}")
        # tqdm.write(f"[Debug] 特征列数量: {len(seq_cols)}")
        # tqdm.write(f"[Debug] 开始保存到: {scaler_path}")
        # np.savez(
        #     scaler_path,
        #     mean=stdzr.mean_.astype(np.float32),
        #     std=stdzr.std_.astype(np.float32),
        #     eps=np.array([stdzr.eps], dtype=np.float32),
        #     seq_cols=np.array(seq_cols, dtype=object),
        #     seq_len=np.array([seq_len], dtype=np.int32),
        # )
        # tqdm.write("[Debug] 标准化器保存完成")
        # 
        # # 保存训练元数据
        # tqdm.write("[Stage] 保存训练元数据...")
        # tqdm.write(f"[Debug] 特征列数量: {len(seq_cols)}")
        # train_meta = {
        #     "seq_cols": seq_cols,
        #     "seq_len": seq_len,
        # }
        # tqdm.write(f"[Debug] 开始写入元数据到: {meta_path}")
        # with open(meta_path, "w", encoding="utf-8") as f:
        #     json.dump(train_meta, f, ensure_ascii=False, indent=2)
        # tqdm.write("[Debug] 训练元数据保存完成")
        # 
        # tqdm.write(f"[Success] 端到端模型训练完成并保存到: {model_dir}")

        # —— 验证推理（分批）
        tqdm.write("[Stage] 验证集推理")
        model.eval()  # 确保模型处于评估模式，与预测脚本保持一致
        with torch.no_grad():  # 与预测脚本保持一致，禁用梯度计算
            try:
                pred_out = predict_in_batches(
                    model, X_va_s,
                    device=("cuda" if torch.cuda.is_available() else "cpu"),
                    batch_size=8192,
                    progress=False, desc="Val Infer",
                    symbol_ids=(sid_va if use_symbol else None),
                    use_logits_as_score=False,  # 多任务时默认用回归头作为排序分
                    return_pred_cls=True,  # ← 新增：一并取出类别
                )
                pred, pred_cls = pred_out  # type: ignore
            except TypeError:
                # 兼容旧版 infer，只返回分数
                pred = predict_in_batches(
                    model, X_va_s,
                    device=("cuda" if torch.cuda.is_available() else "cpu"),
                    batch_size=8192,
                )
                pred_cls = None

        val_df = pd.DataFrame({
            "symbol": [m[0] for m in meta_va],
            "date": pd.to_datetime([m[1] for m in meta_va]),
            "pred": pred.astype(float),
            "y_true": y_va.astype(float),
        })
        # 如存在真实分类标签
        if y_va_cls is not None:
            val_df["y_cls"] = y_va_cls
            tqdm.write(f"[Debug] 已添加y_cls列，范围: {y_va_cls.min()} ~ {y_va_cls.max()}")
            # 添加开盘涨停标识：涨停为1，不涨停为0
            num_classes = model_cfg.get("num_classes", None)
            if num_classes is not None:
                limit_up_class = num_classes - 1  # 涨停类别是最后一个类别
                val_df["is_limit_up"] = (y_va_cls == limit_up_class).astype(int)
                tqdm.write(f"[Debug] 涨停类别ID: {limit_up_class}，涨停股票数: {val_df['is_limit_up'].sum()}")
            else:
                val_df["is_limit_up"] = 0  # 如果无法确定类别数，默认为0
        else:
            # 如果没有分类标签，默认所有股票都不是涨停
            val_df["is_limit_up"] = 0
            tqdm.write(f"[Debug] 未找到分类标签，所有股票is_limit_up设为0")

        # 如模型具备分类头，则写入 pred_cls（argmax）
        if pred_cls is not None and len(pred_cls) == len(pred):
            val_df["pred_cls"] = pred_cls.astype(int)
        

        # 输出真实类别统计
        if y_va_cls is not None:
            real_class_counts = pd.Series(y_va_cls).value_counts().sort_index()
            tqdm.write(f"[Label] 真实类别分布: {dict(real_class_counts)}")
            
            # 输出涨停股票统计
            if "is_limit_up" in val_df.columns:
                limit_up_count = val_df["is_limit_up"].sum()
                total_count = len(val_df)
                tqdm.write(f"[LimitUp] 开盘涨停股票: {limit_up_count}/{total_count} ({limit_up_count/total_count*100:.2f}%)")
        
        # 输出预测类别统计
        if pred_cls is not None:
            pred_class_counts = pd.Series(pred_cls).value_counts().sort_index()
            tqdm.write(f"[Label] 预测类别分布: {dict(pred_class_counts)}")

        # 按指定顺序排序：日期升序 -> 不涨停在前 -> 预测分数降序
        val_df = val_df.sort_values([
            "date",           # 1. 日期升序
            "is_limit_up",    # 2. 不涨停(0)在前，涨停(1)在后
            "pred"            # 3. 预测分数降序
        ], ascending=[True, True, False])
        
        val_df.to_csv(os.path.join(ROUND_DIR, "val_results.csv"), index=False)

        # —— 测试推理（分批）
        tqdm.write("[Stage] 测试集推理")
        with torch.no_grad():
            try:
                pred_out_te = predict_in_batches(
                    model, X_te_s,
                    device=("cuda" if torch.cuda.is_available() else "cpu"),
                    batch_size=8192,
                    progress=False, desc="Test Infer",
                    symbol_ids=(sid_te if use_symbol else None),
                    use_logits_as_score=False,
                    return_pred_cls=True,
                )
                pred_te, pred_te_cls = pred_out_te  # type: ignore
            except TypeError:
                pred_te = predict_in_batches(
                    model, X_te_s,
                    device=("cuda" if torch.cuda.is_available() else "cpu"),
                    batch_size=8192,
                )
                pred_te_cls = None

        test_df = pd.DataFrame({
            "symbol": [m[0] for m in meta_te],
            "date": pd.to_datetime([m[1] for m in meta_te]),
            "pred": pred_te.astype(float),
            "y_true": y_te.astype(float),
        })
        if y_te_cls is not None:
            test_df["y_cls"] = y_te_cls
            num_classes = model_cfg.get("num_classes", None)
            if num_classes is not None:
                limit_up_class = num_classes - 1
                test_df["is_limit_up"] = (y_te_cls == limit_up_class).astype(int)
            else:
                test_df["is_limit_up"] = 0
        else:
            test_df["is_limit_up"] = 0
        if pred_te_cls is not None and len(pred_te_cls) == len(pred_te):
            test_df["pred_cls"] = pred_te_cls.astype(int)

        test_df.to_csv(os.path.join(ROUND_DIR, "test_results.csv"), index=False)

        # 使用配置中的固定 top_k（避免数据泄露）
        if price_df is None or len(price_df) == 0:
            raise RuntimeError("缺少 price_df，无法回测。请在首次生成序列缓存时一并保存 price_used.csv。")

        # 直接使用配置中的 top_k，避免在验证窗内选择最优K造成数据泄露
        best_k = int(bt_cfg.get("top_k", 2))
        with open(os.path.join(ROUND_DIR, "best_k.txt"), "w", encoding="utf-8") as f:
            f.write(f"best_k={best_k} (from config, no data leakage)\n")
            f.write(f"config_top_k={best_k}\n")
        tqdm.write(f"[Round {round_id}] 使用配置 K={best_k} (避免数据泄露)")

        # IC & 命中率
        icm_v, ics_v, n_v, hit_v = compute_rank_ic_hit(val_df)
        ic_series = compute_ic_series(val_df)
        ic_series.to_csv(os.path.join(ROUND_DIR, "ic_by_day.csv"), index=False)

        # 可交易性选股策略
        val_df_filtered = val_df.copy()
        
        # 1. 根据任务类型选择股票（固定选择策略，避免数据泄漏）
        # 注意：原版本使用动态选择策略（基于y_true计算各类别平均收益），存在数据泄漏
        # 修改为固定选择策略，确保回测结果的真实性和可重现性
        if task == "regression":
            val_df_filtered = val_df_filtered.sort_values("pred", ascending=False)
            tqdm.write(f"[Tradable] 回归任务：按预测值排序选股")
        elif task in {"multiclass", "multi"} and "pred_cls" in val_df_filtered.columns:
            # 固定选择策略：选择指定类别（避免数据泄漏）
            # 从配置中获取目标类别，默认为倒数第二类（最高收益的非涨停类别）
            target_class = C.get("backtest", {}).get("target_class")
            if target_class is None:
                target_class = num_classes - 2  # 默认为倒数第二类
            
            # 确保目标类别在有效范围内
            if target_class >= num_classes - 1:
                target_class = num_classes - 2  # 回退到倒数第二类
                tqdm.write(f"[Tradable] 目标类别超出范围，回退到类别{target_class}")
            
            # 先选择目标类别，再按预测值排序
            val_df_filtered = val_df_filtered[val_df_filtered["pred_cls"] == target_class]
            val_df_filtered = val_df_filtered.sort_values("pred", ascending=False)
            tqdm.write(f"[Tradable] 多分类任务：固定选择类别{target_class}，按预测值排序")
        
        # 2. 回测前过滤：排除次日开盘涨停股票
        limit_up_cfg = C.get("labels", {}).get("limit_up_detection", {})
        limit_up_filter_stats = {}  # 记录涨停过滤统计
        
        if limit_up_cfg.get("enable", True) and price_df is not None:
            limit_up_th = float(limit_up_cfg.get("limit_up_th", 0.098))
            eps_bp = float(limit_up_cfg.get("eps_bp", 10.0))
            eps = eps_bp / 10000.0
            limit_threshold = limit_up_th - eps
            
            price_df_copy = price_df.copy()
            price_df_copy["date"] = pd.to_datetime(price_df_copy["date"])
            price_df_copy = price_df_copy.sort_values(["symbol", "date"])
            price_df_copy["t1_open"] = price_df_copy.groupby("symbol")["open"].shift(-1)
            price_df_copy["t1_chg"] = price_df_copy["t1_open"] / (price_df_copy["close"] + 1e-12) - 1.0
            
            val_dates = val_df_filtered["date"].unique()
            total_limit_up_excluded = 0
            
            for date in val_dates:
                date_str = str(date)[:10]  # 转换为字符串格式
                date_candidates = val_df_filtered[val_df_filtered["date"] == date]
                date_price = price_df_copy[price_df_copy["date"] == date]
                
                if len(date_price) > 0:
                    limit_up_stocks = date_price[date_price["t1_chg"] >= limit_threshold]["symbol"].tolist()
                    if limit_up_stocks:
                        val_df_filtered = val_df_filtered[
                            ~((val_df_filtered["date"] == date) & (val_df_filtered["symbol"].isin(limit_up_stocks)))
                        ]
                        total_limit_up_excluded += len(limit_up_stocks)
                        limit_up_filter_stats[date_str] = {
                            "candidates_before": len(date_candidates),
                            "limit_up_excluded": len(limit_up_stocks),
                            "candidates_after": len(date_candidates) - len(limit_up_stocks)
                        }
                        # 记录过滤信息到统计中，不显示到控制台
                        pass
                    else:
                        limit_up_filter_stats[date_str] = {
                            "candidates_before": len(date_candidates),
                            "limit_up_excluded": 0,
                            "candidates_after": len(date_candidates)
                        }
                else:
                    limit_up_filter_stats[date_str] = {
                        "candidates_before": len(date_candidates),
                        "limit_up_excluded": 0,
                        "candidates_after": len(date_candidates)
                    }
            
            # 记录涨停过滤总结
            limit_up_filter_stats["_summary"] = {
                "total_limit_up_excluded": total_limit_up_excluded,
                "total_dates": len(val_dates)
            }
        else:
            limit_up_filter_stats["_summary"] = {
                "total_limit_up_excluded": 0,
                "total_dates": len(val_dates),
                "limit_up_filter_enabled": False
            }

        # 回测（策略 & 基准）
        cfg_k = dict(bt_cfg); cfg_k["top_k"] = best_k; cfg_k["drop_st"] = drop_st
        tqdm.write("[Stage] 回测（策略，Val 窗）")
        
        # 记录回测前的候选股票统计
        backtest_stats = {
            "total_candidates": len(val_df_filtered),
            "unique_dates": len(val_df_filtered["date"].unique()),
            "unique_symbols": len(val_df_filtered["symbol"].unique()),
            "avg_candidates_per_date": len(val_df_filtered) / len(val_df_filtered["date"].unique()) if len(val_df_filtered["date"].unique()) > 0 else 0
        }
        # 记录回测前统计，不显示到控制台
        
        # 检查验证集是否有满足条件的股票
        if len(val_df_filtered) == 0:
            tqdm.write(f"[Round {round_id}] 验证集没有满足条件的股票，该round不买入，收益记为0")
            # 创建空的交易记录和NAV记录
            trades_df = pd.DataFrame(columns=["date", "symbol", "side", "price", "amount", "shares"])
            nav_df = pd.DataFrame(columns=["date", "nav", "cash", "position_value"])
            # 创建基准NAV记录（基准仍然正常买入）
            bench_nav_df = equal_weight_benchmark(val_df, price_df, cfg_k, use_fees=True)
        else:
            trades_df, nav_df = tplus1_topk_backtest_holdH(val_df_filtered, price_df, cfg_k)
            tqdm.write("[Stage] 回测（等权基准，Val 窗）")
            bench_nav_df = equal_weight_benchmark(val_df, price_df, cfg_k, use_fees=True)
        
        # 处理验证集空NAV记录的情况
        if len(nav_df) == 0:
            # 如果没有交易，创建初始NAV记录（收益为0）
            initial_nav = 1.0
            nav_df = pd.DataFrame({
                "date": [val_df["date"].min()],
                "nav": [initial_nav],
                "cash": [initial_nav],
                "position_value": [0.0]
            })
            tqdm.write(f"[Round {round_id}] 验证集创建初始NAV记录，收益为0")

        # —— 测试集回测（与验证一致的流程）
        cfg_k_te = dict(bt_cfg); cfg_k_te["top_k"] = best_k; cfg_k_te["drop_st"] = drop_st
        tqdm.write("[Stage] 回测（策略，Test 窗）")
        # 与验证相同的筛选逻辑
        test_df_filtered = test_df.copy()
        # 任务类型选择
        if task == "regression":
            test_df_filtered = test_df_filtered.sort_values("pred", ascending=False)
        elif task in {"multiclass", "multi"} and "pred_cls" in test_df_filtered.columns:
            target_class = C.get("backtest", {}).get("target_class")
            if target_class is None:
                target_class = num_classes - 2
            if target_class >= num_classes - 1:
                target_class = num_classes - 2
            test_df_filtered = test_df_filtered[test_df_filtered["pred_cls"] == target_class]
            test_df_filtered = test_df_filtered.sort_values("pred", ascending=False)
        # 涨停过滤
        if limit_up_cfg.get("enable", True) and price_df is not None:
            limit_up_th = float(limit_up_cfg.get("limit_up_th", 0.098))
            eps_bp = float(limit_up_cfg.get("eps_bp", 10.0))
            eps = eps_bp / 10000.0
            limit_threshold = limit_up_th - eps
            price_df_copy = price_df.copy()
            price_df_copy["date"] = pd.to_datetime(price_df_copy["date"])
            price_df_copy = price_df_copy.sort_values(["symbol", "date"])
            price_df_copy["t1_open"] = price_df_copy.groupby("symbol")["open"].shift(-1)
            price_df_copy["t1_chg"] = price_df_copy["t1_open"] / (price_df_copy["close"] + 1e-12) - 1.0
            test_dates = test_df_filtered["date"].unique()
            for date in test_dates:
                date_price = price_df_copy[price_df_copy["date"] == date]
                if len(date_price) > 0:
                    limit_up_stocks = date_price[date_price["t1_chg"] >= limit_threshold]["symbol"].tolist()
                    if limit_up_stocks:
                        test_df_filtered = test_df_filtered[
                            ~((test_df_filtered["date"] == date) & (test_df_filtered["symbol"].isin(limit_up_stocks)))
                        ]
        # 检查是否有满足条件的股票
        if len(test_df_filtered) == 0:
            tqdm.write(f"[Round {round_id}] 测试集没有满足条件的股票，该round不买入，收益记为0")
            # 创建空的交易记录和NAV记录
            trades_df_te = pd.DataFrame(columns=["date", "symbol", "side", "price", "amount", "shares"])
            nav_df_te = pd.DataFrame(columns=["date", "nav", "cash", "position_value"])
            # 创建基准NAV记录（基准仍然正常买入）
            bench_nav_df_te = equal_weight_benchmark(test_df, price_df, cfg_k_te, use_fees=True)
        else:
            # 回测
            trades_df_te, nav_df_te = tplus1_topk_backtest_holdH(test_df_filtered, price_df, cfg_k_te)
            tqdm.write("[Stage] 回测（等权基准，Test 窗）")
            bench_nav_df_te = equal_weight_benchmark(test_df, price_df, cfg_k_te, use_fees=True)
        # 保存
        if len(trades_df_te) > 0:
            trades_df_te.to_csv(os.path.join(ROUND_DIR, "trades_test.csv"), index=False)
        
        # 处理空NAV记录的情况
        if len(nav_df_te) == 0:
            # 如果没有交易，创建初始NAV记录（收益为0）
            initial_nav = 1.0
            nav_df_te = pd.DataFrame({
                "date": [test_df["date"].min()],
                "nav": [initial_nav],
                "cash": [initial_nav],
                "position_value": [0.0]
            })
            tqdm.write(f"[Round {round_id}] 创建初始NAV记录，收益为0")
        
        daily_ret_te    = daily_returns_from_nav(nav_df_te)
        daily_ret_bm_te = daily_returns_from_nav(bench_nav_df_te)
        daily_ret_te.to_csv(os.path.join(ROUND_DIR, "daily_returns_test.csv"), index=False, float_format="%.10f")
        daily_ret_bm_te.to_csv(os.path.join(ROUND_DIR, "daily_returns_benchmark_test.csv"), index=False, float_format="%.10f")
        plot_cum_curves(
            {"Strategy": daily_ret_te, "Benchmark": daily_ret_bm_te},
            out_png=os.path.join(ROUND_DIR, f"cum_return_round{round_id}_test.png"),
            title=f"Round {round_id} Cumulative Return on TEST (H={horizon}, K={best_k})",
        )

        # 计算测试集性能指标
        perf_s_te = compute_performance(nav_df_te)
        perf_bm_te = compute_performance(bench_nav_df_te)
        
        # 输出测试集回测结果
        tqdm.write(f"[Test Results] Round {round_id} 测试集回测结果:")
        if perf_s_te:
            tqdm.write(f"  策略: 年化收益={perf_s_te.get('ann_ret', 0)*100:.2f}%, 夏普比率={perf_s_te.get('sharpe', 0):.3f}, 最大回撤={perf_s_te.get('max_dd_pct', 0)*100:.2f}%")
        if perf_bm_te:
            tqdm.write(f"  基准: 年化收益={perf_bm_te.get('ann_ret', 0)*100:.2f}%, 夏普比率={perf_bm_te.get('sharpe', 0):.3f}, 最大回撤={perf_bm_te.get('max_dd_pct', 0)*100:.2f}%")
        
        # 保存测试集性能指标
        test_perf = {
            "round": round_id,
            "test_start": test_start.strftime("%Y-%m-%d"),
            "test_end": test_end.strftime("%Y-%m-%d"),
            "strategy_ann_ret": perf_s_te.get("ann_ret", np.nan) if perf_s_te else np.nan,
            "strategy_sharpe": perf_s_te.get("sharpe", np.nan) if perf_s_te else np.nan,
            "strategy_max_dd": perf_s_te.get("max_dd_pct", np.nan) if perf_s_te else np.nan,
            "benchmark_ann_ret": perf_bm_te.get("ann_ret", np.nan) if perf_bm_te else np.nan,
            "benchmark_sharpe": perf_bm_te.get("sharpe", np.nan) if perf_bm_te else np.nan,
            "benchmark_max_dd": perf_bm_te.get("max_dd_pct", np.nan) if perf_bm_te else np.nan,
        }
        
        # 保存到测试集性能汇总
        test_perf_rows = getattr(run_experiment, "_test_perf_rows", [])
        test_perf_rows.append(test_perf)
        run_experiment._test_perf_rows = test_perf_rows

        # 添加到per_round_rows用于最终汇总
        per_round_rows = getattr(run_experiment, "_per_round_rows", [])
        per_round_rows.append({
            "round": round_id,
            "train_start": train_start, "train_end": train_end,
            "val_start": val_start, "val_end": val_end,
            "test_start": test_start, "test_end": test_end,
            "best_k": best_k,
            "val_ic_mean": np.nan, "val_ic_std": np.nan, "val_ic_n": np.nan, "val_hit": np.nan,  # 验证集指标设为NaN
            "strat_ann_ret": perf_s_te.get("ann_ret", np.nan) if perf_s_te else np.nan,
            "strat_sharpe":  perf_s_te.get("sharpe", np.nan)  if perf_s_te else np.nan,
            "strat_mdd":     perf_s_te.get("max_dd_pct", np.nan) if perf_s_te else np.nan,
            "bench_ann_ret": perf_bm_te.get("ann_ret", np.nan) if perf_bm_te else np.nan,
            "bench_sharpe":  perf_bm_te.get("sharpe", np.nan)  if perf_bm_te else np.nan,
            "bench_mdd":     perf_bm_te.get("max_dd_pct", np.nan) if perf_bm_te else np.nan,
        })
        run_experiment._per_round_rows = per_round_rows

        # 聚合测试集日收益数据
        daily_ret_te = daily_ret_te[["date", "ret"]]
        daily_ret_bm_te = daily_ret_bm_te[["date", "ret"]]
        
        agg_daily = getattr(run_experiment, "_agg_daily", [])
        agg_daily.append(daily_ret_te)
        run_experiment._agg_daily = agg_daily

        agg_daily_bm = getattr(run_experiment, "_agg_daily_bm", [])
        agg_daily_bm.append(daily_ret_bm_te)
        run_experiment._agg_daily_bm = agg_daily_bm

        # 仅保留测试推理与回测结果，跳过后续验证相关流程
        # 下一窗 & 释放（按测试窗口推进）
        start_pos += test_days
        rounds_pbar.update(1)
        import gc
        try:
            del X_tr, X_va, X_te, X_tr_s, X_va_s, X_te_s, stdzr, model, sid_tr, sid_va, sid_te
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        continue

        if len(trades_df) > 0:
            trades_df.to_csv(os.path.join(ROUND_DIR, "trades.csv"), index=False)
            
            # 分析交易统计
            buy_trades = trades_df[trades_df["side"] == "BUY"]
            sell_trades = trades_df[trades_df["side"] == "SELL"]
            
            # 按日期统计交易
            daily_trades = buy_trades.groupby("date").agg({
                "symbol": "count",
                "amount": "sum"
            }).rename(columns={"symbol": "buy_count", "amount": "buy_amount"})
            
            # 统计选股情况
            trade_stats = {
                "total_trades": len(trades_df),
                "buy_trades": len(buy_trades),
                "sell_trades": len(sell_trades),
                "unique_trading_dates": len(daily_trades),
                "avg_stocks_per_day": daily_trades["buy_count"].mean() if len(daily_trades) > 0 else 0,
                "max_stocks_per_day": daily_trades["buy_count"].max() if len(daily_trades) > 0 else 0,
                "min_stocks_per_day": daily_trades["buy_count"].min() if len(daily_trades) > 0 else 0,
                "days_with_less_than_target": (daily_trades["buy_count"] < best_k).sum() if len(daily_trades) > 0 else 0
            }
            
            # 记录交易统计，不显示到控制台
            
            # 保存交易统计到文件
            
            # 转换numpy类型为Python原生类型
            def convert_numpy_types(obj):
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, dict):
                    return {key: convert_numpy_types(value) for key, value in obj.items()}
                elif isinstance(obj, list):
                    return [convert_numpy_types(item) for item in obj]
                else:
                    return obj
            
            # 转换所有数据
            trade_stats_clean = convert_numpy_types(trade_stats)
            backtest_stats_clean = convert_numpy_types(backtest_stats)
            limit_up_filter_stats_clean = convert_numpy_types(limit_up_filter_stats)
            
            with open(os.path.join(ROUND_DIR, "trade_stats.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "trade_stats": trade_stats_clean,
                    "backtest_stats": backtest_stats_clean,
                    "limit_up_filter_stats": limit_up_filter_stats_clean,
                    "config": {
                        "top_k": int(best_k),
                        "vol_floor": float(cfg_k.get("vol_floor", 0)),
                        "max_participation": float(cfg_k.get("max_participation", 0)),
                        "drop_st": bool(cfg_k.get("drop_st", True))
                    }
                }, f, ensure_ascii=False, indent=2)
            
            # 创建选股过滤信息报告
            create_stock_selection_report(
                val_df_filtered, trades_df, limit_up_filter_stats, 
                backtest_stats, trade_stats, cfg_k, ROUND_DIR
            )
            
            # 生成详细的过滤分析报告
            try:
                from enhanced_backtest import save_filter_analysis
                save_filter_analysis(
                    val_df_filtered, price_df, trades_df, cfg_k,
                    os.path.join(ROUND_DIR, "filter_analysis.md")
                )
            except ImportError:
                pass  # 静默跳过
        else:
            # 记录无交易情况
            
            # 转换numpy类型为Python原生类型
            def convert_numpy_types(obj):
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, dict):
                    return {key: convert_numpy_types(value) for key, value in obj.items()}
                elif isinstance(obj, list):
                    return [convert_numpy_types(item) for item in obj]
                else:
                    return obj
            
            # 转换所有数据
            backtest_stats_clean = convert_numpy_types(backtest_stats)
            limit_up_filter_stats_clean = convert_numpy_types(limit_up_filter_stats)
            
            with open(os.path.join(ROUND_DIR, "trade_stats.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "trade_stats": {"total_trades": 0, "warning": "没有产生任何交易"},
                    "backtest_stats": backtest_stats_clean,
                    "limit_up_filter_stats": limit_up_filter_stats_clean,
                    "config": {
                        "top_k": int(best_k),
                        "vol_floor": float(cfg_k.get("vol_floor", 0)),
                        "max_participation": float(cfg_k.get("max_participation", 0)),
                        "drop_st": bool(cfg_k.get("drop_st", True))
                    }
                }, f, ensure_ascii=False, indent=2)

        daily_ret    = daily_returns_from_nav(nav_df)
        daily_ret_bm = daily_returns_from_nav(bench_nav_df)
        daily_ret.to_csv(os.path.join(ROUND_DIR, "daily_returns.csv"), index=False, float_format="%.10f")
        daily_ret_bm.to_csv(os.path.join(ROUND_DIR, "daily_returns_benchmark.csv"), index=False, float_format="%.10f")

        plot_cum_curves(
            {"Strategy": daily_ret, "Benchmark": daily_ret_bm},
            out_png=os.path.join(ROUND_DIR, f"cum_return_round{round_id}.png"),
            title=f"Round {round_id} Cumulative Return on VAL (H={horizon}, K={best_k})",
        )

        ls_df = compute_long_short_series(val_df, deciles=10)
        ls_df.to_csv(os.path.join(ROUND_DIR, "long_short_daily.csv"), index=False)

        perf_s  = compute_performance(nav_df)
        perf_bm = compute_performance(bench_nav_df)

        extra_files = {
            "val_csv": "val_results.csv",
            "ic_csv": "ic_by_day.csv",
            "daily_returns": "daily_returns.csv",
            "daily_returns_benchmark": "daily_returns_benchmark.csv",
            "trades": "trades.csv" if len(trades_df) > 0 else "(none)",
            "plot": f"cum_return_round{round_id}.png",
            "long_short": "long_short_daily.csv",
        }
        write_round_report(
            round_dir=ROUND_DIR, round_id=round_id,
            train_start=train_start, train_end=train_end, val_start=val_start, val_end=val_end,
            embargo_days=embargo_days, best_k=best_k,
            perf_strategy=perf_s, perf_bench=perf_bm,
            ic_mean=icm_v, ic_std=ics_v, ic_n=n_v, hit=hit_v,
            extra_files=extra_files,
        )

        # 叠加总体
        daily_ret = daily_ret[["date", "ret"]]
        daily_ret_bm = daily_ret_bm[["date", "ret"]]
        # 聚合
        per_round_rows = getattr(run_experiment, "_per_round_rows", [])
        per_round_rows.append({
            "round": round_id,
            "train_start": train_start, "train_end": train_end,
            "val_start": val_start, "val_end": val_end,
            "best_k": best_k,
            "val_ic_mean": icm_v, "val_ic_std": ics_v, "val_ic_n": n_v, "val_hit": hit_v,
            "strat_ann_ret": perf_s.get("ann_ret", np.nan) if perf_s else np.nan,
            "strat_sharpe":  perf_s.get("sharpe", np.nan)  if perf_s else np.nan,
            "strat_mdd":     perf_s.get("max_dd_pct", np.nan) if perf_s else np.nan,
            "bench_ann_ret": perf_bm.get("ann_ret", np.nan) if perf_bm else np.nan,
            "bench_sharpe":  perf_bm.get("sharpe", np.nan)  if perf_bm else np.nan,
            "bench_mdd":     perf_bm.get("max_dd_pct", np.nan) if perf_bm else np.nan,
        })
        run_experiment._per_round_rows = per_round_rows

        agg_daily = getattr(run_experiment, "_agg_daily", [])
        agg_daily.append(daily_ret)
        run_experiment._agg_daily = agg_daily

        agg_daily_bm = getattr(run_experiment, "_agg_daily_bm", [])
        agg_daily_bm.append(daily_ret_bm)
        run_experiment._agg_daily_bm = agg_daily_bm

        # 修改：第一个round完成后直接退出
        # 注释掉：恢复完整运行
        # tqdm.write(f"[Modified] 第一个round完成，退出训练循环")
        # rounds_pbar.update(1)
        # break
        
        # 下一窗 & 释放（已在上方测试流程中提前处理，此处不再执行）

    rounds_pbar.close()

    # 汇总逻辑
    per_round_rows = getattr(run_experiment, "_per_round_rows", [])
    if len(per_round_rows) == 0:
        tqdm.write("没有有效的round数据，结束。")
        return

    per_round_df = pd.DataFrame(per_round_rows)
    per_round_df.to_csv(os.path.join(RUN_DIR, "per_round_summary.csv"), index=False)
    
    # 保存测试集性能汇总
    test_perf_rows = getattr(run_experiment, "_test_perf_rows", [])
    if len(test_perf_rows) > 0:
        test_perf_df = pd.DataFrame(test_perf_rows)
        test_perf_df.to_csv(os.path.join(RUN_DIR, "test_performance_summary.csv"), index=False)
        tqdm.write(f"[Summary] 测试集性能汇总已保存: test_performance_summary.csv")
        
        # 输出测试集总体统计
        tqdm.write(f"[Test Summary] 测试集总体统计:")
        avg_strategy_ret = test_perf_df["strategy_ann_ret"].mean()
        avg_strategy_sharpe = test_perf_df["strategy_sharpe"].mean()
        avg_benchmark_ret = test_perf_df["benchmark_ann_ret"].mean()
        avg_benchmark_sharpe = test_perf_df["benchmark_sharpe"].mean()
        tqdm.write(f"  平均策略年化收益: {avg_strategy_ret*100:.2f}%")
        tqdm.write(f"  平均策略夏普比率: {avg_strategy_sharpe:.3f}")
        tqdm.write(f"  平均基准年化收益: {avg_benchmark_ret*100:.2f}%")
        tqdm.write(f"  平均基准夏普比率: {avg_benchmark_sharpe:.3f}")
    else:
        tqdm.write("[Warning] 没有测试集性能数据")

    daily_list    = getattr(run_experiment, "_agg_daily", [])
    daily_bm_list = getattr(run_experiment, "_agg_daily_bm", [])

    overall_ret    = concat_daily_returns(daily_list)
    overall_ret_bm = concat_daily_returns(daily_bm_list)
    overall_ret.to_csv(os.path.join(RUN_DIR, "overall_daily_returns.csv"), index=False, float_format="%.10f")
    overall_ret_bm.to_csv(os.path.join(RUN_DIR, "overall_daily_returns_benchmark.csv"), index=False, float_format="%.10f")

    plot_cum_curves(
        {"Strategy": overall_ret, "Benchmark": overall_ret_bm},
        out_png=os.path.join(RUN_DIR, "overall_cum.png"),
        title=f"Overall Cumulative Return (H={horizon}, on all VAL windows)",
    )

    nav_s = pd.DataFrame({"date": overall_ret["date"], "nav": np.cumprod(1 + overall_ret["ret"].values)})
    nav_b = pd.DataFrame({"date": overall_ret_bm["date"], "nav": np.cumprod(1 + overall_ret_bm["ret"].values)})
    perf_strategy = compute_performance(nav_s)
    perf_bench    = compute_performance(nav_b)

    extra_all = {
        "per_round": "per_round_summary.csv",
        "overall_ret": "overall_daily_returns.csv",
        "overall_benchmark_ret": "overall_daily_returns_benchmark.csv",
        "overall_plot": "overall_cum.png",
    }
    write_overall_report(
        run_dir=RUN_DIR, start_date=start_date, horizon=horizon,
        train_days=train_days, val_days=val_days, embargo_days=embargo_days,
        universe_max=universe_max, drop_st=drop_st, top_k=bt_cfg.get("top_k", 2),
        data_dir=data_dir, perf_strategy=perf_strategy, perf_bench=perf_bench,
        extra_files=extra_all, timestamp=ts_tag,
    )

    tqdm.write("\n=== MODIFIED EXPERIMENT DONE ===")
    tqdm.write(f"完整运行了所有rounds，模型未保存")
    tqdm.write(f"Outputs: {RUN_DIR}")


def main():
    parser = argparse.ArgumentParser()
    default_cfg = os.path.join(os.path.dirname(__file__), "default_e2e.yaml")
    parser.add_argument(
        "--cfg",
        type=str,
        default=default_cfg,
        help=f"Path to YAML config (default: {default_cfg})",
    )
    args = parser.parse_args()

    cfg_path = args.cfg or default_cfg
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    run_experiment(cfg_path)


if __name__ == "__main__":
    main()
