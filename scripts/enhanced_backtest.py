#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强版回测函数，添加详细的过滤统计信息
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import json

def analyze_backtest_filters(pred_df: pd.DataFrame, price_df: pd.DataFrame, 
                           trades_df: pd.DataFrame, config: Dict) -> Dict:
    """
    分析回测过程中的过滤情况
    
    Args:
        pred_df: 预测结果DataFrame
        price_df: 价格数据DataFrame
        trades_df: 交易记录DataFrame
        config: 回测配置
    
    Returns:
        过滤统计信息
    """
    # 按日期分析过滤情况
    filter_stats = {}
    
    # 获取交易日期
    if len(trades_df) > 0:
        trade_dates = pd.to_datetime(trades_df["date"]).dt.date.unique()
    else:
        trade_dates = []
    
    # 获取预测日期
    pred_dates = pd.to_datetime(pred_df["date"]).dt.date.unique()
    
    for date in pred_dates:
        date_str = str(date)
        
        # 当日预测候选
        daily_pred = pred_df[pd.to_datetime(pred_df["date"]).dt.date == date]
        
        # 当日价格数据
        daily_price = price_df[pd.to_datetime(price_df["date"]).dt.date == date]
        
        # 当日交易记录
        daily_trades = trades_df[pd.to_datetime(trades_df["date"]).dt.date == date] if len(trades_df) > 0 else pd.DataFrame()
        
        # 统计过滤情况
        stats = {
            "date": date_str,
            "pred_candidates": len(daily_pred),
            "price_data_available": len(daily_price),
            "trades_executed": len(daily_trades),
            "buy_trades": len(daily_trades[daily_trades["side"] == "BUY"]) if len(daily_trades) > 0 else 0,
            "sell_trades": len(daily_trades[daily_trades["side"] == "SELL"]) if len(daily_trades) > 0 else 0,
        }
        
        # 分析过滤原因
        if len(daily_pred) > 0 and len(daily_price) > 0:
            # 合并预测和价格数据
            merged = daily_pred.merge(daily_price, on="symbol", how="left", suffixes=("_pred", "_price"))
            
            # 可交易性过滤
            tradable_count = merged["is_tradable"].sum() if "is_tradable" in merged.columns else len(merged)
            stats["tradable_after_filter"] = tradable_count
            
            # ST股票过滤
            if "isST" in merged.columns:
                st_count = (merged["isST"] == 1).sum()
                stats["st_stocks_excluded"] = st_count
            else:
                stats["st_stocks_excluded"] = 0
            
            # 成交量过滤
            vol_floor = float(config.get("vol_floor", 1.0e5))
            if "roll_vol20" in merged.columns:
                low_vol_count = (merged["roll_vol20"] < vol_floor).sum()
                stats["low_volume_excluded"] = low_vol_count
            else:
                stats["low_volume_excluded"] = 0
            
            # 价格有效性过滤
            invalid_price_count = merged["open"].isna().sum()
            stats["invalid_price_excluded"] = invalid_price_count
            
        else:
            stats.update({
                "tradable_after_filter": 0,
                "st_stocks_excluded": 0,
                "low_volume_excluded": 0,
                "invalid_price_excluded": 0
            })
        
        filter_stats[date_str] = stats
    
    return filter_stats

def generate_filter_report(filter_stats: Dict, config: Dict) -> str:
    """
    生成过滤报告
    
    Args:
        filter_stats: 过滤统计信息
        config: 配置信息
    
    Returns:
        报告字符串
    """
    if not filter_stats:
        return "无过滤统计信息"
    
    # 计算汇总统计
    total_dates = len(filter_stats)
    total_candidates = sum(stats["pred_candidates"] for stats in filter_stats.values())
    total_trades = sum(stats["trades_executed"] for stats in filter_stats.values())
    total_buy_trades = sum(stats["buy_trades"] for stats in filter_stats.values())
    
    # 过滤原因统计
    total_tradable_filtered = sum(stats["tradable_after_filter"] for stats in filter_stats.values())
    total_st_excluded = sum(stats["st_stocks_excluded"] for stats in filter_stats.values())
    total_low_vol_excluded = sum(stats["low_volume_excluded"] for stats in filter_stats.values())
    total_invalid_price_excluded = sum(stats["invalid_price_excluded"] for stats in filter_stats.values())
    
    # 选股不足情况
    target_k = config.get("top_k", 2)
    insufficient_days = sum(1 for stats in filter_stats.values() if stats["buy_trades"] < target_k)
    no_trade_days = sum(1 for stats in filter_stats.values() if stats["trades_executed"] == 0)
    
    report = f"""
# 选股过滤分析报告

## 总体统计
- 分析日期数: {total_dates}
- 总候选股票数: {total_candidates}
- 总交易次数: {total_trades}
- 总买入次数: {total_buy_trades}

## 过滤原因统计
- 可交易性过滤后剩余: {total_tradable_filtered}
- ST股票排除: {total_st_excluded}
- 低成交量排除: {total_low_vol_excluded}
- 无效价格排除: {total_invalid_price_excluded}

## 选股情况
- 目标选股数量: {target_k}
- 选股不足天数: {insufficient_days} ({insufficient_days/total_dates*100:.1f}%)
- 无交易天数: {no_trade_days} ({no_trade_days/total_dates*100:.1f}%)

## 配置参数
- 成交量地板: {config.get('vol_floor', 'N/A')}
- 最大参与率: {config.get('max_participation', 'N/A')}
- 是否排除ST: {config.get('drop_st', 'N/A')}
- 手续费率: {config.get('fee_bp', 'N/A')} bp
- 滑点: {config.get('slip_bp', 'N/A')} bp

## 每日详情
"""
    
    # 添加每日详情
    for date, stats in sorted(filter_stats.items()):
        report += f"""
### {date}
- 候选股票: {stats['pred_candidates']}只
- 可交易: {stats['tradable_after_filter']}只
- 实际买入: {stats['buy_trades']}只
- 过滤原因: ST({stats['st_stocks_excluded']}) + 低量({stats['low_volume_excluded']}) + 无效价({stats['invalid_price_excluded']})
"""
    
    return report

def save_filter_analysis(pred_df: pd.DataFrame, price_df: pd.DataFrame, 
                        trades_df: pd.DataFrame, config: Dict, output_path: str):
    """
    保存过滤分析结果
    
    Args:
        pred_df: 预测结果DataFrame
        price_df: 价格数据DataFrame
        trades_df: 交易记录DataFrame
        config: 回测配置
        output_path: 输出路径
    """
    # 分析过滤情况
    filter_stats = analyze_backtest_filters(pred_df, price_df, trades_df, config)
    
    # 生成报告
    report = generate_filter_report(filter_stats, config)
    
    # 保存报告
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)
    
    # 保存详细统计
    stats_path = output_path.replace(".md", "_stats.json")
    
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
    
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump({
            "filter_stats": convert_numpy_types(filter_stats),
            "config": convert_numpy_types(config)
        }, f, ensure_ascii=False, indent=2)
    
    print(f"[Filter] 过滤分析报告已保存: {output_path}")
    print(f"[Filter] 详细统计已保存: {stats_path}")

if __name__ == "__main__":
    # 示例用法
    print("增强版回测过滤分析工具")
