# quantlab/report/summary.py
from __future__ import annotations
from typing import Dict, Tuple, Optional, List
import os
from datetime import datetime
import numpy as np
import pandas as pd

__all__ = [
    "compute_rank_ic_hit",
    "compute_ic_series",
    "daily_returns_from_nav",
    "compute_performance",
    "compute_long_short_series",
    "write_round_report",
    "write_overall_report",
]

# ----------------- Metrics -----------------
def _rank_ic_one_day(g: pd.DataFrame, method: str = "pearson", min_n: int = 5) -> float:
    g = g.dropna(subset=["pred", "y_true"])
    if len(g) < min_n:
        return np.nan
    return g["pred"].rank().corr(g["y_true"].rank(), method=method)

def compute_rank_ic_hit(
    pred_df: pd.DataFrame,
    hit_half: bool = True,
    top_frac: float = 0.5,
    min_n_per_day: int = 10,
) -> Tuple[float, float, int, float]:
    """
    计算整体质量：
    - RankIC 的日均值与标准差
    - 命中率（预测 Top 与真实 Top 的重合比例），默认 Top 一半
    """
    if pred_df is None or len(pred_df) == 0:
        return np.nan, np.nan, 0, np.nan

    pred_df = pred_df.copy()
    pred_df["date"] = pd.to_datetime(pred_df["date"])

    ic_list, hit_list = [], []

    for _, g in pred_df.groupby("date"):
        g = g.dropna(subset=["pred", "y_true"])
        n = len(g)
        if n < min_n_per_day:
            continue

        ic = _rank_ic_one_day(g, method="pearson", min_n=min_n_per_day)
        ic_list.append(ic)

        if hit_half:
            k = max(n // 2, 1)
        else:
            k = max(int(np.floor(n * float(top_frac))), 1)

        g_sorted_pred = g.sort_values("pred", ascending=False).head(k)
        g_sorted_true = g.sort_values("y_true", ascending=False).head(k)
        pred_top = set(g_sorted_pred["symbol"])
        true_top = set(g_sorted_true["symbol"])
        hit = len(pred_top & true_top) / float(k)
        hit_list.append(hit)

    if len(ic_list) == 0:
        return np.nan, np.nan, 0, np.nan

    return float(np.nanmean(ic_list)), float(np.nanstd(ic_list)), int(len(ic_list)), float(np.nanmean(hit_list))

def compute_ic_series(pred_df: pd.DataFrame, min_n_per_day: int = 5) -> pd.DataFrame:
    """
    返回每日 RankIC 序列：['date','ic']
    """
    if pred_df is None or len(pred_df) == 0:
        return pd.DataFrame(columns=["date", "ic"])

    pred_df = pred_df.copy()
    pred_df["date"] = pd.to_datetime(pred_df["date"])

    rows = []
    for d, g in pred_df.groupby("date"):
        g = g.dropna(subset=["pred", "y_true"])
        if len(g) < min_n_per_day:
            ic = np.nan
        else:
            ic = g["pred"].rank().corr(g["y_true"].rank(), method="pearson")
        rows.append({"date": pd.to_datetime(d), "ic": ic})

    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)

def daily_returns_from_nav(nav_df: pd.DataFrame) -> pd.DataFrame:
    """
    将净值序列转成日收益：返回 ['date','ret']。
    使用相邻有效样本比值；自动跨空缺。
    """
    if nav_df is None or len(nav_df) == 0:
        return pd.DataFrame(columns=["date", "ret"])

    s = nav_df.sort_values("date").reset_index(drop=True).copy()
    s["date"] = pd.to_datetime(s["date"])

    nav = s["nav"].astype(float).to_numpy()
    ret = np.full_like(nav, np.nan, dtype=float)

    valid = np.where(np.isfinite(nav))[0]
    for i in range(1, len(valid)):
        a, b = valid[i - 1], valid[i]
        ret[b] = nav[b] / (nav[a] + 1e-12) - 1.0

    out = s.copy()
    out["ret"] = ret
    out["ret"] = out["ret"].fillna(0.0)

    return out[["date", "ret"]]

def compute_performance(nav_df: pd.DataFrame, trading_days: int = 252) -> Dict[str, float]:
    """
    从净值序列计算：年化收益、年化波动、夏普、累计收益%、最大回撤%。
    期望列：['date','nav']。首个有效值会被规范化为 1。
    """
    out: Dict[str, float] = {}
    if nav_df is None or len(nav_df) == 0:
        return out

    s = nav_df.sort_values("date").reset_index(drop=True).copy()
    nav = s["nav"].astype(float).values
    if nav.size == 0:
        return out

    if not np.isfinite(nav[0]) or nav[0] <= 0:
        pos = nav[np.isfinite(nav) & (nav > 0)]
        nav0 = np.nanmedian(pos) if pos.size else 1.0
        nav = nav.copy()
        nav[0] = nav0

    norm = nav / (nav[0] + 1e-12)
    rets = pd.Series(norm).pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0).values

    ann_ret = (1.0 + rets.mean()) ** trading_days - 1.0
    ann_vol = float(np.std(rets, ddof=0)) * np.sqrt(trading_days)
    sharpe = float(ann_ret) / (float(ann_vol) + 1e-12)

    cum = np.cumprod(1.0 + rets)
    peak = np.maximum.accumulate(cum)
    mdd = np.max((peak - cum) / (peak + 1e-12)) if cum.size else 0.0

    out["ann_ret"] = float(ann_ret)
    out["ann_vol"] = float(ann_vol)
    out["sharpe"] = float(sharpe)
    out["cum_return_pct"] = float((norm[-1] - 1.0) * 100.0)
    out["max_dd_pct"] = float(mdd * 100.0)
    return out

def compute_long_short_series(pred_df: pd.DataFrame, deciles: int = 10) -> pd.DataFrame:
    """
    多空诊断：每日“预测 Top 分位组”的 y_true 平均 - “预测 Bottom 分位组”的 y_true 平均。
    返回 ['date','ls']。
    """
    if pred_df is None or len(pred_df) == 0:
        return pd.DataFrame(columns=["date", "ls"])

    pred_df = pred_df.copy()
    pred_df["date"] = pd.to_datetime(pred_df["date"])

    rows = []
    for d, g in pred_df.groupby("date"):
        g = g.dropna(subset=["pred", "y_true"])
        n = len(g)
        if n < deciles * 2:
            continue
        g = g.sort_values("pred")
        q = n // deciles
        bottom = float(g.head(q)["y_true"].mean())
        top = float(g.tail(q)["y_true"].mean())
        rows.append({"date": pd.to_datetime(d), "ls": top - bottom})

    if not rows:
        return pd.DataFrame(columns=["date", "ls"])

    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)

# ----------------- Writers -----------------
def _fmt(v, pct=False):
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return "NA"
    if pct:
        return f"{float(v):.2f}%"
    return f"{float(v):.4f}" if isinstance(v, (int, float, np.floating)) else str(v)

def write_round_report(
    round_dir: str,
    round_id: int,
    train_start,
    train_end,
    val_start,
    val_end,
    embargo_days: int,
    best_k: int,
    perf_strategy: Optional[Dict[str, float]],
    perf_bench: Optional[Dict[str, float]],
    ic_mean: float,
    ic_std: float,
    ic_n: int,
    hit: float,
    extra_files: Optional[Dict[str, str]] = None,
) -> str:
    """
    生成单轮报告 round_report.md
    extra_files: 额外产物的相对路径字典，如 {"val_csv":"val_results.csv", "ic_csv":"ic_by_day.csv", "trades":"trades.csv", "plot":"cum_return_round01.png"}
    """
    os.makedirs(round_dir, exist_ok=True)
    fp = os.path.join(round_dir, "round_report.md")

    def _date_str(x):
        try:
            return pd.to_datetime(x).strftime("%Y-%m-%d")
        except Exception:
            return str(x)

    with open(fp, "w", encoding="utf-8") as f:
        f.write(f"# Round {round_id} 报告（Val 窗）\n\n")
        f.write(f"- Train: {_date_str(train_start)} ~ {_date_str(train_end)}\n")
        f.write(f"- Val  : {_date_str(val_start)} ~ {_date_str(val_end)}  (Embargo={embargo_days}d)\n")
        f.write(f"- best_k: {best_k}\n\n")

        f.write("## 验证窗信号质量\n")
        f.write(f"- IC mean={_fmt(ic_mean)}, std={_fmt(ic_std)}, n={ic_n}, hit={_fmt(hit)}\n\n")

        f.write("## 策略绩效（Val 窗）\n")
        if perf_strategy:
            f.write(f"- 累计收益: {_fmt(perf_strategy.get('cum_return_pct'), pct=True)}\n")
            f.write(f"- 年化收益: {_fmt(perf_strategy.get('ann_ret') * 100, pct=True)}\n")
            f.write(f"- 年化波动: {_fmt(perf_strategy.get('ann_vol') * 100, pct=True)}\n")
            f.write(f"- 夏普    : {_fmt(perf_strategy.get('sharpe'))}\n")
            f.write(f"- 最大回撤: {_fmt(perf_strategy.get('max_dd_pct'), pct=True)}\n\n")
        else:
            f.write("- 无法计算（NAV 为空）\n\n")

        f.write("## 基准绩效（Val 窗）\n")
        if perf_bench:
            f.write(f"- 累计收益: {_fmt(perf_bench.get('cum_return_pct'), pct=True)}\n")
            f.write(f"- 年化收益: {_fmt(perf_bench.get('ann_ret') * 100, pct=True)}\n")
            f.write(f"- 年化波动: {_fmt(perf_bench.get('ann_vol') * 100, pct=True)}\n")
            f.write(f"- 夏普    : {_fmt(perf_bench.get('sharpe'))}\n")
            f.write(f"- 最大回撤: {_fmt(perf_bench.get('max_dd_pct'), pct=True)}\n\n")
        else:
            f.write("- 无法计算（NAV 为空）\n\n")

        if extra_files:
            f.write("## 文件\n")
            for k, v in extra_files.items():
                f.write(f"- {k}: {os.path.join(round_dir, v) if not os.path.isabs(v) else v}\n")

    return fp

def write_overall_report(
    run_dir: str,
    start_date: str,
    horizon: int,
    train_days: int,
    val_days: int,
    embargo_days: int,
    universe_max: Optional[int],
    drop_st: bool,
    top_k: int,
    data_dir: str,
    perf_strategy: Optional[Dict[str, float]],
    perf_bench: Optional[Dict[str, float]],
    extra_files: Optional[Dict[str, str]] = None,
    timestamp: Optional[str] = None,
) -> str:
    """
    生成总体报告 overall_report.md
    extra_files: {"per_round":"per_round_summary.csv","overall_ret":"overall_daily_returns.csv",...}
    """
    os.makedirs(run_dir, exist_ok=True)
    fp = os.path.join(run_dir, "overall_report.md")
    ts = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")

    with open(fp, "w", encoding="utf-8") as f:
        f.write(f"# 综合验证报告 ({ts})\n\n")
        f.write("## 设置\n")
        f.write(f"- START_DATE: {start_date}\n")
        f.write(f"- HOLD_DAYS : {horizon}\n")
        f.write(f"- TRAIN/VAL: {train_days}/{val_days}（Embargo={embargo_days}）\n")
        f.write(f"- UNIVERSE_MAX: {universe_max}\n")
        f.write(f"- DROP_ST: {drop_st}\n")
        f.write(f"- TOP_K: {top_k}\n")
        f.write(f"- DATA_DIR: {data_dir}\n\n")

        f.write("## 整体绩效（聚合所有验证窗）\n")
        if perf_strategy:
            f.write("### 策略\n")
            f.write(f"- 年化收益: {_fmt(perf_strategy.get('ann_ret'))}\n")
            f.write(f"- 年化波动: {_fmt(perf_strategy.get('ann_vol'))}\n")
            f.write(f"- 夏普    : {_fmt(perf_strategy.get('sharpe'))}\n")
            f.write(f"- 最大回撤: {_fmt(perf_strategy.get('max_dd_pct'), pct=True)}\n\n")
        else:
            f.write("- 策略：无法计算（数据为空）\n\n")

        if perf_bench:
            f.write("### 基准\n")
            f.write(f"- 年化收益: {_fmt(perf_bench.get('ann_ret'))}\n")
            f.write(f"- 年化波动: {_fmt(perf_bench.get('ann_vol'))}\n")
            f.write(f"- 夏普    : {_fmt(perf_bench.get('sharpe'))}\n")
            f.write(f"- 最大回撤: {_fmt(perf_bench.get('max_dd_pct'), pct=True)}\n\n")
        else:
            f.write("- 基准：无法计算（数据为空）\n\n")

        if extra_files:
            f.write("## 文件\n")
            for k, v in extra_files.items():
                f.write(f"- {k}: {os.path.join(run_dir, v) if not os.path.isabs(v) else v}\n")

    return fp
