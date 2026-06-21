from __future__ import annotations
from typing import Optional, Dict, List
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

FEATURE_GROUPS_DEFAULT = {
    "LIQ": True,
    "VOLA": True,
    "EVENT": True,
    "STYLE": True,
    "CSZ": True,
}

def _rsi_wilder(x: pd.Series, n: int = 3) -> pd.Series:
    delta = x.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1/n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/n, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi

def compute_star_market_features(
    df: pd.DataFrame,
    window: int = 30,                    # 兼容参数：当前实现不直接使用
    feature_groups: Optional[Dict[str, bool]] = None,
    index_df: Optional[pd.DataFrame] = None,
    *,
    progress: bool = True,
    pbar_position: int = 0
) -> pd.DataFrame:
    """
    科创板专用特征计算，适配20%涨跌停限制。
    - 基础：ret1 / ma5 / ma20 / vol5 / vol20 / vol_z / close_open_ratio
    - 强化：IBS, RangePct, BodyPct, UpperShadow, LowerShadow,
            GapOpen, ATR_Exp, RVol5, RVol20, VWAPDev,
            DonchianBreak20, BreakRatio20, BB_Width, BB_Pos, RSI3
    - 分组开关：
        LIQ  : Amihud5 / Amihud20
        VOLA : Parkinson10 / RS10
        EVENT: LimitUp / LimitDown / OneTick / SuspendedLen (科创板20%限制)
        STYLE: CAPMResVol20（需要 index_df）
        CSZ  : 关键特征的横截面 z（*_cs_z），仅基于"可交易"样本估计均值/方差
    """
    if feature_groups is None:
        feature_groups = dict(FEATURE_GROUPS_DEFAULT)

    # ---- 指数收益（供 STYLE 组使用）----
    index_ret = None
    if feature_groups.get("STYLE", False) and index_df is not None:
        index_df = index_df.copy()
        index_df["date"] = pd.to_datetime(index_df["date"])
        index_df = index_df.sort_values("date").reset_index(drop=True)
        index_df["index_ret"] = index_df["close"] / (index_df["close"].shift(1) + 1e-9) - 1.0
        index_ret = index_df.set_index("date")["index_ret"]

    # ---- 按股票分组计算 ----
    out = []
    codes = df["code"].unique()
    if progress:
        codes = tqdm(codes, desc="Features: stocks", position=pbar_position)
    
    for code in codes:
        g = df[df["code"] == code].copy().sort_values("date").reset_index(drop=True)
        
        # 基础价格列
        g["prev_close"] = g["close"].shift(1)
        g["ret1"] = g["close"] / (g["prev_close"] + 1e-9) - 1.0
        g["ma5"] = g["close"].rolling(5, min_periods=1).mean()
        g["ma20"] = g["close"].rolling(20, min_periods=1).mean()
        g["vol5"] = g["ret1"].rolling(5, min_periods=1).std()
        g["vol20"] = g["ret1"].rolling(20, min_periods=1).std()
        g["vol_z"] = g["vol5"] / (g["vol20"] + 1e-9)
        g["close_open_ratio"] = g["close"] / (g["open"] + 1e-9)

        # 形态特征
        g["IBS"] = (g["close"] - g["low"]) / (g["high"] - g["low"] + 1e-9)
        g["RangePct"] = (g["high"] - g["low"]) / (g["prev_close"] + 1e-9)
        g["BodyPct"] = abs(g["close"] - g["open"]) / (g["prev_close"] + 1e-9)
        g["UpperShadow"] = (g["high"] - g[["open", "close"]].max(axis=1)) / (g["prev_close"] + 1e-9)
        g["LowerShadow"] = (g[["open", "close"]].min(axis=1) - g["low"]) / (g["prev_close"] + 1e-9)
        g["GapOpen"] = (g["open"] - g["prev_close"]) / (g["prev_close"] + 1e-9)

        # ATR 指数移动平均
        g["tr"] = np.maximum(
            g["high"] - g["low"],
            np.maximum(
                abs(g["high"] - g["prev_close"]),
                abs(g["low"] - g["prev_close"])
            )
        )
        g["ATR_Exp"] = g["tr"].ewm(span=14, adjust=False).mean()

        # 相对波动率
        g["RVol5"] = g["vol5"] / (g["vol20"] + 1e-9)
        g["RVol20"] = g["vol20"] / (g["vol20"].rolling(60, min_periods=1).mean() + 1e-9)

        # VWAP 偏离
        g["vwap"] = (g["amount"] / (g["volume"] + 1e-9)).rolling(20, min_periods=1).mean()
        g["VWAPDev"] = (g["close"] - g["vwap"]) / (g["vwap"] + 1e-9)

        # 布林带
        g["bb_mean"] = g["close"].rolling(20, min_periods=1).mean()
        g["bb_std"] = g["close"].rolling(20, min_periods=1).std()
        g["BB_Width"] = 2 * g["bb_std"] / (g["bb_mean"] + 1e-9)
        g["BB_Pos"] = (g["close"] - g["bb_mean"]) / (2 * g["bb_std"] + 1e-9)

        # Donchian 通道
        g["DonchianHigh20"] = g["high"].rolling(20, min_periods=1).max()
        g["DonchianLow20"] = g["low"].rolling(20, min_periods=1).min()
        g["DonchianBreak20"] = (g["close"] > g["DonchianHigh20"].shift(1)).astype(float)
        g["BreakRatio20"] = (g["close"] - g["DonchianLow20"]) / (g["DonchianHigh20"] - g["DonchianLow20"] + 1e-9)

        # RSI
        g["RSI3"] = _rsi_wilder(g["close"], n=3)

        # 流动性特征
        if feature_groups.get("LIQ", False):
            g["Amihud5"] = abs(g["ret1"]).rolling(5, min_periods=1).mean() / (g["amount"] + 1e-9)
            g["Amihud20"] = abs(g["ret1"]).rolling(20, min_periods=1).mean() / (g["amount"] + 1e-9)

        # 波动率特征
        if feature_groups.get("VOLA", False):
            with np.errstate(divide="ignore", invalid="ignore"):
                lnH_C = np.log((g["high"] + 1e-12) / (g["close"] + 1e-12))
                lnH_O = np.log((g["high"] + 1e-12) / (g["open"] + 1e-12))
                lnL_C = np.log((g["low"]  + 1e-12) / (g["close"] + 1e-12))
                lnL_O = np.log((g["low"]  + 1e-12) / (g["open"] + 1e-12))
                g["Parkinson10"] = np.sqrt(lnH_C * lnL_C).rolling(10, min_periods=1).mean().clip(lower=0.0)
                
                RS = lnH_C * lnH_O + lnL_C * lnL_O
                g["RS10"] = np.sqrt(RS.rolling(10, min_periods=1).mean().clip(lower=0.0))

        if feature_groups.get("EVENT", False):
            # 科创板：统一20%涨跌停限制（无ST股票）
            chg = g["close"] / (g["prev_close"] + 1e-9) - 1.0
            up_th = 0.198  # 科创板20%涨停
            dn_th = -up_th
            g["LimitUp"]   = (chg >= up_th).astype(float)
            g["LimitDown"] = (chg <= dn_th).astype(float)
            eps = 1e-6
            g["OneTick"] = ((g["high"] - g["low"]).abs() < eps).astype(float)
            # 检查is_tradable列是否存在，如果不存在则默认为可交易
            if "is_tradable" in g.columns:
                notrade = (g["is_tradable"] == 0).astype(int).to_numpy()
            else:
                notrade = np.zeros(len(g), dtype=int)
            susp = np.zeros_like(notrade)
            cnt = 0
            for i, v in enumerate(notrade):
                if v == 1:
                    cnt += 1
                else:
                    cnt = 0
                susp[i] = cnt
            g["SuspendedLen"] = susp.astype(float)

        out.append(g)

    # ---- 合并 ----
    df_all = pd.concat(out, ignore_index=True).sort_values(["code", "date"]).reset_index(drop=True)

    # 动量 + 截面 z
    df_all["Mom20"] = df_all.groupby("code")["close_adj"].transform(
        lambda s: s / (s.shift(20) + 1e-9) - 1.0
    )

    def _cs_z_tradable(grp: pd.DataFrame, col: str) -> pd.Series:
        s = grp[col]
        if "is_tradable" in grp.columns:
            m = grp["is_tradable"] == 1
            mu = s[m].mean()
            sd = s[m].std(ddof=0)
        else:
            mu = s.mean(); sd = s.std(ddof=0)
        return (s - mu) / (sd + 1e-9)

    df_all["Mom20_cs_z"] = df_all.groupby("date", group_keys=False).apply(
        lambda g: _cs_z_tradable(g, "Mom20"), include_groups=False
    )

    # STYLE: CAPM 残差波动
    if feature_groups.get("STYLE", False) and index_ret is not None:
        df_all = df_all.merge(index_ret, on="date", how="left")
        capm_series = []
        gb2 = df_all.groupby("code", sort=False)
        it2 = tqdm(
            list(gb2.groups.keys()), desc="STYLE: CAPMResVol20", unit="stk",
            position=pbar_position, leave=True, dynamic_ncols=True,
            mininterval=0.2, smoothing=0.2, disable=not progress
        )
        for code in it2:
            g = gb2.get_group(code).sort_values("date")
            r = g["ret1"]
            m = g["index_ret"].fillna(0.0)
            beta = (r.rolling(60).cov(m)) / (m.rolling(60).var() + 1e-9)
            res = r - beta * m
            capm_series.append(res.rolling(20).std().rename("CAPMResVol20"))
        capm = pd.concat(capm_series, axis=0).sort_index()
        df_all.loc[capm.index, "CAPMResVol20"] = capm.values

    # 横截面 z-score
    if feature_groups.get("CSZ", False):
        cs_cols = ["GapOpen", "BB_Pos", "ATR_Exp", "Amihud20", "RSI3"]
        for col in cs_cols:
            if col in df_all.columns:
                df_all[f"{col}_cs_z"] = df_all.groupby("date", group_keys=False).apply(
                    lambda g: _cs_z_tradable(g, col), include_groups=False
                )

    return df_all


def add_star_market_tradability_features(feat_df: pd.DataFrame) -> pd.DataFrame:
    """添加科创板专用可交易性相关特征（适配20%涨跌停限制）"""
    df = feat_df.copy()
    
    # 1. 涨停相关特征（科创板20%限制）
    if "close" in df.columns and "open" in df.columns:
        # 涨停概率上限调整为22%（20% + 2%缓冲）
        df["limit_up_prob"] = (df["close"] / df["close"].shift(1) - 1).clip(0, 0.22)
        
        # 开盘涨停检测（科创板20%）
        df["open_limit_up"] = (df["open"] / df["close"].shift(1) - 1 >= 0.195).astype(int)
        
        # 盘中涨停检测（科创板20%）
        df["intraday_limit_up"] = (df["high"] / df["close"].shift(1) - 1 >= 0.195).astype(int)
    
    # 2. 流动性特征
    if "volume" in df.columns and "amount" in df.columns:
        df["price_stability"] = df["amount"] / (df["volume"] + 1e-8)
        df["volume_ratio_ma5"] = df["volume"] / (df["volume"].rolling(5).mean() + 1e-8)
        df["volume_ratio_ma20"] = df["volume"] / (df["volume"].rolling(20).mean() + 1e-8)
    
    # 3. 波动性特征
    if "high" in df.columns and "low" in df.columns and "close" in df.columns:
        df["intraday_vol"] = (df["high"] - df["low"]) / (df["close"] + 1e-8)
        df["gap_size"] = abs(df["open"] - df["close"].shift(1)) / (df["close"].shift(1) + 1e-8)
    
    return df
