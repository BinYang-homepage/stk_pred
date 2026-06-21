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

def compute_features(
    df: pd.DataFrame,
    window: int = 30,                    # 兼容参数：当前实现不直接使用
    feature_groups: Optional[Dict[str, bool]] = None,
    index_df: Optional[pd.DataFrame] = None,
    *,
    progress: bool = True,
    pbar_position: int = 0
) -> pd.DataFrame:
    """
    计算价量/形态/波动/风格/事件等特征，尽量与标签口径一致（*_adj 优先）。
    - 基础：ret1 / ma5 / ma20 / vol5 / vol20 / vol_z / close_open_ratio
    - 强化：IBS, RangePct, BodyPct, UpperShadow, LowerShadow,
            GapOpen, ATR_Exp, RVol5, RVol20, VWAPDev,
            DonchianBreak20, BreakRatio20, BB_Width, BB_Pos, RSI3
    - 分组开关：
        LIQ  : Amihud5 / Amihud20
        VOLA : Parkinson10 / RS10
        EVENT: LimitUp / LimitDown / OneTick / SuspendedLen
        STYLE: CAPMResVol20（需要 index_df）
        CSZ  : 关键特征的横截面 z（*_cs_z），仅基于“可交易”样本估计均值/方差
    """
    if feature_groups is None:
        feature_groups = dict(FEATURE_GROUPS_DEFAULT)

    # ---- 指数收益（供 STYLE 组使用）----
    idx_ret = None
    if feature_groups.get("STYLE", False) and index_df is not None and not index_df.empty:
        idx_tmp = index_df[["date", "close"]].copy()
        idx_tmp["date"] = pd.to_datetime(idx_tmp["date"], errors="coerce")
        idx_tmp = idx_tmp.sort_values("date").reset_index(drop=True)
        idx_tmp["idx_ret1"] = np.log(pd.to_numeric(idx_tmp["close"], errors="coerce") + 1e-9).diff()
        idx_ret = idx_tmp[["date", "idx_ret1"]]

    out: List[pd.DataFrame] = []

    # ---- 逐股票处理 ----
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    gb = df.groupby("code", sort=False)
    codes = list(gb.groups.keys())
    it = tqdm(
        codes, desc="Features: stocks", unit="stk", position=pbar_position,
        leave=True, dynamic_ncols=True, mininterval=0.2, smoothing=0.2, disable=not progress
    )

    for code in it:
        g = gb.get_group(code).sort_values("date").reset_index(drop=True)

        # 强制数值化
        for c in ["open","high","low","close","open_adj","close_adj",
                  "volume","amount","tradestatus","isST"]:
            if c in g.columns:
                g[c] = pd.to_numeric(g[c], errors="coerce")

        # 价格列：*_adj 优先，回退到原始列
        if "open_adj" not in g.columns or g["open_adj"].isna().all():
            g["open_adj"] = g.get("open")
        if "close_adj" not in g.columns or g["close_adj"].isna().all():
            g["close_adj"] = g.get("close")

        # 成交量与金额：volume_shares 优先来自 volume；缺失则回退为 0
        if "volume" not in g.columns:
            g["volume"] = 0.0
        g["volume_shares"] = g["volume"].fillna(0.0)

        # 金额缺失时，用 close*volume 估算（单位取决于数据源，作为 VWAPDev 的兜底）
        if "amount" not in g.columns:
            g["amount"] = g["close"] * g["volume_shares"]
        g["amount"] = g["amount"].fillna(0.0)

        # 交易状态：缺失则默认 1（可交易）
        if "tradestatus" not in g.columns:
            g["tradestatus"] = 1
        g["tradestatus"] = pd.to_numeric(g["tradestatus"], errors="coerce").fillna(1)

        # ST 标记：缺失则默认 0
        if "isST" not in g.columns:
            g["isST"] = 0
        g["isST"] = pd.to_numeric(g["isST"], errors="coerce").fillna(0)

        # 可交易标记（今日）
        g["is_tradable"] = (
            (~g["open"].isna()) & (~g["close"].isna()) &
            (g["volume_shares"] > 0) & (g["tradestatus"] == 1)
        ).astype(int)

        # 体量基准
        g["roll_vol20"] = g["volume_shares"].rolling(20, min_periods=1).mean()
        g["prev_close"] = g["close"].shift(1)

        # ===== 基础特征 =====
        g["ret1"] = np.log(g["close_adj"] + 1e-9).diff()
        g["ma5"] = g["close_adj"].rolling(5, min_periods=1).mean()
        g["ma20"] = g["close_adj"].rolling(20, min_periods=1).mean()
        g["vol5"] = g["ret1"].rolling(5).std()
        g["vol20"] = g["ret1"].rolling(20).std()
        vol_ma20 = g["volume_shares"].rolling(20, min_periods=1).mean()
        vol_std20 = g["volume_shares"].rolling(20, min_periods=1).std()
        g["vol_z"] = (g["volume_shares"] - vol_ma20) / (vol_std20 + 1e-9)
        g["close_open_ratio"] = g["close_adj"] / (g["open_adj"] + 1e-9) - 1.0

        # ===== 价量形态/波动/突破 =====
        rng = (g["high"] - g["low"])
        den = rng.where(rng.abs() > 1e-12, np.nan)
        g["IBS"] = ((g["close"] - g["low"]) / (den + 1e-9)).clip(0.0, 1.0)
        body = (g["close"] - g["open"]).abs()
        g["BodyPct"] = (body / (den + 1e-9)).clip(0.0, 1.0)
        upper = (g["high"] - g[["open", "close"]].max(axis=1)) / (den + 1e-9)
        lower = (g[["open", "close"]].min(axis=1) - g["low"]) / (den + 1e-9)
        g["UpperShadow"] = upper.clip(0.0, 1.0)
        g["LowerShadow"] = lower.clip(0.0, 1.0)
        g["RangePct"] = (rng / (g["close"].abs() + 1e-9))
        g["GapOpen"] = g["open"] / (g["prev_close"] + 1e-9) - 1.0

        TR = pd.concat([
            (g["high"] - g["low"]).abs(),
            (g["high"] - g["prev_close"]).abs(),
            (g["low"]  - g["prev_close"]).abs()
        ], axis=1).max(axis=1)
        ATRn = TR.rolling(14, min_periods=1).mean()
        g["ATR_Exp"] = TR / (ATRn + 1e-9)

        g["RVol5"] = g["volume_shares"] / (g["volume_shares"].rolling(5,  min_periods=1).mean() + 1e-9)
        g["RVol20"] = g["volume_shares"] / (g["volume_shares"].rolling(20, min_periods=1).mean() + 1e-9)

        vwap = g["amount"] / (g["volume_shares"] + 1e-9)
        vwap[g["volume_shares"] <= 0] = np.nan
        g["VWAPDev"] = g["close"] / (vwap + 1e-9) - 1.0

        HH20 = g["close_adj"].rolling(20, min_periods=1).max()
        g["DonchianBreak20"] = (g["close_adj"] > HH20.shift(1)).astype(float)
        g["BreakRatio20"] = g["close_adj"] / (HH20.shift(1) + 1e-9) - 1.0

        BB_M = g["close_adj"].rolling(20, min_periods=1).mean()
        BB_Std = g["close_adj"].rolling(20, min_periods=1).std()
        g["BB_Width"] = (2.0 * BB_Std) / (BB_M + 1e-9)
        g["BB_Pos"] = (g["close_adj"] - BB_M) / (2.0 * BB_Std + 1e-9)

        g["RSI3"] = _rsi_wilder(g["close_adj"], n=3)

        # ===== 组开关：新增特征 =====
        if feature_groups.get("LIQ", False):
            ret_raw = g["close"].pct_change()
            g["Amihud"]  = ret_raw.abs() / (g["amount"] + 1e-9)
            g["Amihud5"] = g["Amihud"].rolling(5,  min_periods=1).mean()
            g["Amihud20"]= g["Amihud"].rolling(20, min_periods=1).mean()

        if feature_groups.get("VOLA", False):
            with np.errstate(divide="ignore", invalid="ignore"):
                hl = np.log((g["high"] + 1e-12) / (g["low"] + 1e-12)) ** 2
                g["Parkinson10"] = np.sqrt(hl.rolling(10, min_periods=1).mean().clip(lower=0.0))
                lnH_O = np.log((g["high"] + 1e-12) / (g["open"]  + 1e-12))
                lnH_C = np.log((g["high"] + 1e-12) / (g["close"] + 1e-12))
                lnL_O = np.log((g["low"]  + 1e-12) / (g["open"]  + 1e-12))
                lnL_C = np.log((g["low"]  + 1e-12) / (g["close"] + 1e-12))
                RS = lnH_C * lnH_O + lnL_C * lnL_O
                g["RS10"] = np.sqrt(RS.rolling(10, min_periods=1).mean().clip(lower=0.0))

        if feature_groups.get("EVENT", False):
            # 主板：非ST约 10%，ST约 5%
            chg = g["close"] / (g["prev_close"] + 1e-9) - 1.0
            up_th = np.where(g["isST"] == 1, 0.049, 0.098)
            dn_th = -up_th
            g["LimitUp"]   = (chg >= up_th).astype(float)
            g["LimitDown"] = (chg <= dn_th).astype(float)
            eps = 1e-6
            g["OneTick"] = ((g["high"] - g["low"]).abs() < eps).astype(float)
            notrade = (g["is_tradable"] == 0).astype(int).to_numpy()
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
    if feature_groups.get("STYLE", False) and idx_ret is not None:
        df_all = df_all.merge(idx_ret, on="date", how="left")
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
            m = g["idx_ret1"].fillna(0.0)
            beta = (r.rolling(60).cov(m)) / (m.rolling(60).var() + 1e-9)
            res = r - beta * m
            capm_series.append(res.rolling(20).std().rename("CAPMResVol20"))
        capm = pd.concat(capm_series, axis=0).sort_index()
        df_all.loc[capm.index, "CAPMResVol20"] = capm.values

    # 缺失填补（按股票 ffill，避免跨股票串档）
    base_cols = [
        "ret1","ma5","ma20","vol5","vol20","vol_z","close_open_ratio",
        "IBS","RangePct","BodyPct","UpperShadow","LowerShadow",
        "GapOpen","ATR_Exp","RVol5","RVol20","VWAPDev",
        "DonchianBreak20","BreakRatio20","BB_Width","BB_Pos","RSI3",
        "Mom20","Mom20_cs_z"
    ]
    extra_cols = []
    if feature_groups.get("LIQ", False):
        extra_cols += ["Amihud","Amihud5","Amihud20"]
    if feature_groups.get("VOLA", False):
        extra_cols += ["Parkinson10","RS10"]
    if feature_groups.get("EVENT", False):
        extra_cols += ["LimitUp","LimitDown","OneTick","SuspendedLen"]
    if feature_groups.get("STYLE", False):
        extra_cols += ["CAPMResVol20"]

    all_cols = base_cols + extra_cols
    existing = [c for c in all_cols if c in df_all.columns]
    df_all[existing] = df_all.groupby("code")[existing].ffill()

    # 关键变量的横截面 z（可开关）
    if feature_groups.get("CSZ", False):
        csz_list = [c for c in ["GapOpen","BB_Pos","ATR_Exp","Amihud20","RSI3"] if c in df_all.columns]
        for c in csz_list:
            df_all[f"{c}_cs_z"] = df_all.groupby("date", group_keys=False).apply(
                lambda g: _cs_z_tradable(g, c), include_groups=False
            )

    return df_all
