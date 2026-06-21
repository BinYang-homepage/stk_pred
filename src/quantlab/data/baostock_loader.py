# quantlab/data/baostock_loader.py
from __future__ import annotations
import os
import time
import warnings
from typing import Optional, Tuple, Callable

import numpy as np
import pandas as pd

# 懒加载，避免未安装时报错
try:
    import baostock as bs
except Exception:
    bs = None

try:
    import tushare as ts
except Exception:
    ts = None

from quantlab.utils.io import ensure_dir


# =========================
# 运行时配置（由上层通过 configure(...) 设置）
# =========================
_DATA_SOURCE = "tushare"       # 'tushare' | 'baostock'
_TUSHARE_TOKEN: Optional[str] = None

# ST 标记失败统计（stock_st 调用失败时，该股 isST 会被静默置 0，存在把 ST 票误纳入的风险）。
# 由 _apply_tushare_stock_st_to_panel 累加，调用方可在下载结束后读取/打印做数据质量核查。
ST_TAG_FAILED_CODES: set = set()


def reset_st_tag_failures() -> None:
    """清空 ST 标记失败记录（建议在每次全量下载前调用）。"""
    ST_TAG_FAILED_CODES.clear()


def get_st_tag_failures() -> list:
    """返回 ST 标记失败（stock_st 调用异常）的股票代码列表。"""
    return sorted(ST_TAG_FAILED_CODES)


def configure(data_source="tushare", tushare_token: Optional[str] = None):
    """
    兼容两种写法：
    1) 字符串：data_source="tushare" 或 "baostock"
    2) 字典：data_source={"name": "tushare", "tushare_token": "..."} 亦可用 "source"/"type"/"token"
    """
    global _DATA_SOURCE, _TUSHARE_TOKEN

    ds_name = None
    token = tushare_token

    if isinstance(data_source, dict):
        ds_name = (data_source.get("name")
                   or data_source.get("source")
                   or data_source.get("type")
                   or "tushare")
        token = (data_source.get("tushare_token")
                 or data_source.get("token")
                 or token)
    else:
        ds_name = str(data_source or "tushare")

    ds_name = ds_name.lower().strip()
    if ds_name not in {"tushare", "baostock"}:
        raise ValueError(f"data_source 仅支持 tushare/baostock，收到：{data_source}")

    _DATA_SOURCE = ds_name
    _TUSHARE_TOKEN = token


# =========================
# 公共小工具
# =========================
def _as_date_str_yyyymmdd(d: str) -> str:
    return d.replace("-", "")


def _to_ts_code(code: str) -> str:
    """'sh.600000' -> '600000.SH'; 'sz.000001' -> '000001.SZ'"""
    if "." not in code:
        return code
    exch, num = code.split(".")
    exch = exch.lower()
    if exch == "sh":
        return f"{num}.SH"
    elif exch == "sz":
        return f"{num}.SZ"
    return code


def _cache_fp_for_symbol(code: str, data_dir: str) -> str:
    return os.path.join(data_dir, f"{code.replace('.', '_')}_daily.csv")


def _cache_fp_for_index(index_code: str, data_dir: str) -> str:
    return os.path.join(data_dir, f"{index_code.replace('.', '_')}_index_adj.csv")


def _read_cache(fp: str) -> Optional[pd.DataFrame]:
    if not os.path.exists(fp):
        return None
    try:
        return pd.read_csv(fp, parse_dates=["date"])
    except Exception:
        return None


def _cache_coverage(df: pd.DataFrame) -> Tuple[Optional[pd.Timestamp], Optional[pd.Timestamp]]:
    if df is None or df.empty or "date" not in df.columns:
        return None, None
    return pd.to_datetime(df["date"].min()), pd.to_datetime(df["date"].max())


def _need_full_redownload(
    cache_min: Optional[pd.Timestamp],
    cache_max: Optional[pd.Timestamp],
    start_dt: pd.Timestamp,
    end_dt: pd.Timestamp
) -> bool:
    """
    满足任一条件则全量重下：
      - 无缓存；
      - 缓存最晚 < start_date（完全落在左侧）；
      - 缓存最早 > start_date（无法覆盖起始端）；
      - end_dt < cache_min（完全落在右侧）。
    """
    if cache_min is None or cache_max is None:
        return True
    if cache_max < start_dt:
        return True
    if cache_min > start_dt:
        return True
    if end_dt < cache_min:
        return True
    return False


def _retry_call(func: Callable, max_tries=3, sleep=0.6, **kwargs):
    last_err = None
    for i in range(max_tries):
        try:
            return func(**kwargs)
        except Exception as e:
            last_err = e
            time.sleep(sleep * (1.5 ** i))
    raise last_err


def _apply_tushare_stock_st_to_panel(code: str, df: pd.DataFrame) -> pd.DataFrame:
    """
    使用 TuShare ``stock_st`` 按 **trade_date 时点** 为面板打上 isST：
    若该股在该交易日出现在 ST 列表中则 isST=1，否则 0。
    （``daily_basic`` 已无 is_st 字段，不可用。）
    """
    if df is None or len(df) == 0 or "date" not in df.columns:
        return df
    pro = _ts_pro()
    ts_code = _to_ts_code(code)
    dates = pd.to_datetime(df["date"], errors="coerce")
    dmin, dmax = dates.min(), dates.max()
    if pd.isna(dmin) or pd.isna(dmax):
        return df
    sd = _as_date_str_yyyymmdd(dmin.strftime("%Y-%m-%d"))
    ed = _as_date_str_yyyymmdd(dmax.strftime("%Y-%m-%d"))
    out = df.copy()
    out["isST"] = 0
    try:
        st_df = _retry_call(pro.stock_st, ts_code=ts_code, start_date=sd, end_date=ed)
    except Exception as e:
        ST_TAG_FAILED_CODES.add(code)
        warnings.warn(
            f"[TuShare] stock_st 获取失败 {code} ({sd}~{ed}): {e}；isST 置 0（已记入失败统计）",
            UserWarning,
        )
        return out
    if st_df is None or st_df.empty:
        return out
    st_dt = pd.to_datetime(st_df["trade_date"], format="%Y%m%d", errors="coerce").dt.normalize()
    st_set = set(st_dt.dropna())
    norm = pd.to_datetime(out["date"], errors="coerce").dt.normalize()
    out["isST"] = norm.isin(st_set).astype(int)
    return out


def _ensure_schema(df: pd.DataFrame) -> pd.DataFrame:
    """统一列、类型与顺序。"""
    cols = ["date", "code", "open", "high", "low", "close",
            "volume", "amount", "tradestatus", "isST", "open_adj", "close_adj"]
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
    # 类型修正
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ["open","high","low","close","open_adj","close_adj","volume","amount","tradestatus","isST"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # 缺省
    df["tradestatus"] = df["tradestatus"].fillna( (pd.to_numeric(df["volume"], errors="coerce").fillna(0.0) > 0).astype(int) )
    df["isST"] = df["isST"].fillna(0).astype(int)
    df["code"] = df["code"].astype(str)
    return df[cols].sort_values("date").reset_index(drop=True)


# =========================
# TuShare 分支
# =========================
def _ts_pro():
    if ts is None:
        raise RuntimeError("tushare 未安装，请先 `pip install tushare`")
    if not _TUSHARE_TOKEN:
        raise RuntimeError("TuShare token 未提供，请在 default.yaml 里配置并在启动时调用 configure(...) 传入")
    # 必须显式传入 token：无参 pro_api() 会走 upass.get_token() 读本地 csv，
    # 若该文件为空/损坏会触发 pandas EmptyDataError。
    ts.set_token(_TUSHARE_TOKEN)
    return ts.pro_api(_TUSHARE_TOKEN)


def _download_symbol_tushare(code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    统一列：
      ['date','code','open','high','low','close',
       'volume','amount','tradestatus','isST','open_adj','close_adj']
    - 不复权：ts.pro_bar(adj=None) => O/H/L/C/vol/amount
      * vol(手)→volume(股)：×100
      * amount(千元)→amount(元)：×1000
    - 后复权：ts.pro_bar(adj='hfq') => open_adj/close_adj
    - isST：占位 0；实际在 fetch_and_cache_symbol 中经 stock_st 按日合并
    - tradestatus：按 volume>0 近似
    """
    warnings.filterwarnings("ignore", category=FutureWarning)
    pro = _ts_pro()
    ts_code = _to_ts_code(code)
    sd, ed = _as_date_str_yyyymmdd(start_date), _as_date_str_yyyymmdd(end_date)

    # 原始 OHLCV
    try:
        raw = _retry_call(
            ts.pro_bar,
            ts_code=ts_code,
            start_date=sd,
            end_date=ed,
            adj=None,
            freq="D",
            api=pro,
        )
    except Exception:
        raw = _retry_call(pro.pro_bar, ts_code=ts_code, start_date=sd, end_date=ed, adj=None, freq="D")

    if raw is None or raw.empty:
        return _ensure_schema(pd.DataFrame(columns=[
            "date","code","open","high","low","close","volume","amount","tradestatus","isST","open_adj","close_adj"
        ]))

    raw = raw.copy()
    raw.rename(columns={"trade_date": "date"}, inplace=True)
    raw["date"] = pd.to_datetime(raw["date"], format="%Y%m%d", errors="coerce")
    raw["code"] = code
    raw["volume"] = pd.to_numeric(raw.get("vol", np.nan), errors="coerce") * 100.0
    raw["amount"] = pd.to_numeric(raw.get("amount", np.nan), errors="coerce") * 1000.0
    for c in ["open", "high", "low", "close"]:
        raw[c] = pd.to_numeric(raw.get(c, np.nan), errors="coerce")

    # 后复权开收盘
    try:
        hfq = _retry_call(
            ts.pro_bar,
            ts_code=ts_code,
            start_date=sd,
            end_date=ed,
            adj="hfq",
            freq="D",
            api=pro,
        )
    except Exception:
        hfq = _retry_call(pro.pro_bar, ts_code=ts_code, start_date=sd, end_date=ed, adj="hfq", freq="D")

    if hfq is not None and not hfq.empty:
        hfq = hfq.rename(columns={"trade_date": "date"})
        hfq["date"] = pd.to_datetime(hfq["date"], format="%Y%m%d", errors="coerce")
        hfq = hfq[["date", "open", "close"]].copy()
        hfq.rename(columns={"open": "open_adj", "close": "close_adj"}, inplace=True)
        out = pd.merge(raw, hfq, on="date", how="left")
    else:
        out = raw.copy()
        out["open_adj"] = np.nan
        out["close_adj"] = np.nan

    # isST：TuShare daily_basic 无 is_st；由 fetch 阶段 stock_st 按 trade_date 写入
    out["isST"] = 0

    # tradestatus（按 volume>0）
    out["tradestatus"] = (pd.to_numeric(out["volume"], errors="coerce").fillna(0.0) > 0.0).astype(int)

    return _ensure_schema(out)


def _download_index_tushare(index_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """指数开收盘（不复权） -> ['date','open','close']"""
    pro = _ts_pro()
    ts_code = _to_ts_code(index_code)
    sd, ed = _as_date_str_yyyymmdd(start_date), _as_date_str_yyyymmdd(end_date)

    df = _retry_call(pro.index_daily, ts_code=ts_code, start_date=sd, end_date=ed)
    if df is None or df.empty:
        return pd.DataFrame(columns=["date", "open", "close"])
    df = df.rename(columns={"trade_date": "date"}).copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
    df["open"] = pd.to_numeric(df["open"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    return df[["date", "open", "close"]].sort_values("date").reset_index(drop=True)


# =========================
# BaoStock 分支
# =========================
def _download_symbol_baostock(code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    BaoStock 版本/文档对复权标志存在差异：
      - 我们优先尝试：原始价 adjustflag="3"（不复权），若无数据回退到 1/2；
      - 后复权开收盘：先尝试某一标志，失败再回退另一个，保证能拿到 *_adj。
    """
    if bs is None:
        raise RuntimeError("baostock 未安装，请先 `pip install baostock`")

    def _q_raw(flag: str):
        rs = bs.query_history_k_data_plus(
            code, fields="date,open,high,low,close,volume,amount,tradestatus,isST",
            start_date=start_date, end_date=end_date, frequency="d", adjustflag=flag
        )
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
        return pd.DataFrame(rows, columns=rs.fields)

    def _q_adj(flag: str):
        rs = bs.query_history_k_data_plus(
            code, fields="date,open,close",
            start_date=start_date, end_date=end_date, frequency="d", adjustflag=flag
        )
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
        return pd.DataFrame(rows, columns=rs.fields)

    # 原始价：优先 3(不复权)，兜底 1/2
    df_raw = _q_raw("3")
    if df_raw.empty:
        df_raw = _q_raw("1")
    if df_raw.empty:
        df_raw = _q_raw("2")

    # 后复权开收盘：先 1 再 2（或相反；二者总有其一能对齐）
    df_adj = _q_adj("1")
    if df_adj.empty:
        df_adj = _q_adj("2")

    if df_raw.empty:
        return _ensure_schema(pd.DataFrame(columns=[
            "date","code","open","high","low","close","volume","amount","tradestatus","isST","open_adj","close_adj"
        ]))

    # 数值化
    for c in ["open", "high", "low", "close", "volume", "amount", "tradestatus", "isST"]:
        if c in df_raw.columns:
            df_raw[c] = pd.to_numeric(df_raw[c], errors="coerce")
    df_raw["date"] = pd.to_datetime(df_raw["date"], errors="coerce")
    df_raw["code"] = code
    if "isST" not in df_raw.columns:
        df_raw["isST"] = 0
    if "tradestatus" not in df_raw.columns:
        df_raw["tradestatus"] = (pd.to_numeric(df_raw.get("volume", 0), errors="coerce").fillna(0.0) > 0.0).astype(int)

    if not df_adj.empty:
        df_adj["date"] = pd.to_datetime(df_adj["date"], errors="coerce")
        df_adj.rename(columns={"open": "open_adj", "close": "close_adj"}, inplace=True)
        out = pd.merge(df_raw, df_adj[["date", "open_adj", "close_adj"]], on="date", how="left")
    else:
        out = df_raw.copy()
        out["open_adj"] = np.nan
        out["close_adj"] = np.nan

    return _ensure_schema(out)


def _download_index_baostock(index_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    if bs is None:
        raise RuntimeError("baostock 未安装，请先 `pip install baostock`")

    def _q(flag: str):
        rs = bs.query_history_k_data_plus(index_code, fields="date,open,close",
                                          start_date=start_date, end_date=end_date,
                                          frequency="d", adjustflag=flag)
        rows = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
        return pd.DataFrame(rows, columns=rs.fields)

    df = _q("3")
    if df.empty:
        df = _q("1")
    if df.empty:
        df = _q("2")

    if df.empty:
        return pd.DataFrame(columns=["date", "open", "close"])

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["open"] = pd.to_numeric(df["open"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    return df[["date", "open", "close"]].sort_values("date").reset_index(drop=True)


# =========================
# 统一对外接口（含缓存逻辑）
# =========================
def fetch_and_cache_symbol(
    code: str,
    start_date: str,
    end_date: str,
    data_dir: str,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    统一入口（数据源与 Token 由 configure(...) 设置）：
      - 无缓存 / force_refresh=True → 全量覆盖
      - 缓存不覆盖 start_date → 全量覆盖
      - 缓存覆盖 start_date 但末端不足 → 仅末端增量
      - 否则直接返回缓存
    """
    ensure_dir(data_dir)
    fp = _cache_fp_for_symbol(code, data_dir)
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)

    cache = None if force_refresh else _read_cache(fp)
    cache_min, cache_max = _cache_coverage(cache)
    full_redownload = _need_full_redownload(cache_min, cache_max, start_dt, end_dt)

    # 选择下载函数
    if _DATA_SOURCE == "tushare":
        downloader = _download_symbol_tushare
    elif _DATA_SOURCE == "baostock":
        downloader = _download_symbol_baostock
    else:
        raise ValueError(f"未知数据源：{_DATA_SOURCE}（期望 tushare/baostock）")

    if cache is None or full_redownload:
        df = downloader(code, start_date, end_date)
        if _DATA_SOURCE == "tushare":
            df = _apply_tushare_stock_st_to_panel(code, df)
        df = _ensure_schema(df)
        df.to_csv(fp, index=False, encoding="utf-8-sig")
        return df

    # 末端增量
    if cache_max is not None and cache_max < end_dt:
        inc_start = (cache_max + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        inc = downloader(code, inc_start, end_date)
        if inc is not None and not inc.empty:
            merged = pd.concat([cache, _ensure_schema(inc)], ignore_index=True)
            merged = merged.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
            if _DATA_SOURCE == "tushare":
                merged = _apply_tushare_stock_st_to_panel(code, merged)
            merged = _ensure_schema(merged)
            merged.to_csv(fp, index=False, encoding="utf-8-sig")
            return merged
        else:
            base = _ensure_schema(cache.sort_values("date").reset_index(drop=True))
            if _DATA_SOURCE == "tushare":
                base = _apply_tushare_stock_st_to_panel(code, base)
            return _ensure_schema(base)

    base = _ensure_schema(cache.sort_values("date").reset_index(drop=True))
    if _DATA_SOURCE == "tushare":
        base = _apply_tushare_stock_st_to_panel(code, base)
    return _ensure_schema(base)


def fetch_index_series(
    index_code: str,
    start_date: str,
    end_date: str,
    data_dir: Optional[str] = None,
) -> pd.DataFrame:
    """
    指数开收盘（尽量不复权；若数据源有差异按兜底顺序确保拿到数据）：
      - 无缓存 / 不覆盖 start → 全量覆盖
      - 覆盖 start 但末端不足 → 末端增量
      - 否则直接缓存
    """
    if data_dir:
        ensure_dir(data_dir)
        fp = _cache_fp_for_index(index_code, data_dir)
    else:
        fp = None

    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)

    # 下载函数
    if _DATA_SOURCE == "tushare":
        downloader = _download_index_tushare
    elif _DATA_SOURCE == "baostock":
        downloader = _download_index_baostock
    else:
        raise ValueError(f"未知数据源：{_DATA_SOURCE}（期望 tushare/baostock）")

    if fp is None:
        return downloader(index_code, start_date, end_date)

    cache = _read_cache(fp)
    cache_min, cache_max = _cache_coverage(cache)
    full_redownload = _need_full_redownload(cache_min, cache_max, start_dt, end_dt)

    if cache is None or full_redownload:
        df = downloader(index_code, start_date, end_date)
        df.to_csv(fp, index=False, encoding="utf-8-sig")
        return df

    if cache_max is not None and cache_max < end_dt:
        inc_start = (cache_max + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        inc = downloader(index_code, inc_start, end_date)
        if inc is not None and not inc.empty:
            merged = pd.concat([cache, inc], ignore_index=True)
            merged = merged.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
            merged.to_csv(fp, index=False, encoding="utf-8-sig")
            return merged
        else:
            return cache.sort_values("date").reset_index(drop=True)

    return cache.sort_values("date").reset_index(drop=True)
