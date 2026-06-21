# quantlab/data/universe.py
from __future__ import annotations
import re
import warnings
from typing import List, Optional
import pandas as pd

# 懒加载
try:
    import baostock as bs
except Exception:
    bs = None

try:
    import tushare as ts
except Exception:
    ts = None

from quantlab.utils.io import ensure_dir

# 主板 A 的代码模式（包含 000/001/002；排除 科创/创业/B）
_PAT_IN = re.compile(r'^(sh\.(600|601|603|605)\d{3}|sz\.(000|001|002)\d{3})$')
_PAT_EX = re.compile(r'^(sh\.(688|689|900)\d{3}|sz\.(300|301|200)\d{3})$')


def _norm_code_from_ts(ts_code: str) -> str:
    """'600000.SH' -> 'sh.600000'；'000001.SZ' -> 'sz.000001'"""
    if not isinstance(ts_code, str) or "." not in ts_code:
        return ts_code
    num, exch = ts_code.split(".")
    exch = exch.upper()
    if exch == "SH":
        return f"sh.{num}"
    if exch == "SZ":
        return f"sz.{num}"
    return ts_code


def _list_universe_tushare(tushare_token: Optional[str]) -> pd.DataFrame:
    if ts is None:
        raise RuntimeError("tushare 未安装，请先 `pip install tushare`")
    if not tushare_token:
        raise RuntimeError("tushare_token 未提供，请在 default.yaml 配置并传入")
    ts.set_token(tushare_token)
    pro = ts.pro_api()
    # 取上交所、深交所全部 A 股。
    # 注意：stock_basic 的 list_status 默认/空串只返回在市(L)，会漏掉历史区间内已退市(D)/暂停(P)的票，
    # 进而造成幸存者偏差。这里分别拉 L/D/P 三类并合并，确保历史回测能纳入当时仍在交易、后来才退市的股票。
    _fields = "ts_code,symbol,name,area,industry,market,exchange,list_date,delist_date"
    frames = []
    for _status in ("L", "D", "P"):
        try:
            part = pro.stock_basic(exchange="", list_status=_status, fields=_fields)
        except Exception as e:  # 单类失败不应导致整体失败（如权限/限速）
            warnings.warn(f"[TuShare] stock_basic(list_status={_status}) 获取失败: {e}", UserWarning)
            part = None
        if part is not None and not part.empty:
            frames.append(part)

    if not frames:
        return pd.DataFrame(columns=["code", "ts_code", "list_date", "delist_date", "exchange", "market"])

    df = pd.concat(frames, ignore_index=True)
    # 同一 ts_code 可能在多类里重复（极少数），保留信息最全（delist_date 非空优先）的一条
    df = df.sort_values("delist_date", na_position="first").drop_duplicates("ts_code", keep="last")

    df = df.copy()
    df["code"] = df["ts_code"].apply(_norm_code_from_ts).astype(str)

    # 先按代码模式过滤，避免市场字段不一致带来的偏差
    keep_code = df["code"].str.match(_PAT_IN) & ~df["code"].str.match(_PAT_EX)
    df = df.loc[keep_code].copy()

    # 留存关键信息
    out = df[["code", "ts_code", "list_date", "delist_date", "exchange", "market"]].drop_duplicates("code")
    return out.sort_values("code").reset_index(drop=True)


def _list_universe_baostock() -> pd.DataFrame:
    if bs is None:
        raise RuntimeError("baostock 未安装，请先 `pip install baostock`")
    rs = bs.query_stock_basic()
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    if not rows:
        return pd.DataFrame(columns=["code", "list_date", "delist_date", "status"])

    df = pd.DataFrame(rows, columns=rs.fields)

    # 只保留股票类型（type=='1'）
    if "type" in df.columns:
        df = df[df["type"] == "1"].copy()

    # 统一列名
    df.rename(columns={"ipoDate": "list_date", "outDate": "delist_date"}, inplace=True)

    # 只按代码模式限制主板
    df["code"] = df["code"].astype(str)
    keep_code = df["code"].str.match(_PAT_IN) & ~df["code"].str.match(_PAT_EX)
    df = df.loc[keep_code].copy()

    cols = [c for c in ["code", "list_date", "delist_date", "status"] if c in df.columns]
    out = df[cols].drop_duplicates("code")
    return out.sort_values("code").reset_index(drop=True)


def filter_by_period(df: pd.DataFrame, start_date: str, end_date: str) -> pd.DataFrame:
    """
    保留在 [start,end] 内“有交易存在期交集”的股票：
      list_date <= end  且  (delist_date 为空 或 delist_date > start)
    使用向量化日期比较，稳健兼容 'YYYYMMDD' / 'YYYY-MM-DD' / NaN。
    """
    if df is None or df.empty:
        return df

    sd = pd.to_datetime(start_date)
    ed = pd.to_datetime(end_date)

    ld = pd.to_datetime(df.get("list_date"), errors="coerce")
    dd = pd.to_datetime(df.get("delist_date"), errors="coerce")  # NaT 表示“尚未退市/未知”

    m = (ld <= ed) & ((dd.isna()) | (dd > sd))
    out = df.loc[m].copy()
    return out


def drop_st_rows_by_daily_is_st(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    按「交易日 isST 标记」剔除 ST 行情行（时点一致，避免用当前股票简称快照整只剔除历史代码的前视偏差）。

    要求列 ``isST``（与 baostock/tushare 日线合并一致）；缺失该列时原样返回、剔除数为 0。
    """
    if df is None or df.empty:
        return df, 0
    if "isST" not in df.columns:
        return df, 0
    n0 = len(df)
    # TuShare daily_basic.is_st：0 正常，1 ST，2 退市整理期等；仅保留明确为 0 的行（与可交易口径一致）
    st = pd.to_numeric(df["isST"], errors="coerce")
    out = df.loc[st.eq(0)].copy()
    return out, int(n0 - len(out))


def list_universe_mainboard(
    max_n: Optional[int],
    start_date: str,
    data_dir: str,
    *,
    end_date: Optional[str] = None,
    data_source: str = "tushare",
    tushare_token: Optional[str] = None,
) -> List[str]:
    """
    返回：请求区间内（start~end）存在的主板 A 股全量代码（格式：'sh.600000' / 'sz.000001'）。
    不在此处剔除 ST；ST 的处理移到标签阶段。
    """
    end_date = end_date or start_date
    ds = (data_source or "tushare").lower().strip()

    if ds == "tushare":
        base = _list_universe_tushare(tushare_token)
    elif ds == "baostock":
        base = _list_universe_baostock()
    else:
        raise ValueError(f"未知 data_source: {data_source}")

    # 区间过滤（向量化，容忍 NaN 日期）
    base = filter_by_period(base, start_date=start_date, end_date=end_date)

    # 统一整理与确定性排序
    base["code"] = base["code"].astype(str)
    base = base.dropna(subset=["code"]).drop_duplicates("code").sort_values("code").reset_index(drop=True)

    # 输出/缓存
    ensure_dir(data_dir)
    out_csv = f"{data_dir}/universe_mainboard.csv"
    cols_to_save = [c for c in ["code", "ts_code", "list_date", "delist_date", "exchange", "market", "status"] if c in base.columns]
    base[cols_to_save].to_csv(out_csv, index=False, encoding="utf-8-sig")

    codes = base["code"].tolist()
    if max_n is not None and max_n > 0:
        codes = codes[:max_n]
    return codes
