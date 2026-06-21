# quantlab/utils/time.py
from __future__ import annotations
from typing import Optional, Union, Dict, Tuple
import os
import pandas as pd

# 可选依赖（懒加载）
try:
    import baostock as bs
except Exception:
    bs = None

try:
    import tushare as ts
except Exception:
    ts = None


def today_str() -> str:
    return pd.Timestamp.today().strftime("%Y-%m-%d")


def _parse_source_and_token(data_source_cfg: Union[str, Dict, None]) -> Tuple[str, Optional[str]]:
    """
    解析数据源名称与TuShare token。
    支持:
      - 字符串: "tushare" / "baostock"
      - 字典: {"name"/"source"/"type": "...", "tushare_token"/"token": "..."}
      - None: 默认 "tushare"
    额外兜底: 若字典未提供 token，则尝试环境变量 TUSHARE_TOKEN。
    """
    if isinstance(data_source_cfg, dict):
        name = (data_source_cfg.get("name")
                or data_source_cfg.get("source")
                or data_source_cfg.get("type")
                or "tushare")
        token = (data_source_cfg.get("tushare_token")
                 or data_source_cfg.get("token")
                 or os.environ.get("TUSHARE_TOKEN"))
    elif isinstance(data_source_cfg, str):
        name = data_source_cfg
        token = os.environ.get("TUSHARE_TOKEN")
    else:
        name = "tushare"
        token = os.environ.get("TUSHARE_TOKEN")
    return name.lower(), token


def _resolve_end_date_tushare(start_date: str, end_date_cfg: Optional[str], tushare_token: Optional[str]) -> str:
    if end_date_cfg:
        return pd.to_datetime(end_date_cfg).strftime("%Y-%m-%d")
    if ts is None:
        # 没装 tushare 就退回今天（后续再做 max(start,end) 兜底）
        return today_str()
    if not tushare_token:
        # 没 token 一样退回今天
        return today_str()

    ts.set_token(tushare_token)
    pro = ts.pro_api()

    sd = start_date.replace("-", "")
    ed = today_str().replace("-", "")

    try:
        cal = pro.trade_cal(exchange="SSE", start_date=sd, end_date=ed)
    except Exception:
        return today_str()

    if cal is None or cal.empty:
        return today_str()

    cal = cal[cal["is_open"] == 1].copy()
    if cal.empty:
        return today_str()

    last = pd.to_datetime(cal["cal_date"].max(), format="%Y%m%d", errors="coerce")
    if pd.isna(last):
        return today_str()
    return last.strftime("%Y-%m-%d")


def _resolve_end_date_baostock(start_date: str, end_date_cfg: Optional[str]) -> str:
    if end_date_cfg:
        return pd.to_datetime(end_date_cfg).strftime("%Y-%m-%d")
    # 需要已经 login；若未 login 或未安装，直接退回今天
    if bs is None:
        return today_str()

    # 不同版本对 adjustflag 定义略有差异，这里兜底尝试 3/1/2
    def _query_last(flag: str) -> Optional[pd.Timestamp]:
        try:
            rs = bs.query_history_k_data_plus(
                "sh.000001",  # 上证综指
                fields="date",
                start_date=start_date,
                end_date=today_str(),
                frequency="d",
                adjustflag=flag,
            )
            rows = []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())
            if not rows:
                return None
            df = pd.DataFrame(rows, columns=rs.fields)
            return pd.to_datetime(df["date"].max(), errors="coerce")
        except Exception:
            return None

    last = _query_last("3") or _query_last("1") or _query_last("2")
    if last is None or pd.isna(last):
        return today_str()
    return last.strftime("%Y-%m-%d")


def resolve_end_date(start_date: str, end_date_cfg: Optional[str], data_source_cfg: Union[Dict, str, None]) -> str:
    """
    统一解析 end_date（与数据源解耦）：
      - 若 end_date_cfg 指定 -> 直接返回
      - TuShare -> trade_cal 最近开市日
      - BaoStock -> 指数日线最后日期
      - 最后做 max(start, end) 兜底
    """
    name, token = _parse_source_and_token(data_source_cfg)

    if name == "tushare":
        end_date = _resolve_end_date_tushare(start_date, end_date_cfg, token)
    else:
        end_date = _resolve_end_date_baostock(start_date, end_date_cfg)

    # 兜底，避免出现早于 start_date 的错误
    sd = pd.to_datetime(start_date)
    ed = pd.to_datetime(end_date)
    if pd.isna(ed) or ed < sd:
        ed = sd
    return ed.strftime("%Y-%m-%d")


# 为兼容旧代码，保留原函数名（不推荐继续使用）
def last_trade_date_bs(start_date: str, end_date: Optional[str]) -> str:
    # 旧实现的问题：在未登录/失败时可能返回异常日期
    # 这里简化为：若给了 end_date 就返回；否则返回今天
    if end_date:
        return pd.to_datetime(end_date).strftime("%Y-%m-%d")
    return today_str()
