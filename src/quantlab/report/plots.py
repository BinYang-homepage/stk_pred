from __future__ import annotations
"""
Plot helpers for cumulative returns and long-short diagnostics.
"""

from typing import Dict
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

__all__ = ["plot_cum_curves", "plot_long_short"]


def _ensure_dir(fp: str):
    d = os.path.dirname(fp)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)

def _trim_leading_idle_days(daily_df: pd.DataFrame) -> pd.DataFrame:
    if daily_df is None or len(daily_df) == 0:
        return daily_df
    s = daily_df.copy()
    s["date"] = pd.to_datetime(s["date"], errors="coerce")
    s["ret"]  = pd.to_numeric(s["ret"], errors="coerce").fillna(0.0)
    s = s.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    nav = (1.0 + s["ret"].values).cumprod()
    active = (np.abs(s["ret"].values) > 1e-15) | (np.abs(nav - 1.0) > 1e-12)
    if not np.any(active):
        return s[["date","ret"]]
    first = int(np.argmax(active))
    return s.iloc[first:][["date","ret"]].reset_index(drop=True)

def _to_cum(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["date","cum"])
    s = df.copy()
    s["date"] = pd.to_datetime(s["date"], errors="coerce")
    s["ret"]  = pd.to_numeric(s["ret"], errors="coerce").fillna(0.0)
    s = s.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    s = _trim_leading_idle_days(s)
    if len(s) == 0:
        return pd.DataFrame(columns=["date","cum"])
    cum = (1.0 + s["ret"].values).cumprod()
    return pd.DataFrame({"date": s["date"].values, "cum": cum})

def plot_cum_curves(series_map: Dict[str, pd.DataFrame], out_png: str, title: str = ""):
    plt.figure(figsize=(10, 5))
    plotted = False
    for name, df in (series_map or {}).items():
        if df is None or len(df) == 0:
            continue
        cur = _to_cum(df)
        if len(cur) == 0:
            continue
        plt.plot(cur["date"], cur["cum"], label=name)
        plotted = True
    if not plotted:
        plt.close(); return
    if title:
        plt.title(title)
    plt.ylabel("Cumulative (× initial)")
    plt.xlabel("Date")
    plt.grid(True, alpha=0.3); plt.legend()
    _ensure_dir(out_png)
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()


def plot_long_short(ls_df: pd.DataFrame, out_png: str, title: str = "Long-Short"):
    if ls_df is None or len(ls_df) == 0:
        return
    s = ls_df.copy()
    s["date"] = pd.to_datetime(s["date"], errors="coerce")
    s = s.dropna(subset=["date"]).sort_values("date")
    ls = pd.to_numeric(s["ls"], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
    if ls.size == 0:
        return
    plt.figure(figsize=(10, 4))
    cum_ls = np.cumprod(1.0 + ls)
    plt.plot(s["date"], cum_ls, label="Long-Short")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.gcf().autofmt_xdate()
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()
