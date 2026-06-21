# quantlab/backtest/topk_t1.py
from __future__ import annotations
from typing import Tuple, Dict, Any
from types import SimpleNamespace

import numpy as np
import pandas as pd


# ---------- Helper: robust casting ----------
def _to_float(x, default=np.nan):
    try:
        if isinstance(x, bool):
            return float(int(x))
        return float(x)
    except Exception:
        return default

def _to_int(x, default=0):
    try:
        if isinstance(x, bool):
            return int(x)
        return int(float(x))
    except Exception:
        return default

def _to_bool(x, default=False):
    if isinstance(x, bool):
        return x
    if isinstance(x, (int, float)):
        return bool(x)
    if isinstance(x, str):
        s = x.strip().lower()
        if s in {"1", "true", "yes", "y", "t"}:
            return True
        if s in {"0", "false", "no", "n", "f"}:
            return False
    return default


# ---------- Helper: cfg normalization ----------
def _normalize_bt_cfg(cfg: Any) -> SimpleNamespace:
    defaults = dict(
        top_k=2,
        hold_days=5,
        fee_bp=20,
        slip_bp=0,
        min_turnover=0.0,
        max_weight=0.10,
        vol_floor=1.0e5,
        max_participation=0.10,
        drop_st=True,
    )
    if isinstance(cfg, SimpleNamespace):
        user = cfg.__dict__
    elif isinstance(cfg, dict):
        user = dict(cfg)
    else:
        user = {k: getattr(cfg, k) for k in dir(cfg) if not k.startswith("_")}

    merged = {**defaults, **user}
    merged["top_k"]             = _to_int(merged.get("top_k"), defaults["top_k"])
    merged["hold_days"]         = _to_int(merged.get("hold_days"), defaults["hold_days"])
    merged["fee_bp"]            = _to_float(merged.get("fee_bp"), defaults["fee_bp"])
    merged["slip_bp"]           = _to_float(merged.get("slip_bp"), defaults["slip_bp"])
    merged["min_turnover"]      = _to_float(merged.get("min_turnover"), defaults["min_turnover"])
    merged["max_weight"]        = _to_float(merged.get("max_weight"), defaults["max_weight"])
    merged["vol_floor"]         = _to_float(merged.get("vol_floor"), defaults["vol_floor"])
    merged["max_participation"] = _to_float(merged.get("max_participation"), defaults["max_participation"])
    merged["drop_st"]           = _to_bool(merged.get("drop_st"), defaults["drop_st"])
    return SimpleNamespace(**merged)


def _to_daily_panel(price_df: pd.DataFrame) -> Dict[pd.Timestamp, pd.DataFrame]:
    price = price_df.copy()
    price["date"] = pd.to_datetime(price["date"])
    for col in ["open","close","roll_vol20","is_tradable","isST","volume_shares"]:
        if col in price.columns:
            price[col] = pd.to_numeric(price[col], errors="coerce")
    # 关键：先按股票时间排序并 ffill close
    price.sort_values(["symbol","date"], inplace=True)
    if "close" in price.columns:
        price["close"] = price.groupby("symbol")["close"].ffill()
    # 恢复到按日期聚合的形式
    price.sort_values(["date","symbol"], inplace=True)
    return {pd.Timestamp(d): g for d, g in price.groupby("date")}



def _nav_from_daily_returns(daily: pd.DataFrame) -> pd.DataFrame:
    daily = daily.copy()
    daily["nav"] = (1.0 + daily["ret"].fillna(0.0)).cumprod()
    return daily[["date", "nav"]]


# ---------- Core backtest ----------
def tplus1_topk_backtest_holdH(
    pred_df: pd.DataFrame,
    price_df: pd.DataFrame,
    cfg: Any,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    T+1 Top-K，持有 H 天到第 H 天收盘卖出；允许多篮子叠加（最多同时持有 H 个在途篮子）。
    费用口径：买入(滑点+买入费)，卖出(卖出费)；使用 _normalize_bt_cfg 的 fee_bp/slip_bp。
    返回：
      - trades_df: ['date','symbol','side','qty','price','amount']
      - nav_df   : ['date','nav']（以日收益累乘得到）
    """
    C = _normalize_bt_cfg(cfg)
    fee_rate  = float(C.fee_bp) / 10000.0
    slip_rate = float(C.slip_bp) / 10000.0
    H = int(C.hold_days)
    K = max(1, int(C.top_k))

    # 1) 预测与价格面板
    preds = pred_df.copy()
    preds["date"] = pd.to_datetime(preds["date"])
    preds["pred"] = pd.to_numeric(preds["pred"], errors="coerce")
    preds = preds.dropna(subset=["pred"]).sort_values(["date", "pred"], ascending=[True, False])

    px_by_day = _to_daily_panel(price_df)
    all_dates = pd.DatetimeIndex(sorted(px_by_day.keys()))
    if len(all_dates) == 0 or len(preds) == 0:
        return (
            pd.DataFrame(columns=["date", "symbol", "side", "qty", "price", "amount"]),
            pd.DataFrame(columns=["date", "nav"]),
        )

    # 2) 交易日导航
    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    def next_trade_date(d, n=1):
        d = pd.Timestamp(d)
        i = date_to_idx.get(d)
        if i is None:
            i = all_dates.searchsorted(d, side="right")
        j = i + n
        return all_dates[j] if 0 <= j < len(all_dates) else None

    # 3) 生成每个信号日的入场/退出篮子
    signal_dates = pd.DatetimeIndex(sorted(pd.to_datetime(preds["date"].unique())))
    entries = []  # [(entry_date, exit_date, top_k_symbols, src_signal_date)]
    for sd in signal_dates:
        e = next_trade_date(sd, 1)
        x = next_trade_date(sd, H)  # sd 的下一交易日为 1；持有 H 天 → sd+H
        if e is not None and x is not None:
            syms = (
                preds.loc[preds["date"] == sd, ["symbol", "pred"]]
                .sort_values("pred", ascending=False)["symbol"]
                .head(K)
                .tolist()
            )
            if len(syms) > 0:
                entries.append((e, x, syms, sd))

    if not entries:
        return (
            pd.DataFrame(columns=["date", "symbol", "side", "qty", "price", "amount"]),
            pd.DataFrame(columns=["date", "nav"]),
        )
    first_entry = entries[0][0]  # <=== 首个入场日

    # 4) 逐日推进，按“篮子”开盘买入、到期收盘卖出
    start_d = entries[0][0]
    end_d   = max(x for _, x, _, _ in entries)
    cal = all_dates[(all_dates >= start_d) & (all_dates <= end_d)]

    INITIAL_EQUITY = 1_000_000.0  # 100万，保证整手下单能成交；不改变收益率口径
    cash = INITIAL_EQUITY
    portfolio_value = INITIAL_EQUITY

    pos_shares: Dict[str, float] = {}
    exit_lots: Dict[tuple, float] = {}  # (symbol, exit_date) -> shares

    trades = []
    daily_ret_rows = []

    for d in cal:
        d = pd.Timestamp(d)
        px_today = px_by_day.get(d)
        if px_today is None:
            daily_ret_rows.append({"date": d, "ret": 0.0})
            continue
        px_idx = px_today.set_index("symbol")

        # 计算当日开始时的总资产（现金 + 持仓市值）
        current_position_value = 0.0
        for sym, shares in pos_shares.items():
            if shares > 0 and sym in px_idx.index:
                current_price = _to_float(px_idx.loc[sym, "close"], np.nan)
                if np.isfinite(current_price) and current_price > 0:
                    current_position_value += shares * current_price
        
        total_assets_start = cash + current_position_value
        
        # 当日总预算：根据持有期H进行分仓
        # 1. 每天最多使用总资产的1/H（H天持有期，每天等权重分仓）
        # 2. 不超过可用现金
        max_budget_by_assets = total_assets_start / H
        max_budget_by_cash = cash
        day_budget_total = min(max_budget_by_assets, max_budget_by_cash)
        day_budget_total = max(0.0, day_budget_total)
        
        # 调试信息
        if len([e for e in entries if e[0] == d]) > 0:
            print(f"[DEBUG] {d.date()}: 总资产={total_assets_start:.2f}, 现金={cash:.2f}, 总预算={day_budget_total:.2f}")
        
        # 开盘买入：今天是某些篮子的 entry_date
        todays_entries = [e for e in entries if e[0] == d]
        if not todays_entries:
            # 没有买入计划，直接进入卖出逻辑
            pass
        else:
            # 计算各篮子的强度（这里简化为均等分配）
            num_baskets = len(todays_entries)
            basket_budget = day_budget_total / max(num_baskets, 1)
            
            for entry_date, exit_date, syms, sd in todays_entries:
                # 篮子预算不超过当前可用现金
                basket_budget = float(min(basket_budget, cash))
                if basket_budget <= 0:
                    print(f"[DEBUG] {d.date()}: 篮子预算为0，跳过")
                    continue
                
                print(f"[DEBUG] {d.date()}: 篮子预算={basket_budget:.2f}, 候选股票数={len(syms)}")

                cols_need = ["symbol", "open", "roll_vol20", "is_tradable", "isST"]
                have = [c for c in cols_need if c in px_today.columns]
                targets = px_today.loc[px_today["symbol"].isin(syms), have].copy()
                if "is_tradable" in targets.columns:
                    targets = targets[targets["is_tradable"] == True]
                if C.drop_st and "isST" in targets.columns:
                    _ist = pd.to_numeric(targets["isST"], errors="coerce")
                    targets = targets[_ist.eq(0) & _ist.notna()]
                if targets.empty:
                    continue

                # 等权分配：每只股票分配相同预算
                if len(targets) == 0:
                    continue
                
                per_stock_budget = basket_budget / len(targets)
                current_cash = cash
                
                for _, r in targets.iterrows():
                    sym = r["symbol"]
                    
                    open_px = _to_float(r.get("open"), np.nan)
                    if not np.isfinite(open_px) or open_px <= 0:
                        continue

                    # 参与率/流动性上限
                    rollv = _to_float(r.get("roll_vol20"), np.nan)
                    if not np.isfinite(rollv) or rollv < float(C.vol_floor):
                        max_sh_by_liq = np.inf
                    else:
                        max_sh_by_liq = max(rollv * float(C.max_participation), 0.0)

                    buy_px = open_px * (1.0 + slip_rate)
                    
                    # 计算能买多少手（整手）
                    unit_cost = 100.0 * buy_px * (1.0 + fee_rate)  # 一手的总成本
                    if unit_cost <= 0 or unit_cost > per_stock_budget:
                        continue
                    
                    max_lots = int(per_stock_budget // unit_cost)
                    if max_lots <= 0:
                        continue
                    
                    tgt_sh = max_lots * 100.0  # 整手
                    
                    # 流动性限制
                    if np.isfinite(max_sh_by_liq):
                        tgt_sh = min(tgt_sh, max_sh_by_liq)
                        tgt_sh = np.floor(tgt_sh / 100.0) * 100.0  # 重新整手化

                    if tgt_sh <= 0:
                        continue
                        
                    amt = tgt_sh * buy_px
                    fee = abs(amt) * fee_rate
                    total_cost = amt + fee
                    
                    # 检查是否有足够资金买入
                    if total_cost > current_cash:
                        print(f"[DEBUG] {d.date()}: 资金不足，跳过 {sym}，需要 {total_cost:.2f}，可用 {current_cash:.2f}")
                        continue

                    current_cash -= total_cost
                    pos_shares[sym] = pos_shares.get(sym, 0.0) + tgt_sh  # 累加持仓
                    exit_lots[(sym, exit_date)] = exit_lots.get((sym, exit_date), 0.0) + tgt_sh  # 累加卖出计划
                    trades.append({"date": d, "symbol": sym, "side": "BUY",
                                   "qty": float(tgt_sh), "price": float(buy_px), "amount": -float(amt)})
                    print(f"[DEBUG] {d.date()}: 买入 {sym} {tgt_sh}股 @ {buy_px:.4f}, 花费={total_cost:.2f}")
                
                # 更新现金余额
                cash = current_cash

        # 收盘卖出：今天是某些篮子的 exit_date
        if exit_lots:
            to_del, to_add = [], []  # 用于处理延后卖出
            for (sym, xdate), lot_sh in list(exit_lots.items()):
                if xdate != d:
                    continue
                close_px = _to_float(px_idx.at[sym, "close"]) if sym in px_idx.index else np.nan
                if not np.isfinite(close_px):
                    # 没收盘价则延后到下一交易日再尝试
                    next_d = next_trade_date(d, 1)
                    if next_d is not None:
                        to_add.append(((sym, next_d), lot_sh))
                        to_del.append((sym, xdate))
                        print(f"[DEBUG] {d.date()}: {sym} 收盘价异常，延后到 {next_d.date()} 卖出")
                    else:
                        to_del.append((sym, xdate))
                        print(f"[WARNING] {d.date()}: {sym} 收盘价异常且无下一交易日，跳过卖出")
                    continue
                
                # 检查持仓是否足够
                current_pos = pos_shares.get(sym, 0.0)
                if current_pos < lot_sh:
                    print(f"[WARNING] {d.date()}: {sym} 持仓不足，当前持仓={current_pos}，计划卖出={lot_sh}")
                    # 只卖出实际持仓数量
                    lot_sh = current_pos
                    if lot_sh <= 0:
                        to_del.append((sym, xdate))
                        continue
                
                amt = lot_sh * close_px
                fee = abs(amt) * fee_rate
                cash += (amt - fee)
                pos_shares[sym] = max(pos_shares.get(sym, 0.0) - lot_sh, 0.0)
                to_del.append((sym, xdate))
                trades.append({"date": d, "symbol": sym, "side": "SELL",
                               "qty": float(lot_sh), "price": float(close_px), "amount": float(amt)})
                print(f"[DEBUG] {d.date()}: 卖出 {sym} {lot_sh}股 @ {close_px:.4f}, 收入={amt:.2f}")
            
            # 统一处理延后卖出：删除已处理的，添加延后的
            for key in to_del:
                if key in exit_lots:
                    del exit_lots[key]
            for (sym, next_date), sh in to_add:
                exit_lots[(sym, next_date)] = exit_lots.get((sym, next_date), 0.0) + sh

        # 计算当日收盘后的权益与日收益
        pv_today = cash
        for sym, sh in pos_shares.items():
            if sh <= 0:
                continue
            close_px = _to_float(px_idx.at[sym, "close"]) if sym in px_idx.index else np.nan
            if np.isfinite(close_px):
                pv_today += sh * close_px
            else:
                # 如果当日没有价格数据，使用最近的有效价格计算市值
                # 这样可以保持资产计算的连续性，避免因价格缺失导致的资产跳跃
                for hist_date in reversed(all_dates):
                    if hist_date >= d:
                        continue
                    hist_px = px_by_day.get(hist_date)
                    if hist_px is not None and sym in hist_px["symbol"].values:
                        hist_row = hist_px[hist_px["symbol"] == sym].iloc[0]
                        hist_cp = _to_float(hist_row.get("close"), np.nan)
                        if np.isfinite(hist_cp) and hist_cp > 0:
                            pv_today += sh * hist_cp
                            print(f"[DEBUG] {d.date()}: {sym} 当日无价格，使用历史价格 {hist_cp:.4f} 计算市值")
                            break

        day_ret = (pv_today - portfolio_value) / portfolio_value if portfolio_value > 0 else 0.0
        portfolio_value = pv_today
        daily_ret_rows.append({"date": d, "ret": float(day_ret)})
        
        # 输出每日收盘后的总资产
        print(f"[DEBUG] {d.date()}: 收盘后总资产={pv_today:.2f}, 日收益={day_ret:.4%}")

    # 处理到期未卖出的持仓（强制平仓）
    # 使用回测期间的最后一天，而不是价格数据的最后一天
    final_date = end_d if 'end_d' in locals() else (all_dates[-1] if not all_dates.empty else None)
    if final_date and exit_lots:
        print(f"[INFO] 处理到期未卖出持仓，共 {len(exit_lots)} 个待处理")
        processed_keys = []  # 记录已处理的exit_lots键
        
        # 获取最后一天的价格数据
        final_px = px_by_day.get(final_date)
        if final_px is not None:
            final_px_idx = final_px.set_index("symbol")
        else:
            final_px_idx = None
        
        for (sym, xdate), planned_sh in list(exit_lots.items()):
            # 使用实际持仓数量，而不是计划数量
            actual_sh = pos_shares.get(sym, 0.0)
            if actual_sh <= 0:
                processed_keys.append((sym, xdate))  # 标记为已处理
                print(f"[INFO] {sym} 无持仓，跳过强制平仓")
                continue
            
            # 获取最后一天的价格数据
            cp = None
            if final_px_idx is not None and sym in final_px_idx.index:
                cp = _to_float(final_px_idx.at[sym, "close"], np.nan)
                if not np.isfinite(cp) or cp <= 0:
                    cp = None
            
            # 如果最后一天价格异常，使用最近的非异常收盘价
            if cp is None:
                # 查找历史有效价格
                for hist_date in reversed(all_dates):
                    if hist_date >= final_date:
                        continue
                    hist_px = px_by_day.get(hist_date)
                    if hist_px is not None and sym in hist_px["symbol"].values:
                        hist_row = hist_px[hist_px["symbol"] == sym].iloc[0]
                        hist_cp = _to_float(hist_row.get("close"), np.nan)
                        if np.isfinite(hist_cp) and hist_cp > 0:
                            cp = hist_cp
                            print(f"[INFO] {sym} 最后一天价格异常，强制平仓使用最近收盘价 {cp:.4f}")
                            break
                
                if cp is None:
                    print(f"[WARNING] {sym} 无法找到有效价格，跳过强制平仓")
                    processed_keys.append((sym, xdate))
                    continue
            
            if cp is not None and cp > 0:
                # 强制卖出
                sell_px = cp  # 使用收盘价，不考虑滑点（强制平仓）
                amt_gross = actual_sh * sell_px
                fee = abs(amt_gross) * fee_rate
                amt_net = amt_gross - fee
                
                # 更新持仓
                pos_shares[sym] = 0.0  # 强制平仓，全部卖出
                
                # 更新现金
                cash += amt_net
                
                # 记录强制卖出交易
                trades.append({
                    "date": final_date, "symbol": sym, "side": "SELL", "qty": float(actual_sh),
                    "price": float(sell_px), "amount": float(amt_net)
                })
                
                processed_keys.append((sym, xdate))  # 标记为已处理
                print(f"[INFO] 强制平仓 {sym}: {actual_sh}股 @ {sell_px:.4f}, 收入={amt_net:.2f}")
            else:
                print(f"[WARNING] 无法获取 {sym} 任何价格数据，持仓 {actual_sh} 股未处理")
        
        # 清理已处理的exit_lots条目
        for key in processed_keys:
            if key in exit_lots:
                del exit_lots[key]

    # 输出
    trades_df = pd.DataFrame(trades)
    if len(trades_df) > 0:
        trades_df["date"] = pd.to_datetime(trades_df["date"])
        trades_df = trades_df.sort_values("date").reset_index(drop=True)
    else:
        trades_df = pd.DataFrame(columns=["date","symbol","side","qty","price","amount"])

    daily_df = pd.DataFrame(daily_ret_rows)
    if len(daily_df) > 0:
        daily_df["date"] = pd.to_datetime(daily_df["date"])
        daily_df = daily_df.sort_values("date").reset_index(drop=True)
        # === 新增：源头裁剪到首个入场日及之后 ===
        daily_df = daily_df[daily_df["date"] >= first_entry].reset_index(drop=True)
    else:
        daily_df = pd.DataFrame(columns=["date","ret"])

    nav_df = _nav_from_daily_returns(daily_df)
    return trades_df, nav_df


def equal_weight_benchmark(
    val_df: pd.DataFrame,
    price_df: pd.DataFrame,
    cfg: dict,
    use_fees: bool = True,
) -> pd.DataFrame:
    """
    等权重基准：每个 round 第一天等权重买入所有可交易股票，持有到 round 最后一天
    不计算费用和滑点，每日根据收盘价计算持仓市值
    """
    C = _normalize_bt_cfg(cfg)
    drop_st = bool(C.drop_st)

    p = price_df.copy()
    p["date"] = pd.to_datetime(p["date"])
    all_dates = pd.DatetimeIndex(sorted(pd.to_datetime(p["date"].unique())))
    if len(all_dates) == 0:
        return pd.DataFrame(columns=["date", "nav"])

    # 获取 round 的日期范围（val_df 的日期范围）
    signal_dates = pd.DatetimeIndex(sorted(pd.to_datetime(val_df["date"].unique())))
    if len(signal_dates) == 0:
        return pd.DataFrame(columns=["date", "nav"])
    
    round_start_date = signal_dates.min()
    round_end_date = signal_dates.max()
    
    # Round 第一天：T+1 买入（即 round_start_date 的下一个交易日）
    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    def next_trade_date(d, n=1):
        d = pd.Timestamp(d)
        i = date_to_idx.get(d)
        if i is None:
            i = all_dates.searchsorted(d, side="right")
        j = i + n
        return all_dates[j] if 0 <= j < len(all_dates) else None
    
    buy_date = next_trade_date(round_start_date, 1)
    if buy_date is None:
        return pd.DataFrame(columns=["date", "nav"])
    
    # 获取需要记录 NAV 的日期范围（从买入日到 round 最后一天）
    record_dates = all_dates[(all_dates >= buy_date) & (all_dates <= round_end_date)]
    if len(record_dates) == 0:
        return pd.DataFrame(columns=["date", "nav"])
    
    # 第一天：等权重买入所有可交易股票
    px_buy_day = p[p["date"] == buy_date].copy()
    if "is_tradable" in px_buy_day.columns:
        px_buy_day = px_buy_day[px_buy_day["is_tradable"] == True]
    if drop_st and "isST" in px_buy_day.columns:
        _ist = pd.to_numeric(px_buy_day["isST"], errors="coerce")
        px_buy_day = px_buy_day[_ist.eq(0) & _ist.notna()]
    
    if px_buy_day.empty:
        return pd.DataFrame(columns=["date", "nav"])
    
    # 等权重买入：总资金等分给所有股票
    initial_capital = 1.0
    num_stocks = len(px_buy_day)
    per_stock_budget = initial_capital / num_stocks
    
    # 计算每只股票的买入股数（不计算费用和滑点）
    holdings = {}  # {symbol: shares}
    for _, row in px_buy_day.iterrows():
        sym = row["symbol"]
        open_px = _to_float(row.get("open"), np.nan)
        if not np.isfinite(open_px) or open_px <= 0:
            continue
        
        # 计算能买多少股（不考虑整手，不考虑费用和滑点）
        shares = per_stock_budget / open_px
        if shares > 0:
            holdings[sym] = shares
    
    if len(holdings) == 0:
        return pd.DataFrame(columns=["date", "nav"])
    
    # 每日计算持仓市值（收盘价）
    daily_nav_rows = []
    for d in record_dates:
        px_today = p[p["date"] == d].copy()
        px_today_idx = px_today.set_index("symbol") if len(px_today) > 0 else None
        
        # 计算当日持仓市值
        position_value = 0.0
        for sym, shares in holdings.items():
            if shares <= 0:
                continue
            if px_today_idx is None or sym not in px_today_idx.index:
                # 如果没有价格数据，使用最近的有效价格
                continue
            
            close_px = _to_float(px_today_idx.at[sym, "close"], np.nan)
            if not np.isfinite(close_px) or close_px <= 0:
                continue
            
            # 持仓市值 = 持股数量 × 收盘价（不计算费用）
            position_value += shares * close_px
        
        # NAV = 持仓市值（买入后现金为0，总资产就是持仓市值）
        daily_nav_rows.append({"date": d, "nav": float(position_value)})
    
    nav_df = pd.DataFrame(daily_nav_rows)
    if len(nav_df) > 0:
        nav_df["date"] = pd.to_datetime(nav_df["date"])
        nav_df = nav_df.sort_values("date").reset_index(drop=True)
    else:
        nav_df = pd.DataFrame(columns=["date", "nav"])
    
    return nav_df


