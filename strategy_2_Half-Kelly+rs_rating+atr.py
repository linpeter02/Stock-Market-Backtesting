import sqlite3
import numpy as np
import pandas as pd

DB_PATH = "us_market_20y.db"

RS_THRESHOLD = 60.0          # RS 強勢門檻
MAX_OPEN_POSITIONS = 10       # 最多同時持有 10 檔股票
TARGET_PAYOFF_RATIO = 3.0    # 設定目標盈虧比 = 3.0
ATR_WINDOW = 14              # ATR 計算天數
STOP_ATR_MULTIPLE = 1      # 停損距離 = 1 * ATR
TARGET_ATR_MULTIPLE = 3    # 停利距離 = 4* ATR (1.5 * 3 = 4.5)


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    hl = df["high"] - df["low"]
    hc = (df["high"] - df["close"].shift(1)).abs()
    lc = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False).mean()
    min_atr = df["close"] * 0.01  # 限制最小 ATR 為股價 1%
    return atr.clip(lower=min_atr)


def load_data_with_rs(db_path: str = DB_PATH) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        "SELECT date, ticker, open, high, low, close, volume FROM daily_prices",
        conn,
    )
    conn.close()

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    g = df.groupby("ticker", group_keys=False)
    df["atr14"] = g.apply(lambda sub: compute_atr(sub, ATR_WINDOW))

    r63 = g["close"].transform(lambda s: s.pct_change(63))
    r126 = g["close"].transform(lambda s: s.pct_change(126))
    r189 = g["close"].transform(lambda s: s.pct_change(189))
    r252 = g["close"].transform(lambda s: s.pct_change(252))
    df["rs_raw"] = 0.4 * r63 + 0.2 * r126 + 0.2 * r189 + 0.2 * r252

    df["rs_rating"] = (df.groupby("date")["rs_raw"].rank(pct=True) * 98 + 1).round(1)
    df["rs_rating_prev"] = df.groupby("ticker")["rs_rating"].shift(1)
    return df


def run_backtest(df: pd.DataFrame, initial_capital: float = 100_000.0):
    dates = sorted(df["date"].unique())
    by_date = {d: grp.set_index("ticker") for d, grp in df.groupby("date")}

    cash = initial_capital
    open_positions = []
    completed_trades = []
    equity_curve = []

    assumed_win_rate = 0.45
    raw_kelly = assumed_win_rate - ((1.0 - assumed_win_rate) / TARGET_PAYOFF_RATIO)
    half_kelly_fraction = max(0.01, raw_kelly * 0.5)

    for current_date in dates[252:]:
        df_curr = by_date[current_date]

        # A. 檢查現有持倉：1.5x ATR 初始停損 / 4.5x ATR 移動停利
        still_open = []
        for pos in open_positions:
            sym = pos["symbol"]
            if sym not in df_curr.index or pd.isna(df_curr.loc[sym, "close"]):
                still_open.append(pos)
                continue

            current_price = float(df_curr.loc[sym, "close"])
            if current_price > pos["peak_price"]:
                pos["peak_price"] = current_price

            init_stop = pos["entry_price"] - pos["stop_distance"]
            trail_stop = pos["peak_price"] - pos["target_distance"]
            active_stop = max(init_stop, trail_stop)

            if current_price <= active_stop:
                exit_price = active_stop
                pnl_amt = (exit_price - pos["entry_price"]) * pos["shares"]
                cash += pos["allocated_capital"] + pnl_amt
                pnl_pct = (exit_price - pos["entry_price"]) / pos["entry_price"] 

                completed_trades.append({"ret": pnl_pct})
            else:
                still_open.append(pos)

        open_positions = still_open

        
        if len(open_positions) < MAX_OPEN_POSITIONS and cash > 0:
            held_syms = {p["symbol"] for p in open_positions}
            current_portfolio_value = cash + sum(
                pos["shares"] * float(df_curr.loc[pos["symbol"], "close"])
                if pos["symbol"] in df_curr.index and pd.notna(df_curr.loc[pos["symbol"], "close"])
                else pos["allocated_capital"]
                for pos in open_positions
            )

            cond = (
                (df_curr["rs_rating_prev"] <60)
                & (df_curr["rs_rating"] >= RS_THRESHOLD)
                & (df_curr["close"] > 0)
                & (df_curr["atr14"] > 0)
            )
            cands = df_curr[cond]

            for sym, row in cands.iterrows():
                if len(open_positions) >= MAX_OPEN_POSITIONS:
                    break
                if sym in held_syms:
                    continue

                curr_p = float(row["close"])
                curr_atr = float(row["atr14"])
                stop_distance = STOP_ATR_MULTIPLE * curr_atr
                target_distance = TARGET_ATR_MULTIPLE * curr_atr

                risk_budget = current_portfolio_value * half_kelly_fraction
                target_shares = risk_budget / stop_distance
                target_allocation = min(target_shares * curr_p, current_portfolio_value * 0.30)
                target_shares = target_allocation / curr_p

                if cash >= target_allocation and target_allocation > 0:
                    cash -= target_allocation
                    open_positions.append({
                        "symbol": sym,
                        "entry_price": curr_p,
                        "peak_price": curr_p,
                        "shares": target_shares,
                        "allocated_capital": target_allocation,
                        "stop_distance": stop_distance,
                        "target_distance": target_distance,
                    })
                    held_syms.add(sym)

        # 記錄每日總資產淨值
        end_equity = cash + sum(
            pos["shares"] * float(df_curr.loc[pos["symbol"], "close"])
            if pos["symbol"] in df_curr.index and pd.notna(df_curr.loc[pos["symbol"], "close"])
            else pos["allocated_capital"]
            for pos in open_positions
        )
        equity_curve.append({"date": current_date, "equity": end_equity})

    # C. 期末強制平倉
    final_df = by_date[dates[-1]]
    for pos in open_positions:
        sym = pos["symbol"]
        last_price = float(final_df.loc[sym, "close"]) if sym in final_df.index and pd.notna(final_df.loc[sym, "close"]) else pos["entry_price"]
        pnl_amt = (last_price - pos["entry_price"]) * pos["shares"]
        cash += pos["allocated_capital"] + pnl_amt
        completed_trades.append({"ret": (last_price - pos["entry_price"]) / pos["entry_price"]})

    # D. 計算並輸出五項指標
    eq = pd.DataFrame(equity_curve).set_index("date")
    eq["peak"] = eq["equity"].cummax()
    eq["dd"] = (eq["equity"] - eq["peak"]) / eq["peak"]

    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 0.1)
    cagr = ((eq["equity"].iloc[-1] / initial_capital) ** (1 / years) - 1) * 100
    mdd = eq["dd"].min() * 100

    tdf = pd.DataFrame(completed_trades)
    win_rate = (tdf["ret"] > 0).mean() * 100 if not tdf.empty else 0.0
    avg_win = tdf[tdf["ret"] > 0]["ret"].mean() if (not tdf.empty and (tdf["ret"] > 0).any()) else 0.0
    avg_loss = abs(tdf[tdf["ret"] <= 0]["ret"].mean()) if (not tdf.empty and (tdf["ret"] <= 0).any()) else 0.0
    payoff_ratio = (avg_win / avg_loss) if avg_loss > 0 else np.nan

    print(f"交易筆數：{len(tdf)}")
    print(f"勝率：{win_rate:.2f}%")
    print(f"盈虧比：{payoff_ratio:.2f}" if pd.notna(payoff_ratio) else "盈虧比：N/A")
    print(f"年化報酬率：{cagr:.2f}%")
    print(f"最大回撤：{mdd:.2f}%")


if __name__ == "__main__":
    data = load_data_with_rs()
    run_backtest(data)