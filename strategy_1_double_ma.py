import sqlite3
import numpy as np
import pandas as pd

DB_PATH = "us_market_20y.db"


def load_data_ma(db_path: str = DB_PATH) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        "SELECT date, ticker, open, high, low, close, volume FROM daily_prices",
        conn,
    )
    conn.close()

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    g = df.groupby("ticker", group_keys=False)
    df["ma20"] = g["close"].transform(lambda s: s.rolling(20).mean())
    df["ma60"] = g["close"].transform(lambda s: s.rolling(60).mean())
    df["ma20_prev"] = g["ma20"].shift(1)
    df["ma60_prev"] = g["ma60"].shift(1)
    return df


def run_backtest(
    df: pd.DataFrame,
    initial_capital: float = 100_000.0,
    max_positions: int = 10,
    alloc_pct: float = 0.10,
):
    dates = sorted(df["date"].unique())
    by_date = {d: grp.set_index("ticker") for d, grp in df.groupby("date")}

    cash = initial_capital
    positions = {}
    equity_curve = []
    trades = []

    # 從第 252 個交易日起算，與其他策略保持相同回測區間
    for i in range(252, len(dates) - 1):
        d_prev = dates[i]
        d_curr = dates[i + 1]
        df_prev = by_date[d_prev]
        df_curr = by_date[d_curr]

        # 1. 出場檢查：20MA 向下跌破 60MA（死亡交叉）
        for tk in list(positions.keys()):
            if tk not in df_curr.index or tk not in df_prev.index:
                continue
            pos = positions[tk]
            prev_row = df_prev.loc[tk]
            curr_row = df_curr.loc[tk]

            cross_down = (
                pd.notna(prev_row["ma20"])
                and pd.notna(prev_row["ma60"])
                and pd.notna(prev_row["ma20_prev"])
                and pd.notna(prev_row["ma60_prev"])
                and (prev_row["ma20_prev"] >= prev_row["ma60_prev"])
                and (prev_row["ma20"] < prev_row["ma60"])
            )

            if cross_down:
                exit_price = curr_row["open"] if pd.notna(curr_row["open"]) else curr_row["close"]
                if pd.notna(exit_price) and exit_price > 0:
                    cash += pos["shares"] * float(exit_price)
                    ret = (float(exit_price) / pos["entry_price"]) - 1.0
                    trades.append({"ret": ret})
                    del positions[tk]

        # 2. 計算目前總資產
        total_equity = cash
        for tk, pos in positions.items():
            if tk in df_prev.index and pd.notna(df_prev.loc[tk, "close"]):
                total_equity += pos["shares"] * float(df_prev.loc[tk, "close"])

        # 3. 進場篩選：20MA 向上穿越 60MA（黃金交叉），不使用 RS Rating
        slots_left = max_positions - len(positions)
        if slots_left > 0 and cash > 0:
            cond = (
                (df_prev["ma20_prev"] <= df_prev["ma60_prev"])
                & (df_prev["ma20"] > df_prev["ma60"])
                & (df_prev["close"] > 0)
            )
            cands = df_prev[cond]

            for tk, row in cands.iterrows():
                if slots_left <= 0 or cash <= 0:
                    break
                if tk in positions or tk not in df_curr.index:
                    continue
                entry_price = df_curr.loc[tk, "open"]
                if pd.isna(entry_price) or entry_price <= 0:
                    continue

                target_amt = min(total_equity * alloc_pct, cash)
                shares = target_amt / float(entry_price)
                if shares <= 0:
                    continue

                cash -= shares * float(entry_price)
                positions[tk] = {
                    "shares": shares,
                    "entry_price": float(entry_price),
                }
                slots_left -= 1

        # 4. 記錄當日收盤總資產
        end_equity = cash
        for tk, pos in positions.items():
            if tk in df_prev.index and pd.notna(df_prev.loc[tk, "close"]):
                end_equity += pos["shares"] * float(df_prev.loc[tk, "close"])
        equity_curve.append({"date": d_prev, "equity": end_equity})

    eq = pd.DataFrame(equity_curve).set_index("date")
    eq["peak"] = eq["equity"].cummax()
    eq["dd"] = (eq["equity"] - eq["peak"]) / eq["peak"]

    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 0.1)
    cagr = ((eq["equity"].iloc[-1] / initial_capital) ** (1 / years) - 1) * 100
    mdd = eq["dd"].min() * 100

    tdf = pd.DataFrame(trades)
    win_rate = (tdf["ret"] > 0).mean() * 100 if not tdf.empty else 0.0
    avg_win = tdf[tdf["ret"] > 0]["ret"].mean() if (not tdf.empty and (tdf["ret"] > 0).any()) else 0.0
    avg_loss = abs(tdf[tdf["ret"] <= 0]["ret"].mean()) if (not tdf.empty and (tdf["ret"] <= 0).any()) else 0.0
    payoff_ratio = (avg_win / avg_loss) if avg_loss > 0 else np.nan

    print("=== 純雙均線策略（20/60MA 金叉買、死叉賣）===")
    print(f"交易筆數：{len(tdf)}")
    print(f"勝率：{win_rate:.2f}%")
    print(f"盈虧比：{payoff_ratio:.2f}" if pd.notna(payoff_ratio) else "盈虧比：N/A")
    print(f"年化報酬率：{cagr:.2f}%")
    print(f"最大回撤：{mdd:.2f}%")


if __name__ == "__main__":
    data = load_data_ma()
    run_backtest(data)