import sqlite3
import numpy as np
import pandas as pd

DB_PATH = "us_market_20y.db"


def compute_xirr(cashflows: list[tuple[pd.Timestamp, float]]) -> float:
    """使用二分法計算精確的 XIRR（年化內部報酬率）"""
    t0 = cashflows[0][0]
    times = np.array([(d - t0).days / 365.25 for d, _ in cashflows], dtype=float)
    amounts = np.array([amt for _, amt in cashflows], dtype=float)

    def npv(rate: float) -> float:
        return np.sum(amounts / ((1.0 + rate) ** times))

    low, high = -0.99, 5.0
    for _ in range(80):
        mid = (low + high) / 2.0
        if npv(mid) > 0:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def load_benchmark_series(db_path: str = DB_PATH) -> pd.Series:
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        "SELECT date, ticker, close FROM daily_prices",
        conn,
    )
    conn.close()

    df["date"] = pd.to_datetime(df["date"])
    tickers = set(df["ticker"].unique())

    if "SPY" in tickers:
        bench = df[df["ticker"] == "SPY"].sort_values("date").set_index("date")["close"]
        print("大盤基準：使用資料庫中的 SPY")
    elif "^GSPC" in tickers:
        bench = df[df["ticker"] == "^GSPC"].sort_values("date").set_index("date")["close"]
        print("大盤基準：使用資料庫中的 ^GSPC")
    else:
        # 若無大盤指數，使用所有成分股每日平均報酬合成「等權重 S&P 500 指數」
        df = df.sort_values(["ticker", "date"])
        df["ret"] = df.groupby("ticker")["close"].pct_change()
        daily_mean_ret = df.groupby("date")["ret"].mean().fillna(0.0)
        bench = (1.0 + daily_mean_ret).cumprod() * 100.0
        print("大盤基準：未偵測到 SPY/^GSPC，自動合成等權重大盤指數")

    # 對齊主動策略起點（從第 252 個交易日開始）
    return bench.iloc[252:].dropna()


def run_benchmark_and_dca(
    bench: pd.Series,
    lump_sum_capital: float = 100_000.0,
    monthly_dca_amt: float = 1_000.0,
):
    years = max((bench.index[-1] - bench.index[0]).days / 365.25, 0.1)

    # -------------------------------------------------------------
    # 1. 對照組 A：大盤一次性投入 (Buy & Hold)
    # -------------------------------------------------------------
    bh_equity = lump_sum_capital * (bench / bench.iloc[0])
    bh_peak = bh_equity.cummax()
    bh_dd = (bh_equity - bh_peak) / bh_peak
    bh_cagr = ((bh_equity.iloc[-1] / lump_sum_capital) ** (1 / years) - 1) * 100
    bh_mdd = bh_dd.min() * 100

    print("\n=== 對照組 A：大盤一次性投入（Buy & Hold）===")
    print(f"總投入本金：${lump_sum_capital:,.0f}")
    print(f"期末總資產：${bh_equity.iloc[-1]:,.0f}")
    print(f"年化報酬率：{bh_cagr:.2f}%")
    print(f"最大回撤：{bh_mdd:.2f}%")

    # -------------------------------------------------------------
    # 2. 對照組 B：定期定額 (Monthly DCA)
    # -------------------------------------------------------------
    total_shares = 0.0
    total_invested = 0.0
    cashflows = []
    dca_equity_curve = []
    last_month = None

    for dt, price in bench.items():
        curr_month = (dt.year, dt.month)
        if curr_month != last_month:
            last_month = curr_month
            total_shares += monthly_dca_amt / float(price)
            total_invested += monthly_dca_amt
            cashflows.append((dt, -monthly_dca_amt))

        dca_equity_curve.append({"date": dt, "equity": total_shares * float(price)})

    dca_df = pd.DataFrame(dca_equity_curve).set_index("date")
    final_dca_value = float(dca_df["equity"].iloc[-1])
    cashflows.append((bench.index[-1], final_dca_value))

    dca_xirr = compute_xirr(cashflows) * 100
    dca_roi = (final_dca_value / total_invested - 1.0) * 100

    # DCA 帳戶淨值回撤（衡量中途帳面縮水幅度）
    dca_peak = dca_df["equity"].cummax()
    dca_mdd = ((dca_df["equity"] - dca_peak) / dca_peak).min() * 100

    print("\n=== 對照組 B：定期定額（每月 DCA）===")
    print(f"扣款次數：{len(cashflows) - 1} 期（每月 ${monthly_dca_amt:,.0f}）")
    print(f"總投入本金：${total_invested:,.0f}")
    print(f"期末總資產：${final_dca_value:,.0f}")
    print(f"累積總報酬率：{dca_roi:.2f}%")
    print(f"真實年化報酬率 (XIRR)：{dca_xirr:.2f}%")
    print(f"帳戶最大回撤：{dca_mdd:.2f}%")


if __name__ == "__main__":
    bench_series = load_benchmark_series()
    run_benchmark_and_dca(bench_series, lump_sum_capital=100_000.0, monthly_dca_amt=1_000.0)