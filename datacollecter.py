import sqlite3
import time
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import yfinance as yf
from tqdm import tqdm
import io
import requests


def get_seed_tickers() -> list[str]:
    """
    取得美股候選股票清單（加上 User-Agent 避免 Wikipedia 403，並附備援清單）。
    """
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        )
    }
    try:
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        tables = pd.read_html(io.StringIO(resp.text))
        tickers = tables[0]["Symbol"].str.replace(".", "-", regex=False).unique().tolist()
        if tickers:
            return tickers
    except Exception as e:
        print(f"抓取 Wikipedia 成分股清單失敗（{e}），改用內建備援清單。")

    # 備援清單（確保即使抓不到網頁也能順利跑測試）
    return [
        "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "BRK-B", "LLY", "AVGO", "TSLA",
        "JPM", "WMT", "XOM", "UNH", "V", "MA", "PG", "COST", "JNJ", "HD",
        "MRK", "ABBV", "BAC", "KO", "PEP", "NFLX", "CRM", "AMD", "TMO", "ORCL",
    ]

DB_PATH = "us_market_20y.db"




def init_db(conn: sqlite3.Connection) -> None:
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS daily_prices (
            date TEXT NOT NULL,
            ticker TEXT NOT NULL,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume REAL,
            dollar_volume REAL,
            shares REAL,
            market_cap REAL,
            PRIMARY KEY (date, ticker)
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_date ON daily_prices(date)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_ticker ON daily_prices(ticker)")
    conn.commit()


def get_existing_tickers(conn: sqlite3.Connection) -> set[str]:
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT ticker FROM daily_prices")
    return {row[0] for row in cursor.fetchall()}


def build_20y_database(years: int = 20, batch_size: int = 25, test_limit: int | None = None) -> None:
    end_date = datetime.today()
    start_date = end_date - timedelta(days=years * 365 + 30)
    start_str = start_date.strftime("%Y-%m-%d")
    end_str = end_date.strftime("%Y-%m-%d")

    tickers = get_seed_tickers()
    if test_limit is not None:
        tickers = tickers[:test_limit]

    conn = sqlite3.connect(DB_PATH)
    init_db(conn)
    existing = get_existing_tickers(conn)

    # 過濾掉已經抓過的股票，方便中斷後重跑
    todo_tickers = [t for t in tickers if t not in existing]
    print(f"總候選數：{len(tickers)} | 已在資料庫：{len(existing)} | 本次待抓：{len(todo_tickers)}")
    print(f"資料區間：{start_str} ~ {end_str}")

    if not todo_tickers:
        conn.close()
        print("所有候選股票都已在資料庫中！")
        return

    for i in tqdm(range(0, len(todo_tickers), batch_size), desc="抓取進度"):
        batch = todo_tickers[i : i + batch_size]

        try:
            data = yf.download(
                batch,
                start=start_str,
                end=end_str,
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
        except Exception as e:
            print(f"\n批次 {i} 下載發生錯誤：{e}")
            time.sleep(2)
            continue

        rows_to_insert = []
        for tk in batch:
            try:
                if len(batch) == 1:
                    df = data.copy()
                else:
                    if tk not in data.columns.get_level_values(0):
                        continue
                    df = data[tk].copy()

                df = df.dropna(subset=["Close", "Volume"])
                if df.empty:
                    continue

                # 嘗試取得歷史股數；若抓不到則以目前股數近似
                t_obj = yf.Ticker(tk)
                shares_series = None
                try:
                    sf = t_obj.get_shares_full(start=start_str)
                    if sf is not None and not sf.empty:
                        sf = sf[~sf.index.duplicated(keep="last")].sort_index()
                        sf.index = sf.index.tz_localize(None).normalize()
                        idx_norm = df.index.tz_localize(None).normalize()
                        shares_series = sf.reindex(idx_norm, method="ffill").bfill()
                        shares_series.index = df.index
                except Exception:
                    shares_series = None

                if shares_series is None or shares_series.isna().all():
                    try:
                        fallback_shares = t_obj.info.get("sharesOutstanding", np.nan)
                    except Exception:
                        fallback_shares = np.nan
                    shares_series = pd.Series(fallback_shares, index=df.index)

                df["dollar_volume"] = df["Close"] * df["Volume"]
                df["shares"] = shares_series.values
                df["market_cap"] = df["Close"] * df["shares"]

                for dt, r in df.iterrows():
                    rows_to_insert.append((
                        dt.strftime("%Y-%m-%d"),
                        tk,
                        float(r["Open"]) if pd.notna(r["Open"]) else None,
                        float(r["High"]) if pd.notna(r["High"]) else None,
                        float(r["Low"]) if pd.notna(r["Low"]) else None,
                        float(r["Close"]) if pd.notna(r["Close"]) else None,
                        float(r["Volume"]) if pd.notna(r["Volume"]) else None,
                        float(r["dollar_volume"]) if pd.notna(r["dollar_volume"]) else None,
                        float(r["shares"]) if pd.notna(r["shares"]) else None,
                        float(r["market_cap"]) if pd.notna(r["market_cap"]) else None,
                    ))
            except Exception:
                continue

        if rows_to_insert:
            cursor = conn.cursor()
            cursor.executemany("""
                INSERT OR REPLACE INTO daily_prices
                (date, ticker, open, high, low, close, volume, dollar_volume, shares, market_cap)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, rows_to_insert)
            conn.commit()

        time.sleep(0.8)  # 適度停頓，降低被 Yahoo 限流的機率

    conn.close()
    print(f"\n建庫完成！資料庫已儲存於：{DB_PATH}")


if __name__ == "__main__":
    # 建議第一次先用 test_limit=20 測試 1 分鐘，確認沒報錯且有寫入資料；
    # 確認無誤後，再把 test_limit=None 跑完整清單。
    build_20y_database(years=20, batch_size=25, test_limit=None)