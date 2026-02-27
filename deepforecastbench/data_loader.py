import yfinance as yf
import pandas as pd

def download_data(ticker="ADANIPOWER.BO", period="5y"):
    df = yf.download(
        ticker,
        period=period,
        interval="1d",
        auto_adjust=False,
        progress=False
    )

    df.columns = df.columns.get_level_values(0)
    df = df.sort_index()
    df.dropna(inplace=True)

    return df