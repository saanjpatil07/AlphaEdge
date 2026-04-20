# data_loader.py
# Fetches historical stock price data from Yahoo Finance
# Computes daily log returns and the covariance matrix

import yfinance as yf
import numpy as np
import pandas as pd


def fetch_stock_data(tickers: list, period: str = "2y") -> pd.DataFrame:
    """
    Download daily closing prices for the given tickers.
    
    Parameters:
        tickers : list of stock symbols e.g. ['AAPL', 'MSFT']
        period  : how far back to go e.g. '1y', '2y', '5y'
    
    Returns:
        DataFrame of daily closing prices (rows = dates, cols = tickers)
    """
    raw = yf.download(tickers, period=period, auto_adjust=True, progress=False)

    # yfinance returns multi-level columns when multiple tickers are given
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw[["Close"]]
        prices.columns = tickers

    # Drop any tickers that failed to download
    prices = prices.dropna(axis=1, how="all")
    prices = prices.dropna()          # drop rows with any missing value

    return prices


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily log returns from price data.
    
    Log return formula:  r_t = ln(P_t / P_{t-1})
    
    Why log returns?
    - They are additive over time
    - They handle compounding naturally
    - They are symmetric around zero (good for statistical models)
    """
    log_returns = np.log(prices / prices.shift(1))
    log_returns = log_returns.dropna()
    return log_returns


def get_stats(returns: pd.DataFrame):
    """
    Compute the expected return vector and covariance matrix.
    
    Expected return (mu):
        Average daily return for each stock, then annualised × 252 trading days
    
    Covariance matrix (G):
        Measures how stocks move together.
        Diagonal entries = variance of each stock (its own risk).
        Off-diagonal entries = covariance between pairs (shared risk).
        Annualised × 252.
    
    Returns:
        mu  : numpy array of shape (n,)   — expected annual returns
        cov : numpy array of shape (n, n) — annual covariance matrix
        tickers : list of ticker names
    """
    tickers = list(returns.columns)
    
    # Annualise: 252 trading days in a year
    mu  = returns.mean().values * 252
    cov = returns.cov().values  * 252

    return mu, cov, tickers


def train_test_split_returns(returns: pd.DataFrame, train_ratio: float = 0.8):
    """
    Split return data into training and testing sets.
    80% train (used to compute mu and cov for optimisation)
    20% test  (used to evaluate how the portfolio actually performed)
    """
    split_idx = int(len(returns) * train_ratio)
    train = returns.iloc[:split_idx]
    test  = returns.iloc[split_idx:]
    return train, test
