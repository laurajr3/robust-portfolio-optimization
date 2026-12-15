""" 
Functions for retrieving financial price data and computing returns. 
The empirical analysis uses adjusted closing prices and log returns.
With auto_adjust=True, the 'Close' column corresponds to adjusted closing prices. 
Supported data frequencies include daily ('1d'), weekly ('1wk'), and monthly ('1mo') intervals. 
"""

import yfinance as yf
import numpy as np

def get_close_prices(ticker_symbols, start_date, end_date, interval): 
    """Download adjusted closing prices for the selected assets."""

    close_prices = []
    for i in ticker_symbols:
        data = yf.download(i, start=start_date, end=end_date , interval=interval, auto_adjust=True)
        column_close = data["Close"]
        close_prices.append(column_close)
    close_prices = np.column_stack([s.values for s in close_prices])
    return close_prices

def calculate_log_returns(prices):
    """Calculate log returns from asset prices."""

    log_returns = np.diff(np.log(prices), axis=0)
    return log_returns

def get_log_returns_matrix(ticker_symbols, start_date, end_date, interval):
    """Retrieve asset prices and calculate the corresponding log returns."""

    close_prices = get_close_prices(ticker_symbols, start_date, end_date, interval)
    tableRend = calculate_log_returns(close_prices)
    return tableRend

def calculate_simple_returns(prices):
    """Calculate simple returns from asset prices."""

    simple_returns = np.diff(prices, axis=0) / prices[:-1]
    return simple_returns

def get_simple_returns_matrix(ticker_symbols, start_date, end_date, interval):
    """Retrieve asset prices and calculate the corresponding simple returns."""
    
    close_prices = get_close_prices(ticker_symbols, start_date, end_date, interval)
    simple_returns = calculate_simple_returns(close_prices)
    return simple_returns