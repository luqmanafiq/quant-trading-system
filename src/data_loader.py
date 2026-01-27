"""
Data loading and preprocessing module.
Handles fetching historical price data and preparing it for analysis.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from typing import List, Tuple
from datetime import datetime


class DataLoader:
    """Fetch and preprocess market data for backtesting."""
    
    def __init__(self, symbols: List[str], start_date: str, end_date: str):
        """
        Initialize data loader.
        
        Args:
            symbols: List of ticker symbols
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
        """
        self.symbols = symbols
        self.start_date = start_date
        self.end_date = end_date
        self.data = None
        
    def fetch_data(self) -> pd.DataFrame:
        """
        Download historical price data from Yahoo Finance.
        
        Returns:
            DataFrame with adjusted close prices
        """
        print(f"Fetching data for {self.symbols}...")
        
        # Download data for all symbols
        data = yf.download(
            self.symbols,
            start=self.start_date,
            end=self.end_date,
            progress=False
        )
        
        # Extract adjusted close prices
        if len(self.symbols) == 1:
            prices = data['Adj Close'].to_frame()
            prices.columns = self.symbols
        else:
            prices = data['Adj Close']
        
        # Handle missing data
        prices = prices.fillna(method='ffill').fillna(method='bfill')
        
        self.data = prices
        print(f"Downloaded {len(prices)} days of data")
        
        return prices
    
    def calculate_returns(self) -> pd.DataFrame:
        """Calculate log returns."""
        if self.data is None:
            self.fetch_data()
        
        returns = np.log(self.data / self.data.shift(1))
        return returns.dropna()
    
    def get_pairs(self) -> List[Tuple[str, str]]:
        """
        Generate all possible pairs from symbols.
        
        Returns:
            List of (symbol1, symbol2) tuples
        """
        pairs = []
        for i in range(len(self.symbols)):
            for j in range(i + 1, len(self.symbols)):
                pairs.append((self.symbols[i], self.symbols[j]))
        return pairs
    
    def test_cointegration(self, pair: Tuple[str, str]) -> Tuple[float, bool]:
        """
        Test if a pair of assets is cointegrated using Engle-Granger test.
        
        Args:
            pair: Tuple of two symbols
            
        Returns:
            (p_value, is_cointegrated)
        """
        from statsmodels.tsa.stattools import coint
        
        if self.data is None:
            self.fetch_data()
        
        s1 = self.data[pair[0]]
        s2 = self.data[pair[1]]
        
        # Perform cointegration test
        score, pvalue, _ = coint(s1, s2)
        
        # Typically use 5% significance level
        is_cointegrated = pvalue < 0.05
        
        return pvalue, is_cointegrated