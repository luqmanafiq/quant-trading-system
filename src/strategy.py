"""
Trading strategy implementation.
Pairs trading using mean reversion with z-score signals.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional
from sklearn.linear_model import LinearRegression


class PairsTradingStrategy:
    """
    Statistical arbitrage strategy using pairs trading.
    
    Strategy Logic:
    1. Calculate hedge ratio between two assets
    2. Compute spread and its z-score
    3. Enter positions when z-score exceeds threshold
    4. Exit when spread reverts to mean
    """
    
    def __init__(
        self,
        lookback: int = 60,
        entry_z: float = 2.0,
        exit_z: float = 0.5,
        stop_loss_z: float = 4.0
    ):
        """
        Initialize strategy parameters.
        
        Args:
            lookback: Rolling window for statistics calculation
            entry_z: Z-score threshold for entry
            exit_z: Z-score threshold for exit
            stop_loss_z: Z-score threshold for stop loss
        """
        self.lookback = lookback
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.stop_loss_z = stop_loss_z
        
    def calculate_hedge_ratio(
        self,
        s1: pd.Series,
        s2: pd.Series
    ) -> float:
        """
        Calculate optimal hedge ratio using linear regression.
        
        Args:
            s1: Price series for asset 1
            s2: Price series for asset 2
            
        Returns:
            Hedge ratio (beta)
        """
        model = LinearRegression()
        model.fit(s2.values.reshape(-1, 1), s1.values)
        return model.coef_[0]
    
    def calculate_spread(
        self,
        s1: pd.Series,
        s2: pd.Series,
        hedge_ratio: float
    ) -> pd.Series:
        """
        Calculate spread between two assets.
        
        Args:
            s1: Price series for asset 1
            s2: Price series for asset 2
            hedge_ratio: Hedge ratio from regression
            
        Returns:
            Spread series
        """
        return s1 - hedge_ratio * s2
    
    def calculate_zscore(self, series: pd.Series, window: int) -> pd.Series:
        """
        Calculate rolling z-score.
        
        Args:
            series: Input series
            window: Rolling window size
            
        Returns:
            Z-score series
        """
        rolling_mean = series.rolling(window=window).mean()
        rolling_std = series.rolling(window=window).std()
        zscore = (series - rolling_mean) / rolling_std
        return zscore
    
    def generate_signals(
        self,
        s1: pd.Series,
        s2: pd.Series
    ) -> pd.DataFrame:
        """
        Generate trading signals for a pair.
        
        Args:
            s1: Price series for asset 1
            s2: Price series for asset 2
            
        Returns:
            DataFrame with signals and related data
        """
        # Calculate hedge ratio using initial period
        hedge_ratio = self.calculate_hedge_ratio(
            s1[:self.lookback],
            s2[:self.lookback]
        )
        
        # Calculate spread and z-score
        spread = self.calculate_spread(s1, s2, hedge_ratio)
        zscore = self.calculate_zscore(spread, self.lookback)
        
        # Initialize signals
        signals = pd.DataFrame(index=s1.index)
        signals['s1'] = s1
        signals['s2'] = s2
        signals['spread'] = spread
        signals['zscore'] = zscore
        signals['hedge_ratio'] = hedge_ratio
        
        # Generate position signals
        # 1 = Long spread (long s1, short s2)
        # -1 = Short spread (short s1, long s2)
        # 0 = No position
        signals['position'] = 0
        
        # Entry signals
        signals.loc[zscore > self.entry_z, 'position'] = -1  # Short spread
        signals.loc[zscore < -self.entry_z, 'position'] = 1   # Long spread
        
        # Exit signals (mean reversion)
        signals.loc[abs(zscore) < self.exit_z, 'position'] = 0
        
        # Stop loss
        signals.loc[zscore > self.stop_loss_z, 'position'] = 0
        signals.loc[zscore < -self.stop_loss_z, 'position'] = 0
        
        # Forward fill positions (hold until exit signal)
        signals['position'] = signals['position'].replace(0, np.nan).fillna(method='ffill').fillna(0)
        
        # Calculate position changes (trades)
        signals['trade'] = signals['position'].diff()
        
        return signals
    
    def calculate_pnl(
        self,
        signals: pd.DataFrame,
        transaction_cost: float = 0.001
    ) -> pd.DataFrame:
        """
        Calculate P&L for the strategy.
        
        Args:
            signals: DataFrame with signals
            transaction_cost: Transaction cost as % of trade value
            
        Returns:
            DataFrame with P&L calculations
        """
        # Calculate returns
        s1_returns = signals['s1'].pct_change()
        s2_returns = signals['s2'].pct_change()
        
        # Position in asset 1 and 2
        # When position = 1: Long s1, Short s2
        # When position = -1: Short s1, Long s2
        signals['s1_position'] = signals['position']
        signals['s2_position'] = -signals['position'] * signals['hedge_ratio']
        
        # Strategy returns
        signals['s1_pnl'] = signals['s1_position'].shift(1) * s1_returns
        signals['s2_pnl'] = signals['s2_position'].shift(1) * s2_returns
        signals['gross_pnl'] = signals['s1_pnl'] + signals['s2_pnl']
        
        # Transaction costs
        signals['costs'] = abs(signals['trade']) * transaction_cost
        signals['net_pnl'] = signals['gross_pnl'] - signals['costs']
        
        # Cumulative returns
        signals['cumulative_pnl'] = (1 + signals['net_pnl']).cumprod()
        
        return signals