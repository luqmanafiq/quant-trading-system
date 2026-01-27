"""
Risk management module.
Controls position sizing and risk limits.
"""

import pandas as pd
import numpy as np


class RiskManager:
    """
    Manages risk controls and position sizing.
    """
    
    def __init__(
        self,
        max_position_size: float = 0.2,
        max_leverage: float = 2.0,
        max_drawdown: float = 0.15,
        position_limit: int = 5
    ):
        """
        Initialize risk manager.
        
        Args:
            max_position_size: Maximum % of capital per position
            max_leverage: Maximum leverage allowed
            max_drawdown: Maximum drawdown before stopping
            position_limit: Maximum number of concurrent positions
        """
        self.max_position_size = max_position_size
        self.max_leverage = max_leverage
        self.max_drawdown = max_drawdown
        self.position_limit = position_limit
        
    def calculate_position_size(
        self,
        capital: float,
        volatility: float,
        target_risk: float = 0.02
    ) -> float:
        """
        Calculate position size based on volatility targeting.
        
        Args:
            capital: Available capital
            volatility: Asset volatility
            target_risk: Target risk per trade
            
        Returns:
            Position size in dollars
        """
        if volatility == 0:
            return 0
        
        # Kelly criterion inspired sizing
        position_size = (capital * target_risk) / volatility
        
        # Apply maximum position size limit
        max_size = capital * self.max_position_size
        position_size = min(position_size, max_size)
        
        return position_size
    
    def apply_risk_controls(self, signals: pd.DataFrame) -> pd.DataFrame:
        """
        Apply risk management rules to trading signals.
        
        Args:
            signals: DataFrame with trading signals
            
        Returns:
            Modified signals DataFrame with risk controls
        """
        # Calculate rolling volatility
        returns = signals['net_pnl'].fillna(0)
        volatility = returns.rolling(window=20).std()
        
        # Check drawdown
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        
        # Stop trading if max drawdown exceeded
        signals.loc[drawdown < -self.max_drawdown, 'position'] = 0
        
        # Limit leverage
        signals['total_exposure'] = (
            abs(signals['s1_position']) + 
            abs(signals['s2_position'])
        )
        
        # Scale down positions if leverage too high
        excess_leverage = signals['total_exposure'] > self.max_leverage
        if excess_leverage.any():
            scale_factor = self.max_leverage / signals.loc[excess_leverage, 'total_exposure']
            signals.loc[excess_leverage, 'position'] *= scale_factor
        
        return signals
    
    def calculate_var(
        self,
        returns: pd.Series,
        confidence: float = 0.95
    ) -> float:
        """
        Calculate Value at Risk (VaR).
        
        Args:
            returns: Series of returns
            confidence: Confidence level
            
        Returns:
            VaR value
        """
        return np.percentile(returns.dropna(), (1 - confidence) * 100)
    
    def calculate_cvar(
        self,
        returns: pd.Series,
        confidence: float = 0.95
    ) -> float:
        """
        Calculate Conditional Value at Risk (CVaR/Expected Shortfall).
        
        Args:
            returns: Series of returns
            confidence: Confidence level
            
        Returns:
            CVaR value
        """
        var = self.calculate_var(returns, confidence)
        return returns[returns <= var].mean()
    
    def check_correlation_risk(
        self,
        s1: pd.Series,
        s2: pd.Series,
        min_correlation: float = 0.7
    ) -> bool:
        """
        Check if pair has sufficient correlation for pairs trading.
        
        Args:
            s1: Price series for asset 1
            s2: Price series for asset 2
            min_correlation: Minimum required correlation
            
        Returns:
            True if correlation is sufficient
        """
        correlation = s1.pct_change().corr(s2.pct_change())
        return abs(correlation) >= min_correlation