"""
Performance analytics module.
Calculate and visualize trading strategy performance.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict


class PerformanceAnalyzer:
    """
    Analyze and visualize trading strategy performance.
    """
    
    def __init__(self, signals: pd.DataFrame, initial_capital: float = 100000.0):
        """
        Initialize performance analyzer.
        
        Args:
            signals: DataFrame with trading signals and P&L
            initial_capital: Starting capital
        """
        self.signals = signals
        self.initial_capital = initial_capital
        self.metrics = {}
        
    def calculate_metrics(self) -> Dict[str, float]:
        """
        Calculate comprehensive performance metrics.
        
        Returns:
            Dictionary of performance metrics
        """
        returns = self.signals['net_pnl'].fillna(0)
        
        # Total return
        total_return = (self.signals['cumulative_pnl'].iloc[-1] - 1) if len(self.signals) > 0 else 0
        
        # Annualized return
        n_days = len(returns)
        n_years = n_days / 252  # Trading days per year
        annualized_return = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else 0
        
        # Volatility
        volatility = returns.std() * np.sqrt(252)  # Annualized
        
        # Sharpe ratio (assuming 2% risk-free rate)
        risk_free_rate = 0.02
        sharpe_ratio = (annualized_return - risk_free_rate) / volatility if volatility > 0 else 0
        
        # Maximum drawdown
        cumulative = self.signals['cumulative_pnl']
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()
        
        # Win rate
        winning_trades = (returns > 0).sum()
        total_trades = (self.signals['trade'] != 0).sum()
        win_rate = winning_trades / total_trades if total_trades > 0 else 0
        
        # Profit factor
        gross_profit = returns[returns > 0].sum()
        gross_loss = abs(returns[returns < 0].sum())
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0
        
        # Average trade
        trades = returns[self.signals['trade'] != 0]
        avg_trade = trades.mean() if len(trades) > 0 else 0
        
        # Sortino ratio (downside deviation)
        downside_returns = returns[returns < 0]
        downside_std = downside_returns.std() * np.sqrt(252)
        sortino_ratio = (annualized_return - risk_free_rate) / downside_std if downside_std > 0 else 0
        
        # Calmar ratio
        calmar_ratio = annualized_return / abs(max_drawdown) if max_drawdown != 0 else 0
        
        self.metrics = {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'max_drawdown': max_drawdown,
            'calmar_ratio': calmar_ratio,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'total_trades': total_trades,
            'avg_trade': avg_trade,
            'best_trade': returns.max(),
            'worst_trade': returns.min()
        }
        
        return self.metrics
    
    def plot_performance(self, save_path: str = 'results/performance.png'):
        """
        Create comprehensive performance visualizations.
        
        Args:
            save_path: Path to save plot
        """
        import os
        os.makedirs('results', exist_ok=True)
        
        fig, axes = plt.subplots(3, 2, figsize=(15, 12))
        fig.suptitle('Trading Strategy Performance Analysis', fontsize=16, fontweight='bold')
        
        # 1. Cumulative Returns
        ax1 = axes[0, 0]
        ax1.plot(self.signals.index, self.signals['cumulative_pnl'], linewidth=2)
        ax1.set_title('Cumulative Returns')
        ax1.set_ylabel('Portfolio Value')
        ax1.grid(True, alpha=0.3)
        ax1.axhline(y=1, color='r', linestyle='--', alpha=0.5)
        
        # 2. Drawdown
        ax2 = axes[0, 1]
        cumulative = self.signals['cumulative_pnl']
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        ax2.fill_between(self.signals.index, drawdown, 0, alpha=0.3, color='red')
        ax2.set_title('Drawdown')
        ax2.set_ylabel('Drawdown %')
        ax2.grid(True, alpha=0.3)
        
        # 3. Spread and Z-Score
        ax3 = axes[1, 0]
        ax3_twin = ax3.twinx()
        ax3.plot(self.signals.index, self.signals['spread'], label='Spread', alpha=0.7)
        ax3_twin.plot(self.signals.index, self.signals['zscore'], 
                      color='orange', label='Z-Score', alpha=0.7)
        ax3.set_title('Spread and Z-Score')
        ax3.set_ylabel('Spread')
        ax3_twin.set_ylabel('Z-Score')
        ax3.grid(True, alpha=0.3)
        ax3.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax3_twin.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        
        # 4. Trade Distribution
        ax4 = axes[1, 1]
        returns = self.signals['net_pnl'].fillna(0)
        trade_returns = returns[self.signals['trade'] != 0]
        ax4.hist(trade_returns, bins=30, edgecolor='black', alpha=0.7)
        ax4.axvline(x=0, color='r', linestyle='--')
        ax4.set_title('Trade Returns Distribution')
        ax4.set_xlabel('Return')
        ax4.set_ylabel('Frequency')
        ax4.grid(True, alpha=0.3)
        
        # 5. Rolling Sharpe Ratio
        ax5 = axes[2, 0]
        rolling_sharpe = (
            returns.rolling(window=60).mean() / 
            returns.rolling(window=60).std()
        ) * np.sqrt(252)
        ax5.plot(self.signals.index, rolling_sharpe)
        ax5.set_title('Rolling 60-Day Sharpe Ratio')
        ax5.set_ylabel('Sharpe Ratio')
        ax5.axhline(y=0, color='r', linestyle='--', alpha=0.5)
        ax5.grid(True, alpha=0.3)
        
        # 6. Monthly Returns Heatmap
        ax6 = axes[2, 1]
        monthly_returns = returns.resample('M').sum()
        monthly_returns.index = pd.to_datetime(monthly_returns.index)
        
        # Create year-month pivot
        monthly_pivot = pd.DataFrame({
            'year': monthly_returns.index.year,
            'month': monthly_returns.index.month,
            'return': monthly_returns.values
        }).pivot(index='month', columns='year', values='return')
        
        if not monthly_pivot.empty:
            sns.heatmap(monthly_pivot, annot=True, fmt='.2%', 
                       cmap='RdYlGn', center=0, ax=ax6, cbar_kws={'label': 'Return'})
            ax6.set_title('Monthly Returns Heatmap')
            ax6.set_ylabel('Month')
            ax6.set_xlabel('Year')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Performance plot saved to {save_path}")
        plt.close()
    
    def export_trades(self, save_path: str = 'results/trades.csv'):
        """
        Export trade log to CSV.
        
        Args:
            save_path: Path to save CSV
        """
        import os
        os.makedirs('results', exist_ok=True)
        
        # Filter to actual trades
        trades = self.signals[self.signals['trade'] != 0].copy()
        
        # Add useful columns
        trades['trade_type'] = trades['trade'].apply(
            lambda x: 'LONG' if x > 0 else 'SHORT'
        )
        
        # Select relevant columns
        trade_log = trades[[
            'trade_type', 's1', 's2', 'spread', 'zscore',
            'position', 'net_pnl', 'cumulative_pnl'
        ]]
        
        trade_log.to_csv(save_path)
        print(f"Trade log saved to {save_path}")