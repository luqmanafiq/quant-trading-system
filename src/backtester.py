"""
Backtesting engine for trading strategies.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from .strategy import PairsTradingStrategy
from .data_loader import DataLoader
from .risk_manager import RiskManager
from .performance import PerformanceAnalyzer


class Backtester:
    """
    Backtesting framework with realistic market simulation.
    """
    
    def __init__(
        self,
        data_loader: DataLoader,
        strategy: PairsTradingStrategy,
        risk_manager: RiskManager,
        initial_capital: float = 100000.0
    ):
        """
        Initialize backtester.
        
        Args:
            data_loader: Data loader instance
            strategy: Trading strategy instance
            risk_manager: Risk manager instance
            initial_capital: Starting capital
        """
        self.data_loader = data_loader
        self.strategy = strategy
        self.risk_manager = risk_manager
        self.initial_capital = initial_capital
        self.results = {}
        
    def run_backtest_single_pair(
        self,
        pair: Tuple[str, str]
    ) -> Dict:
        """
        Run backtest for a single pair.
        
        Args:
            pair: Tuple of (symbol1, symbol2)
            
        Returns:
            Dictionary with backtest results
        """
        print(f"\nBacktesting pair: {pair[0]} - {pair[1]}")
        
        # Get price data
        prices = self.data_loader.data
        s1 = prices[pair[0]]
        s2 = prices[pair[1]]
        
        # Test cointegration
        pvalue, is_cointegrated = self.data_loader.test_cointegration(pair)
        print(f"Cointegration p-value: {pvalue:.4f} - {'PASS' if is_cointegrated else 'FAIL'}")
        
        if not is_cointegrated:
            print("Pair not cointegrated, skipping...")
            return None
        
        # Generate signals
        signals = self.strategy.generate_signals(s1, s2)
        
        # Apply risk management
        signals = self.risk_manager.apply_risk_controls(signals)
        
        # Calculate P&L
        signals = self.strategy.calculate_pnl(signals)
        
        # Analyze performance
        analyzer = PerformanceAnalyzer(signals, self.initial_capital)
        metrics = analyzer.calculate_metrics()
        
        print(f"\nPerformance Metrics:")
        print(f"Total Return: {metrics['total_return']:.2%}")
        print(f"Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
        print(f"Max Drawdown: {metrics['max_drawdown']:.2%}")
        print(f"Win Rate: {metrics['win_rate']:.2%}")
        
        return {
            'pair': pair,
            'signals': signals,
            'metrics': metrics,
            'cointegration_pvalue': pvalue
        }
    
    def run_backtest_all_pairs(self) -> Dict:
        """
        Run backtest for all possible pairs.
        
        Returns:
            Dictionary with results for all pairs
        """
        # Fetch data if not already loaded
        if self.data_loader.data is None:
            self.data_loader.fetch_data()
        
        # Get all possible pairs
        pairs = self.data_loader.get_pairs()
        print(f"\nTesting {len(pairs)} pairs...")
        
        results = {}
        for pair in pairs:
            result = self.run_backtest_single_pair(pair)
            if result is not None:
                results[f"{pair[0]}_{pair[1]}"] = result
        
        self.results = results
        return results
    
    def get_best_pairs(self, n: int = 3, metric: str = 'sharpe_ratio') -> List[Dict]:
        """
        Get top performing pairs.
        
        Args:
            n: Number of top pairs to return
            metric: Metric to sort by
            
        Returns:
            List of top pair results
        """
        if not self.results:
            print("No results available. Run backtest first.")
            return []
        
        # Sort pairs by metric
        sorted_pairs = sorted(
            self.results.items(),
            key=lambda x: x[1]['metrics'][metric],
            reverse=True
        )
        
        return [pair[1] for pair in sorted_pairs[:n]]
    
    def generate_report(self, output_path: str = 'results/backtest_report.txt'):
        """
        Generate a comprehensive backtest report.
        
        Args:
            output_path: Path to save report
        """
        import os
        os.makedirs('results', exist_ok=True)
        
        with open(output_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("PAIRS TRADING BACKTEST REPORT\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"Period: {self.data_loader.start_date} to {self.data_loader.end_date}\n")
            f.write(f"Initial Capital: ${self.initial_capital:,.2f}\n")
            f.write(f"Symbols: {', '.join(self.data_loader.symbols)}\n\n")
            
            if not self.results:
                f.write("No results available.\n")
                return
            
            f.write(f"Total Pairs Tested: {len(self.results)}\n\n")
            
            # Summary of all pairs
            f.write("=" * 80 + "\n")
            f.write("ALL PAIRS SUMMARY\n")
            f.write("=" * 80 + "\n\n")
            
            for pair_name, result in self.results.items():
                metrics = result['metrics']
                f.write(f"{pair_name}:\n")
                f.write(f"  Total Return: {metrics['total_return']:.2%}\n")
                f.write(f"  Sharpe Ratio: {metrics['sharpe_ratio']:.2f}\n")
                f.write(f"  Max Drawdown: {metrics['max_drawdown']:.2%}\n")
                f.write(f"  Win Rate: {metrics['win_rate']:.2%}\n")
                f.write(f"  Total Trades: {metrics['total_trades']}\n\n")
            
            # Best performing pairs
            f.write("=" * 80 + "\n")
            f.write("TOP 3 PAIRS BY SHARPE RATIO\n")
            f.write("=" * 80 + "\n\n")
            
            best_pairs = self.get_best_pairs(3, 'sharpe_ratio')
            for i, result in enumerate(best_pairs, 1):
                pair = result['pair']
                metrics = result['metrics']
                f.write(f"{i}. {pair[0]} - {pair[1]}\n")
                f.write(f"   Total Return: {metrics['total_return']:.2%}\n")
                f.write(f"   Sharpe Ratio: {metrics['sharpe_ratio']:.2f}\n")
                f.write(f"   Max Drawdown: {metrics['max_drawdown']:.2%}\n")
                f.write(f"   Profit Factor: {metrics['profit_factor']:.2f}\n\n")
        
        print(f"\nReport saved to {output_path}")