"""
Main entry point for the quantitative trading system.
"""

import argparse
from datetime import datetime, timedelta
from src.data_loader import DataLoader
from src.strategy import PairsTradingStrategy
from src.backtester import Backtester
from src.risk_manager import RiskManager


def main():
    """Run the trading system backtest."""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Quantitative Trading System')
    parser.add_argument(
        '--symbols',
        nargs='+',
        default=['SPY', 'QQQ', 'IWM', 'DIA'],
        help='List of ticker symbols to trade'
    )
    parser.add_argument(
        '--start',
        type=str,
        default='2020-01-01',
        help='Start date (YYYY-MM-DD)'
    )
    parser.add_argument(
        '--end',
        type=str,
        default='2023-12-31',
        help='End date (YYYY-MM-DD)'
    )
    parser.add_argument(
        '--capital',
        type=float,
        default=100000.0,
        help='Initial capital'
    )
    parser.add_argument(
        '--lookback',
        type=int,
        default=60,
        help='Lookback period for statistics'
    )
    parser.add_argument(
        '--entry-z',
        type=float,
        default=2.0,
        help='Z-score threshold for entry'
    )
    parser.add_argument(
        '--exit-z',
        type=float,
        default=0.5,
        help='Z-score threshold for exit'
    )
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("QUANTITATIVE TRADING SYSTEM - PAIRS TRADING STRATEGY")
    print("=" * 80)
    print(f"\nConfiguration:")
    print(f"Symbols: {', '.join(args.symbols)}")
    print(f"Period: {args.start} to {args.end}")
    print(f"Initial Capital: ${args.capital:,.2f}")
    print(f"Lookback: {args.lookback} days")
    print(f"Entry Z-Score: {args.entry_z}")
    print(f"Exit Z-Score: {args.exit_z}")
    print()
    
    # Initialize components
    print("Initializing system components...")
    
    data_loader = DataLoader(
        symbols=args.symbols,
        start_date=args.start,
        end_date=args.end
    )
    
    strategy = PairsTradingStrategy(
        lookback=args.lookback,
        entry_z=args.entry_z,
        exit_z=args.exit_z,
        stop_loss_z=4.0
    )
    
    risk_manager = RiskManager(
        max_position_size=0.2,
        max_leverage=2.0,
        max_drawdown=0.15,
        position_limit=5
    )
    
    backtester = Backtester(
        data_loader=data_loader,
        strategy=strategy,
        risk_manager=risk_manager,
        initial_capital=args.capital
    )
    
    # Run backtest
    print("\n" + "=" * 80)
    print("RUNNING BACKTEST")
    print("=" * 80)
    
    results = backtester.run_backtest_all_pairs()
    
    if not results:
        print("\nNo successful pair strategies found.")
        print("Try different symbols or parameters.")
        return
    
    # Generate report
    print("\n" + "=" * 80)
    print("GENERATING REPORTS")
    print("=" * 80)
    
    backtester.generate_report()
    
    # Get best pairs and create visualizations
    best_pairs = backtester.get_best_pairs(n=3, metric='sharpe_ratio')
    
    if best_pairs:
        print("\nGenerating visualizations for top pairs...")
        for i, result in enumerate(best_pairs, 1):
            pair = result['pair']
            signals = result['signals']
            
            from src.performance import PerformanceAnalyzer
            analyzer = PerformanceAnalyzer(signals, args.capital)
            analyzer.plot_performance(
                save_path=f'results/performance_{pair[0]}_{pair[1]}.png'
            )
            analyzer.export_trades(
                save_path=f'results/trades_{pair[0]}_{pair[1]}.csv'
            )
    
    print("\n" + "=" * 80)
    print("BACKTEST COMPLETE")
    print("=" * 80)
    print("\nResults saved to 'results/' directory:")
    print("  - backtest_report.txt: Comprehensive performance report")
    print("  - performance_*.png: Performance visualizations")
    print("  - trades_*.csv: Detailed trade logs")
    print("\nThank you for using the Quantitative Trading System!")
    print("=" * 80)


if __name__ == '__main__':
    main()