# Statistical Arbitrage Trading System

A production-quality algorithmic trading system implementing mean reversion strategies with comprehensive backtesting, risk management, and performance analytics.

## 🎯 What This Project Demonstrates

**For Quant Trading Firms:**
- Statistical analysis and signal generation
- Backtesting framework with realistic market simulation
- Risk management and position sizing
- Performance attribution and analytics
- Clean, production-ready code architecture
- Data pipeline design

## 📁 Project Structure

```
quant-trading-system/
├── README.md
├── requirements.txt
├── data/
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # Historical data fetching
│   ├── strategy.py              # Trading strategy logic
│   ├── backtester.py            # Backtesting engine
│   ├── risk_manager.py          # Position sizing & risk controls
│   └── performance.py           # Performance metrics
├── notebooks/
│   └── analysis.ipynb           # Strategy analysis & visualization
├── tests/
│   ├── __init__.py
│   ├── test_strategy.py
│   └── test_backtester.py
└── main.py                      # Entry point
```

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Clone the repository
git clone https://github.com/yourusername/quant-trading-system.git
cd quant-trading-system

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the System

```bash
# Run backtest on default symbols
python main.py

# Run with custom parameters
python main.py --symbols AAPL MSFT GOOGL --start 2020-01-01 --end 2023-12-31
```

### 3. View Results

Results will be saved to `results/` directory with:
- Performance metrics (Sharpe ratio, max drawdown, etc.)
- Trade log with entry/exit points
- Equity curve visualization
- Statistical analysis

## 🧮 Strategy Overview

**Pairs Trading with Mean Reversion**

The system implements a statistical arbitrage strategy:

1. **Pair Selection**: Identifies cointegrated asset pairs
2. **Signal Generation**: Z-score based entry/exit signals
3. **Position Management**: Market-neutral hedged positions
4. **Risk Control**: Stop-loss, position limits, correlation monitoring

**Key Features:**
- Rolling window for adaptive parameters
- Transaction cost modeling
- Slippage simulation
- Multiple pairs simultaneously
- Real-time P&L tracking

## 📊 Performance Metrics

The system tracks:
- Sharpe Ratio
- Maximum Drawdown
- Win Rate
- Profit Factor
- Average Trade Duration
- Risk-Adjusted Returns

## 🔧 Customization

Edit `src/strategy.py` to modify:
- Z-score thresholds
- Lookback periods
- Position sizing rules
- Entry/exit logic

## 📈 Next Steps for Enhancement

1. **Machine Learning**: Add predictive models for signal generation
2. **Options Strategies**: Implement volatility arbitrage
3. **High-Frequency**: Add microstructure analysis
4. **Real-time Data**: Connect to live market data feeds
5. **Execution**: Add smart order routing algorithms

## 🎓 Learning Resources

- **Quantitative Trading**: Ernest Chan
- **Algorithmic Trading**: Marcos López de Prado
- **Active Portfolio Management**: Grinold & Kahn

## 📝 License

MIT License - Feel free to use for learning and portfolio purposes

---

**Note**: This is for educational purposes. Real trading involves significant risk.
