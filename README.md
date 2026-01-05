# Quantitative Portfolio Analysis

A Python-based system for analyzing factor investing strategies using historical stock data.

## Overview

This project implements a complete quantitative portfolio analysis pipeline that:
- Fetches historical stock data and fundamentals
- Calculates factor scores (Value, Momentum, Quality, Size, Low Volatility)
- Constructs factor-based portfolios
- Backtests strategies with realistic assumptions
- Generates comprehensive performance visualizations

## Factors Analyzed

1. **Value**: Low P/E and P/B ratios (undervalued stocks)
2. **Momentum**: Recent price performance (12-month returns)
3. **Quality**: High ROE, low debt (financially strong companies)
4. **Size**: Market capitalization (small-cap premium)
5. **Low Volatility**: Stable returns (low-risk anomaly)
6. **Composite**: Equal-weighted combination of all factors

## Installation
```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/quantitative-portfolio-analysis.git
cd quantitative-portfolio-analysis

# Install required packages
pip install -r requirements.txt
```

## Usage

Run the complete analysis pipeline:
```bash
python main.py
```

## Project Structure
```
quantitative-portfolio-analysis/
├── data_fetcher.py          # Download stock data from Yahoo Finance
├── factor_calculator.py     # Calculate factor scores
├── portfolio_builder.py     # Construct factor portfolios
├── backtester.py           # Backtest strategies
├── visualizer.py           # Generate charts and analysis
├── main.py                 # Main execution script
├── requirements.txt        # Python dependencies
├── data/                   # Generated data files
└── results/                # Backtest results
```

## Requirements

- Python 3.8+
- pandas, numpy, yfinance, matplotlib, seaborn, scipy

## Features

- **Realistic Backtesting**: Includes transaction costs and monthly rebalancing
- **Comprehensive Metrics**: Sharpe ratio, max drawdown, alpha, beta
- **Rich Visualizations**: Performance charts, drawdowns, return distributions
- **Benchmark Comparison**: All strategies compared to equal-weight S&P 500

## Sample Results

### Performance Comparison
![Performance](performance_cumulative.png)

### Risk Metrics
![Metrics](metrics_comparison.png)

*Results based on 10-year backtest (2014-2024) with monthly rebalancing*

## Author

Yashwant Cherukuri - UC Berkeley

## License

MIT License
