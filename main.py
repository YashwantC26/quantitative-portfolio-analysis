"""
Quantitative Portfolio Analysis
Main execution script

This runs the full pipeline:
1. Fetch data
2. Calculate factors
3. Build portfolios
4. Backtest strategies
5. Generate visualizations
"""

import os
from datetime import datetime
from data_fetcher import DataFetcher
from factor_calculator import FactorCalculator
from portfolio_builder import PortfolioBuilder
from backtester import Backtester
from visualizer import Visualizer

def main():
    """
    Run the complete portfolio analysis pipeline
    """
    
    print("="*80)
    print("QUANTITATIVE PORTFOLIO ANALYSIS SYSTEM")
    print("="*80)
    print(f"\nStarting analysis at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\n" + "="*80)
    
    # ========== STEP 1: DATA FETCHING ==========
    print("\n[STEP 1/5] FETCHING DATA")
    print("-"*80)
    
    # Set date range (5 years of data)
    start_date = "2020-01-01"
    end_date = "2025-12-31"
    
    fetcher = DataFetcher(start_date, end_date)
    
    # Get tickers
    tickers = fetcher.get_sp500_tickers()
    
    # Get price data
    prices = fetcher.get_price_data(tickers)
    
    # Calculate returns
    returns = fetcher.calculate_returns(prices)
    
    # Get fundamentals
    fundamentals = fetcher.get_all_fundamentals(tickers)
    
    # Save data
    prices.to_csv('data/prices.csv')
    returns.to_csv('data/returns.csv')
    fundamentals.to_csv('data/fundamentals.csv')
    
    print("\n✓ Data fetching complete!")
    
    # ========== STEP 2: FACTOR CALCULATION ==========
    print("\n" + "="*80)
    print("[STEP 2/5] CALCULATING FACTORS")
    print("-"*80)
    
    calc = FactorCalculator(fundamentals, returns, prices)
    factors = calc.calculate_all_factors()
    
    # Save factors
    factors.to_csv('data/factor_scores.csv')
    
    print("\n✓ Factor calculation complete!")
    print(f"Calculated factors for {len(factors)} stocks")
    
    # ========== STEP 3: PORTFOLIO CONSTRUCTION ==========
    print("\n" + "="*80)
    print("[STEP 3/5] BUILDING PORTFOLIOS")
    print("-"*80)
    
    builder = PortfolioBuilder(factors)
    portfolios = builder.build_all_portfolios(top_n=10)
    
    # Save portfolios
    import pandas as pd
    portfolio_df = pd.DataFrame(portfolios).fillna(0)
    portfolio_df.to_csv('data/portfolio_weights.csv')
    
    print("\n✓ Portfolio construction complete!")
    print(f"Built {len(portfolios)} portfolios with 10 stocks each")
    
    # ========== STEP 4: BACKTESTING ==========
    print("\n" + "="*80)
    print("[STEP 4/5] BACKTESTING STRATEGIES")
    print("-"*80)
    
    backtester = Backtester(returns, prices)
    results = backtester.backtest_all_portfolios(portfolios, rebalance_freq='M')
    metrics = backtester.calculate_metrics(results)
    
    # Print summary
    backtester.print_summary(metrics)
    
    # Save results
    results.to_csv('results/backtest_results.csv')
    metrics.to_csv('results/performance_metrics.csv')
    
    print("\n✓ Backtesting complete!")
    
    # ========== STEP 5: VISUALIZATION ==========
    print("\n" + "="*80)
    print("[STEP 5/5] GENERATING VISUALIZATIONS")
    print("-"*80)
    
    viz = Visualizer(results, metrics)
    viz.generate_all_visualizations()
    
    print("\n✓ Visualization complete!")
    
    # ========== FINAL SUMMARY ==========
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)
    
    print("\n📁 Generated Files:")
    print("  Data:")
    print("    - data/prices.csv")
    print("    - data/returns.csv")
    print("    - data/fundamentals.csv")
    print("    - data/factor_scores.csv")
    print("    - data/portfolio_weights.csv")
    
    print("\n  Results:")
    print("    - results/backtest_results.csv")
    print("    - results/performance_metrics.csv")
    
    print("\n  Visualizations:")
    print("    - performance_cumulative.png")
    print("    - drawdowns.png")
    print("    - returns_distribution.png")
    print("    - metrics_comparison.png")
    print("    - rolling_sharpe.png")
    print("    - metrics_table.png")
    
    print("\n" + "="*80)
    print(f"Completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)


if __name__ == "__main__":
    # Create directories if they don't exist
    os.makedirs('data', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # Run the analysis
    main()