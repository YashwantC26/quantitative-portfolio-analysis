import pandas as pd
import numpy as np
from datetime import datetime

class Backtester:
    """
    Backtest portfolio strategies over historical data
    
    This simulates:
    - Monthly rebalancing
    - Transaction costs
    - Portfolio performance over time
    """
    
    def __init__(self, returns_df, prices_df):
        """
        Args:
            returns_df: DataFrame with daily returns
            prices_df: DataFrame with daily prices
        """
        self.returns = returns_df
        self.prices = prices_df
        
    def backtest_portfolio(self, weights, rebalance_freq='M', transaction_cost=0.001):
        """
        Backtest a single portfolio
        
        Args:
            weights: Series with stock weights (should sum to 1.0)
            rebalance_freq: 'M' for monthly, 'Q' for quarterly
            transaction_cost: Cost per trade (0.001 = 0.1%)
            
        Returns:
            Series with portfolio values over time
        """
        # Get only the stocks in our portfolio
        portfolio_stocks = weights.index.tolist()
        
        # Filter returns to only include our stocks
        portfolio_returns = self.returns[portfolio_stocks].copy()
        
        # Start with $100,000
        initial_value = 100000
        portfolio_value = pd.Series(index=portfolio_returns.index, dtype=float)
        portfolio_value.iloc[0] = initial_value
        
        # Track when we last rebalanced
        last_rebalance = portfolio_returns.index[0]
        
        # Current weights (will drift over time)
        current_weights = weights.copy()
        
        for i in range(1, len(portfolio_returns)):
            date = portfolio_returns.index[i]
            
            # Daily return for each stock
            daily_returns = portfolio_returns.iloc[i]
            
            # Portfolio return = weighted average of stock returns
            portfolio_return = (current_weights * daily_returns).sum()
            
            # Update portfolio value
            portfolio_value.iloc[i] = portfolio_value.iloc[i-1] * (1 + portfolio_return)
            
            # Update weights (they drift as stocks move)
            current_weights = current_weights * (1 + daily_returns)
            current_weights = current_weights / current_weights.sum()  # Renormalize
            
            # Check if we need to rebalance
            if rebalance_freq == 'M':
                should_rebalance = date.month != last_rebalance.month
            elif rebalance_freq == 'Q':
                should_rebalance = date.quarter != last_rebalance.quarter
            else:
                should_rebalance = False
            
            if should_rebalance:
                # Calculate turnover (how much we're trading)
                turnover = np.abs(current_weights - weights).sum()
                
                # Deduct transaction costs
                cost = turnover * transaction_cost * portfolio_value.iloc[i]
                portfolio_value.iloc[i] -= cost
                
                # Reset to target weights
                current_weights = weights.copy()
                last_rebalance = date
        
        return portfolio_value
    
    def backtest_all_portfolios(self, portfolios, rebalance_freq='M'):
        """
        Backtest all factor portfolios
        
        Args:
            portfolios: Dictionary of {factor_name: weights}
            rebalance_freq: Rebalancing frequency
            
        Returns:
            DataFrame with portfolio values over time
        """
        print(f"Backtesting {len(portfolios)} portfolios...")
        
        results = pd.DataFrame(index=self.returns.index)
        
        for name, weights in portfolios.items():
            print(f"Backtesting {name} portfolio...")
            results[name] = self.backtest_portfolio(weights, rebalance_freq)
        
        # Add S&P 500 benchmark (equal-weight all stocks)
        print("Calculating benchmark...")
        all_stocks = self.returns.columns
        benchmark_weights = pd.Series(index=all_stocks, data=1.0/len(all_stocks))
        results['benchmark'] = self.backtest_portfolio(benchmark_weights, rebalance_freq)
        
        return results  # CRITICAL: This must be here!
    
    def calculate_metrics(self, portfolio_values):
        """
        Calculate performance metrics for backtested portfolios
        
        Returns:
            DataFrame with metrics for each portfolio
        """
        metrics = pd.DataFrame(index=portfolio_values.columns)
        
        # Total return
        metrics['total_return'] = (portfolio_values.iloc[-1] / portfolio_values.iloc[0]) - 1
        
        # Annualized return
        years = len(portfolio_values) / 252
        metrics['annual_return'] = (1 + metrics['total_return']) ** (1/years) - 1
        
        # Calculate daily returns
        daily_returns = portfolio_values.pct_change().dropna()
        
        # Volatility (annualized)
        metrics['volatility'] = daily_returns.std() * np.sqrt(252)
        
        # Sharpe ratio (assuming 2% risk-free rate)
        risk_free = 0.02
        metrics['sharpe_ratio'] = (metrics['annual_return'] - risk_free) / metrics['volatility']
        
        # Maximum drawdown
        for col in portfolio_values.columns:
            running_max = portfolio_values[col].cummax()
            drawdown = (portfolio_values[col] - running_max) / running_max
            metrics.loc[col, 'max_drawdown'] = drawdown.min()
        
        # Calmar ratio (return / max drawdown)
        metrics['calmar_ratio'] = metrics['annual_return'] / abs(metrics['max_drawdown'])
        
        # Win rate (% of positive days)
        metrics['win_rate'] = (daily_returns > 0).sum() / len(daily_returns)
        
        # Alpha and Beta vs benchmark
        if 'benchmark' in portfolio_values.columns:
            benchmark_returns = daily_returns['benchmark']
            
            for col in portfolio_values.columns:
                if col != 'benchmark':
                    portfolio_ret = daily_returns[col]
                    
                    # Beta (sensitivity to market)
                    covariance = portfolio_ret.cov(benchmark_returns)
                    benchmark_var = benchmark_returns.var()
                    beta = covariance / benchmark_var
                    metrics.loc[col, 'beta'] = beta
                    
                    # Alpha (excess return after accounting for beta)
                    portfolio_annual = metrics.loc[col, 'annual_return']
                    benchmark_annual = metrics.loc['benchmark', 'annual_return']
                    alpha = portfolio_annual - (risk_free + beta * (benchmark_annual - risk_free))
                    metrics.loc[col, 'alpha'] = alpha
        
        return metrics.round(4)
    
    def print_summary(self, metrics):
        """
        Print a nice summary of results
        """
        print("\n" + "="*80)
        print("BACKTEST RESULTS SUMMARY")
        print("="*80)
        
        # Sort by Sharpe ratio
        metrics_sorted = metrics.sort_values('sharpe_ratio', ascending=False)
        
        print("\nPerformance Metrics:")
        print(metrics_sorted[['total_return', 'annual_return', 'volatility', 'sharpe_ratio']])
        
        print("\nRisk Metrics:")
        print(metrics_sorted[['max_drawdown', 'calmar_ratio', 'win_rate']])
        
        if 'alpha' in metrics.columns:
            print("\nMarket Exposure:")
            print(metrics_sorted[['beta', 'alpha']])
        
        print("\n" + "="*80)
        
        # Highlight best performers
        best_return = metrics_sorted.iloc[0]
        print(f"\n🏆 Best Risk-Adjusted Performance: {best_return.name}")
        print(f"   Annual Return: {best_return['annual_return']*100:.2f}%")
        print(f"   Sharpe Ratio: {best_return['sharpe_ratio']:.2f}")
        print(f"   Max Drawdown: {best_return['max_drawdown']*100:.2f}%")


# Test the code
if __name__ == "__main__":
    # Load data
    returns = pd.read_csv('data/returns.csv', index_col=0, parse_dates=True)
    prices = pd.read_csv('data/prices.csv', index_col=0, parse_dates=True)
    
    # Load portfolios
    portfolio_weights = pd.read_csv('data/portfolio_weights.csv', index_col=0)
    
    # Convert to dictionary format
    portfolios = {}
    for col in portfolio_weights.columns:
        weights = portfolio_weights[col].dropna()
        if len(weights) > 0:
            portfolios[col] = weights
    
    # Run backtest
    backtester = Backtester(returns, prices)
    results = backtester.backtest_all_portfolios(portfolios, rebalance_freq='M')
    
    # Calculate metrics
    metrics = backtester.calculate_metrics(results)
    
    # Print summary
    backtester.print_summary(metrics)
    
    # Save results
    results.to_csv('results/backtest_results.csv')
    metrics.to_csv('results/performance_metrics.csv')
    
    print("\nResults saved to backtest_results.csv and performance_metrics.csv")