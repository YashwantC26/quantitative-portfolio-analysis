import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set nice plotting style
sns.set_style("darkgrid")
plt.rcParams['figure.figsize'] = (12, 6)

class BasicAnalysis:
    """
    Basic statistical analysis of stock returns
    This is foundational - understand this before factors!
    """
    
    def __init__(self, returns_df):
        """
        Args:
            returns_df: DataFrame of daily returns
        """
        self.returns = returns_df
        
    def plot_cumulative_returns(self, tickers=None):
        """
        Plot how $1 invested grows over time
        
        Cumulative return = (1 + r1) × (1 + r2) × ... × (1 + rn)
        Or with log returns: exp(sum of log returns)
        """
        if tickers is None:
            tickers = self.returns.columns[:5]  # Plot first 5 stocks
        
        # Calculate cumulative returns
        cum_returns = np.exp(self.returns[tickers].cumsum())
        
        # Plot
        plt.figure(figsize=(14, 7))
        for ticker in tickers:
            plt.plot(cum_returns.index, cum_returns[ticker], label=ticker, linewidth=2)
        
        plt.title('Cumulative Returns: $1 Invested', fontsize=16)
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Portfolio Value ($)', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('cumulative_returns.png', dpi=300)
        plt.show()
        
        print("\nCumulative returns saved to cumulative_returns.png")
    
    def calculate_statistics(self):
        """
        Calculate key statistics for each stock
        
        Returns:
            DataFrame with stats for each stock
        """
        stats = pd.DataFrame(index=self.returns.columns)
        
        # Annualize: 252 trading days per year
        TRADING_DAYS = 252
        
        # Mean return (annualized)
        stats['annual_return'] = self.returns.mean() * TRADING_DAYS
        
        # Volatility (annualized standard deviation)
        stats['volatility'] = self.returns.std() * np.sqrt(TRADING_DAYS)
        
        # Sharpe ratio (assuming 2% risk-free rate)
        risk_free = 0.02
        stats['sharpe_ratio'] = (stats['annual_return'] - risk_free) / stats['volatility']
        
        # Maximum drawdown (worst peak-to-trough decline)
        cum_returns = np.exp(self.returns.cumsum())
        running_max = cum_returns.cummax()
        drawdown = (cum_returns - running_max) / running_max
        stats['max_drawdown'] = drawdown.min()
        
        # Skewness (asymmetry of returns)
        # Negative skew = more extreme losses than gains
        stats['skewness'] = self.returns.skew()
        
        # Kurtosis (fat tails)
        # High kurtosis = more extreme events than normal distribution
        stats['kurtosis'] = self.returns.kurtosis()
        
        return stats.round(4)
    
    def plot_return_distribution(self, ticker):
        """
        Plot distribution of returns for a stock
        Compare to normal distribution
        """
        stock_returns = self.returns[ticker].dropna()
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histogram
        axes[0].hist(stock_returns, bins=50, alpha=0.7, density=True, edgecolor='black')
        
        # Overlay normal distribution
        mu, sigma = stock_returns.mean(), stock_returns.std()
        x = np.linspace(stock_returns.min(), stock_returns.max(), 100)
        axes[0].plot(x, 1/(sigma * np.sqrt(2*np.pi)) * np.exp(-0.5*((x-mu)/sigma)**2), 
                    'r-', linewidth=2, label='Normal Distribution')
        
        axes[0].set_title(f'{ticker} Return Distribution', fontsize=14)
        axes[0].set_xlabel('Daily Return', fontsize=12)
        axes[0].set_ylabel('Frequency', fontsize=12)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Q-Q plot (check if returns are normally distributed)
        from scipy import stats
        stats.probplot(stock_returns, dist="norm", plot=axes[1])
        axes[1].set_title(f'{ticker} Q-Q Plot', fontsize=14)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{ticker}_distribution.png', dpi=300)
        plt.show()
        
        print(f"\n{ticker} distribution analysis saved")
    
    def correlation_matrix(self):
        """
        Calculate and visualize correlation between stocks
        
        High correlation = stocks move together
        Low correlation = diversification benefit
        """
        # Calculate correlation matrix
        corr = self.returns.corr()
        
        # Plot heatmap
        plt.figure(figsize=(12, 10))
        sns.heatmap(corr, 
                    annot=False,  # Don't show numbers (too many stocks)
                    cmap='coolwarm',
                    center=0,
                    square=True,
                    linewidths=0.5,
                    cbar_kws={"shrink": 0.8})
        
        plt.title('Stock Return Correlations', fontsize=16)
        plt.tight_layout()
        plt.savefig('correlation_matrix.png', dpi=300)
        plt.show()
        
        # Summary statistics
        print("\nCorrelation Summary:")
        print(f"Average correlation: {corr.values[np.triu_indices_from(corr.values, k=1)].mean():.3f}")
        print(f"Max correlation: {corr.values[np.triu_indices_from(corr.values, k=1)].max():.3f}")
        print(f"Min correlation: {corr.values[np.triu_indices_from(corr.values, k=1)].min():.3f}")


# Run the analysis
if __name__ == "__main__":
    # Load the returns data we saved earlier
    returns = pd.read_csv('returns.csv', index_col=0, parse_dates=True)
    
    # DEBUG: Check what columns we actually have
    print("Available stock tickers:")
    print(returns.columns.tolist())
    print(f"\nTotal stocks: {len(returns.columns)}")
    
    # Get first 5 stocks (whatever they are)
    available_tickers = returns.columns.tolist()[:5]
    print(f"\nUsing these tickers for plotting: {available_tickers}")
    
    # Create analyzer
    analyzer = BasicAnalysis(returns)
    
    # Plot cumulative returns with AVAILABLE tickers
    print("\nPlotting cumulative returns...")
    analyzer.plot_cumulative_returns(available_tickers)
    
    # Calculate statistics
    print("\nCalculating statistics...")
    stats = analyzer.calculate_statistics()
    print("\nStock Statistics:")
    print(stats.sort_values('sharpe_ratio', ascending=False))
    
    # Save stats
    stats.to_csv('stock_statistics.csv')
    
    # Plot distribution for first available stock
    first_ticker = available_tickers[0]
    print(f"\nAnalyzing {first_ticker} distribution...")
    analyzer.plot_return_distribution(first_ticker)
    
    # Correlation matrix
    print("\nCalculating correlations...")
    analyzer.correlation_matrix()
    
    print("\nAnalysis complete! Check the generated images.")