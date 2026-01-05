import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
sns.set_style("darkgrid")
plt.rcParams['figure.figsize'] = (14, 8)

class Visualizer:
    """
    Create all visualizations for the portfolio analysis
    """
    
    def __init__(self, backtest_results, metrics):
        """
        Args:
            backtest_results: DataFrame with portfolio values over time
            metrics: DataFrame with performance metrics
        """
        self.results = backtest_results
        self.metrics = metrics
        
    def plot_cumulative_performance(self):
        """
        Plot portfolio values over time
        """
        plt.figure(figsize=(16, 8))
        
        # Normalize to $100,000 start
        normalized = (self.results / self.results.iloc[0]) * 100000
        
        # Plot each portfolio
        for col in normalized.columns:
            if col == 'benchmark':
                plt.plot(normalized.index, normalized[col], 
                        linewidth=3, linestyle='--', label='Benchmark', alpha=0.7, color='black')
            else:
                plt.plot(normalized.index, normalized[col], 
                        linewidth=2, label=col.capitalize(), alpha=0.8)
        
        plt.title('Portfolio Performance: $100,000 Initial Investment', fontsize=18, fontweight='bold')
        plt.xlabel('Date', fontsize=14)
        plt.ylabel('Portfolio Value ($)', fontsize=14)
        plt.legend(fontsize=12, loc='best')
        plt.grid(True, alpha=0.3)
        
        # Format y-axis as currency
        ax = plt.gca()
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
        
        plt.tight_layout()
        plt.savefig('performance_cumulative.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✓ Saved performance_cumulative.png")
    
    def plot_drawdowns(self):
        """
        Plot drawdown charts (decline from peak)
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()
        
        for idx, col in enumerate(self.results.columns):
            if idx >= 6:  # Only plot first 6
                break
                
            # Calculate drawdown
            running_max = self.results[col].cummax()
            drawdown = (self.results[col] - running_max) / running_max
            
            axes[idx].fill_between(drawdown.index, drawdown * 100, 0, 
                                  alpha=0.3, color='red')
            axes[idx].plot(drawdown.index, drawdown * 100, 
                          color='darkred', linewidth=1.5)
            axes[idx].set_title(f'{col.capitalize()} Drawdown', fontsize=12, fontweight='bold')
            axes[idx].set_ylabel('Drawdown (%)', fontsize=10)
            axes[idx].grid(True, alpha=0.3)
            axes[idx].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        
        plt.tight_layout()
        plt.savefig('drawdowns.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✓ Saved drawdowns.png")
    
    def plot_returns_distribution(self):
        """
        Plot distribution of daily returns for each portfolio
        """
        daily_returns = self.results.pct_change().dropna()
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()
        
        for idx, col in enumerate(daily_returns.columns):
            if idx >= 6:
                break
                
            returns = daily_returns[col].dropna()
            
            # Histogram
            axes[idx].hist(returns * 100, bins=50, alpha=0.7, edgecolor='black', density=True)
            
            # Overlay normal distribution
            mu, sigma = returns.mean() * 100, returns.std() * 100
            x = np.linspace(returns.min() * 100, returns.max() * 100, 100)
            axes[idx].plot(x, 1/(sigma * np.sqrt(2*np.pi)) * np.exp(-0.5*((x-mu)/sigma)**2), 
                          'r-', linewidth=2, label='Normal')
            
            axes[idx].set_title(f'{col.capitalize()} Returns', fontsize=12, fontweight='bold')
            axes[idx].set_xlabel('Daily Return (%)', fontsize=10)
            axes[idx].legend()
            axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('returns_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✓ Saved returns_distribution.png")
    
    def plot_metrics_comparison(self):
        """
        Compare key metrics across portfolios
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Remove benchmark from comparison
        metrics_no_bench = self.metrics.drop('benchmark', errors='ignore')
        
        # 1. Returns vs Volatility (Risk-Return tradeoff)
        axes[0, 0].scatter(metrics_no_bench['volatility'] * 100, 
                          metrics_no_bench['annual_return'] * 100,
                          s=200, alpha=0.6)
        
        for idx in metrics_no_bench.index:
            axes[0, 0].annotate(idx.capitalize(), 
                               (metrics_no_bench.loc[idx, 'volatility'] * 100,
                                metrics_no_bench.loc[idx, 'annual_return'] * 100),
                               fontsize=10, ha='right')
        
        axes[0, 0].set_xlabel('Volatility (%)', fontsize=12)
        axes[0, 0].set_ylabel('Annual Return (%)', fontsize=12)
        axes[0, 0].set_title('Risk-Return Tradeoff', fontsize=14, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Sharpe Ratios
        sharpe_sorted = metrics_no_bench['sharpe_ratio'].sort_values(ascending=True)
        axes[0, 1].barh(range(len(sharpe_sorted)), sharpe_sorted.values, alpha=0.7)
        axes[0, 1].set_yticks(range(len(sharpe_sorted)))
        axes[0, 1].set_yticklabels([x.capitalize() for x in sharpe_sorted.index])
        axes[0, 1].set_xlabel('Sharpe Ratio', fontsize=12)
        axes[0, 1].set_title('Risk-Adjusted Returns', fontsize=14, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3, axis='x')
        
        # 3. Maximum Drawdowns
        dd_sorted = metrics_no_bench['max_drawdown'].sort_values(ascending=True)
        axes[1, 0].barh(range(len(dd_sorted)), dd_sorted.values * 100, 
                       alpha=0.7, color='red')
        axes[1, 0].set_yticks(range(len(dd_sorted)))
        axes[1, 0].set_yticklabels([x.capitalize() for x in dd_sorted.index])
        axes[1, 0].set_xlabel('Maximum Drawdown (%)', fontsize=12)
        axes[1, 0].set_title('Worst Declines', fontsize=14, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3, axis='x')
        
        # 4. Alpha (if available)
        if 'alpha' in metrics_no_bench.columns:
            alpha_sorted = metrics_no_bench['alpha'].sort_values(ascending=True)
            axes[1, 1].barh(range(len(alpha_sorted)), alpha_sorted.values * 100, alpha=0.7)
            axes[1, 1].set_yticks(range(len(alpha_sorted)))
            axes[1, 1].set_yticklabels([x.capitalize() for x in alpha_sorted.index])
            axes[1, 1].set_xlabel('Alpha (%)', fontsize=12)
            axes[1, 1].set_title('Excess Returns vs Benchmark', fontsize=14, fontweight='bold')
            axes[1, 1].grid(True, alpha=0.3, axis='x')
            axes[1, 1].axvline(x=0, color='black', linestyle='--', linewidth=1)
        
        plt.tight_layout()
        plt.savefig('metrics_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✓ Saved metrics_comparison.png")
    
    def plot_rolling_sharpe(self, window=252):
        """
        Plot rolling Sharpe ratio over time
        """
        daily_returns = self.results.pct_change().dropna()
        
        plt.figure(figsize=(16, 8))
        
        for col in daily_returns.columns:
            rolling_mean = daily_returns[col].rolling(window).mean() * 252
            rolling_std = daily_returns[col].rolling(window).std() * np.sqrt(252)
            rolling_sharpe = (rolling_mean - 0.02) / rolling_std
            
            if col == 'benchmark':
                plt.plot(rolling_sharpe.index, rolling_sharpe, 
                        linewidth=3, linestyle='--', label='Benchmark', alpha=0.7, color='black')
            else:
                plt.plot(rolling_sharpe.index, rolling_sharpe, 
                        linewidth=2, label=col.capitalize(), alpha=0.8)
        
        plt.title(f'{window}-Day Rolling Sharpe Ratio', fontsize=18, fontweight='bold')
        plt.xlabel('Date', fontsize=14)
        plt.ylabel('Sharpe Ratio', fontsize=14)
        plt.legend(fontsize=12, loc='best')
        plt.grid(True, alpha=0.3)
        plt.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)
        
        plt.tight_layout()
        plt.savefig('rolling_sharpe.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✓ Saved rolling_sharpe.png")
    
    def create_summary_table(self):
        """
        Create a nice summary table image
        """
        fig, ax = plt.subplots(figsize=(14, 8))
        ax.axis('tight')
        ax.axis('off')
        
        # Prepare data
        display_metrics = self.metrics[['total_return', 'annual_return', 'volatility', 
                                       'sharpe_ratio', 'max_drawdown', 'calmar_ratio']].copy()
        
        # Format as percentages
        for col in ['total_return', 'annual_return', 'volatility', 'max_drawdown']:
            display_metrics[col] = (display_metrics[col] * 100).round(2).astype(str) + '%'
        
        display_metrics['sharpe_ratio'] = display_metrics['sharpe_ratio'].round(2)
        display_metrics['calmar_ratio'] = display_metrics['calmar_ratio'].round(2)
        
        # Rename columns
        display_metrics.columns = ['Total Return', 'Annual Return', 'Volatility', 
                                   'Sharpe Ratio', 'Max Drawdown', 'Calmar Ratio']
        
        # Create table
        table = ax.table(cellText=display_metrics.values,
                        rowLabels=[x.capitalize() for x in display_metrics.index],
                        colLabels=display_metrics.columns,
                        cellLoc='center',
                        loc='center')
        
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # Color header
        for i in range(len(display_metrics.columns)):
            table[(0, i)].set_facecolor('#40466e')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Color row labels
        for i in range(len(display_metrics)):
            table[(i+1, -1)].set_facecolor('#40466e')
            table[(i+1, -1)].set_text_props(weight='bold', color='white')
        
        plt.title('Performance Metrics Summary', fontsize=16, fontweight='bold', pad=20)
        plt.savefig('metrics_table.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✓ Saved metrics_table.png")
    
    def generate_all_visualizations(self):
        """
        Generate all visualizations at once
        """
        print("\nGenerating visualizations...")
        print("-" * 50)
        
        self.plot_cumulative_performance()
        self.plot_drawdowns()
        self.plot_returns_distribution()
        self.plot_metrics_comparison()
        self.plot_rolling_sharpe()
        self.create_summary_table()
        
        print("-" * 50)
        print("✓ All visualizations complete!")


# Test the code
if __name__ == "__main__":
    # Load results
    results = pd.read_csv('backtest_results.csv', index_col=0, parse_dates=True)
    metrics = pd.read_csv('performance_metrics.csv', index_col=0)
    
    # Create visualizations
    viz = Visualizer(results, metrics)
    viz.generate_all_visualizations()