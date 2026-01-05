import pandas as pd
import numpy as np

class FactorCalculator:
    """
    Calculate factor scores for each stock
    
    Factors we'll compute:
    1. Value (low P/E, low P/B = undervalued)
    2. Momentum (recent price performance)
    3. Quality (high ROE, low debt)
    4. Size (small cap tends to outperform)
    5. Low Volatility (stable stocks)
    """
    
    def __init__(self, fundamentals_df, returns_df, prices_df):
        """
        Args:
            fundamentals_df: DataFrame with fundamental metrics
            returns_df: DataFrame with daily returns
            prices_df: DataFrame with daily prices
        """
        self.fundamentals = fundamentals_df.set_index('ticker')
        self.returns = returns_df
        self.prices = prices_df
        
    def calculate_value_score(self):
        """
        Value Factor: Cheaper stocks tend to outperform
        
        We use:
        - P/E ratio (lower is better)
        - P/B ratio (lower is better)
        
        Returns:
            Series with value scores (higher = more value)
        """
        # Lower P/E and P/B = higher value score
        # So we invert them (1/PE)
        
        value_score = pd.Series(index=self.fundamentals.index)
        
        # Inverse P/E (avoid division by zero)
        pe_inverse = 1 / self.fundamentals['pe_ratio'].replace(0, np.nan)
        
        # Inverse P/B
        pb_inverse = 1 / self.fundamentals['pb_ratio'].replace(0, np.nan)
        
        # Combine (simple average)
        value_score = (pe_inverse + pb_inverse) / 2
        
        return value_score
    
    def calculate_momentum_score(self, lookback_days=252):
        """
        Momentum Factor: Stocks that went up tend to keep going up
        
        We calculate: return over past 12 months (252 trading days)
        Excluding most recent month (to avoid short-term reversal)
        
        Args:
            lookback_days: How far back to look (default 252 = 1 year)
            
        Returns:
            Series with momentum scores
        """
        # Calculate trailing 12-month return, skipping last month
        # This is standard momentum calculation
        
        momentum_score = pd.Series(index=self.prices.columns)
        
        for ticker in self.prices.columns:
            if ticker in self.fundamentals.index:
                # Get prices for this stock
                prices = self.prices[ticker].dropna()
                
                if len(prices) >= lookback_days + 21:  # Need enough data
                    # Price 12 months ago
                    start_price = prices.iloc[-lookback_days - 21]
                    # Price 1 month ago (skip most recent month)
                    end_price = prices.iloc[-21]
                    
                    # Calculate return
                    momentum_score[ticker] = (end_price / start_price) - 1
        
        return momentum_score.dropna()
    
    def calculate_quality_score(self):
        """
        Quality Factor: Profitable, stable companies
        
        We use:
        - ROE (return on equity - higher is better)
        - Debt/Equity (lower is better)
        
        Returns:
            Series with quality scores
        """
        quality_score = pd.Series(index=self.fundamentals.index)
        
        # ROE (higher is better)
        roe = self.fundamentals['roe'].fillna(0)
        
        # Inverse debt/equity (lower debt is better)
        # Add 1 to avoid division by zero for zero-debt companies
        debt_inverse = 1 / (self.fundamentals['debt_to_equity'].fillna(100) + 1)
        
        # Combine
        quality_score = (roe + debt_inverse) / 2
        
        return quality_score
    
    def calculate_size_score(self):
        """
        Size Factor: Small cap stocks tend to outperform
        
        We use market cap (smaller = higher score)
        
        Returns:
            Series with size scores (higher = smaller company)
        """
        # Inverse of market cap
        # Smaller companies = higher score
        
        market_caps = self.fundamentals['market_cap']
        
        # Invert (smaller = better)
        size_score = 1 / market_caps
        
        return size_score
    
    def calculate_low_vol_score(self, lookback_days=252):
        """
        Low Volatility Factor: Less volatile stocks tend to outperform
        (The "low-risk anomaly")
        
        We calculate: standard deviation of returns over past year
        Lower volatility = higher score
        
        Args:
            lookback_days: How far back to look
            
        Returns:
            Series with low-vol scores (higher = lower volatility)
        """
        vol_score = pd.Series(index=self.returns.columns)
        
        for ticker in self.returns.columns:
            if ticker in self.fundamentals.index:
                # Get returns for this stock
                returns = self.returns[ticker].dropna()
                
                if len(returns) >= lookback_days:
                    # Calculate volatility (annualized)
                    recent_returns = returns.iloc[-lookback_days:]
                    volatility = recent_returns.std() * np.sqrt(252)
                    
                    # Invert: lower volatility = higher score
                    vol_score[ticker] = 1 / volatility if volatility > 0 else 0
        
        return vol_score.dropna()
    
    def normalize_scores(self, scores):
        """
        Normalize scores to z-scores (mean=0, std=1)
        
        This makes different factors comparable
        
        Args:
            scores: Series of raw scores
            
        Returns:
            Series of normalized scores
        """
        return (scores - scores.mean()) / scores.std()
    
    def calculate_all_factors(self):
        """
        Calculate all factor scores and combine into DataFrame
        
        Returns:
            DataFrame with columns for each factor
        """
        print("Calculating factor scores...")
        
        # Calculate each factor
        value = self.calculate_value_score()
        momentum = self.calculate_momentum_score()
        quality = self.calculate_quality_score()
        size = self.calculate_size_score()
        low_vol = self.calculate_low_vol_score()
        
        # Combine into DataFrame
        factors = pd.DataFrame({
            'value': value,
            'momentum': momentum,
            'quality': quality,
            'size': size,
            'low_vol': low_vol
        })
        
        # Only keep stocks with all factors available
        factors = factors.dropna()
        
        print(f"Calculated factors for {len(factors)} stocks")
        
        # Normalize each factor to z-scores
        for col in factors.columns:
            factors[col] = self.normalize_scores(factors[col])
        
        # Add composite score (equal-weighted average of all factors)
        factors['composite'] = factors.mean(axis=1)
        
        return factors


# Test the code
if __name__ == "__main__":
    # Load data
    fundamentals = pd.read_csv('fundamentals.csv')
    returns = pd.read_csv('returns.csv', index_col=0, parse_dates=True)
    prices = pd.read_csv('prices.csv', index_col=0, parse_dates=True)
    
    # Calculate factors
    calc = FactorCalculator(fundamentals, returns, prices)
    factors = calc.calculate_all_factors()
    
    print("\nFactor Scores Preview:")
    print(factors.head(10))
    
    print("\nTop 5 Value Stocks:")
    print(factors.nlargest(5, 'value')[['value']])
    
    print("\nTop 5 Momentum Stocks:")
    print(factors.nlargest(5, 'momentum')[['momentum']])
    
    print("\nTop 5 Quality Stocks:")
    print(factors.nlargest(5, 'quality')[['quality']])
    
    # Save
    factors.to_csv('factor_scores.csv')
    print("\nFactor scores saved to factor_scores.csv")