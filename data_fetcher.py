import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
class DataFetcher:
    """
    This class handles all data fetching from Yahoo Finance.
    We'll get price data AND fundamental data (P/E, P/B, etc.)
    """
    
    def __init__(self, start_date, end_date):
        """
        Initialize with date range for historical data
        
        Args:
            start_date: String like "2010-01-01"
            end_date: String like "2023-12-31"
        """
        self.start_date = start_date
        self.end_date = end_date
        
    def get_sp500_tickers(self):
        """
        Get list of S&P 500 stock tickers
        """
        # Updated list without BRK.B (causes issues)
        # Using 20 most liquid large caps
        tickers = [
            'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA',
            'META', 'TSLA', 'JPM', 'V', 'WMT',
            'MA', 'UNH', 'HD', 'PG', 'JNJ',
            'XOM', 'BAC', 'CVX', 'ABBV', 'KO'
        ]
        
        print(f"Using {len(tickers)} stocks for analysis")
        return tickers
    
    def get_price_data(self, tickers):
        """
        Download historical price data for all tickers
        
        Args:
            tickers: List of stock symbols
            
        Returns:
            DataFrame with adjusted close prices
        """
        print(f"Downloading price data from {self.start_date} to {self.end_date}...")
        
        # Download data ONE TICKER AT A TIME (more reliable)
        prices_dict = {}
        
        for ticker in tickers:
            try:
                print(f"Downloading {ticker}...", end=" ")
                stock = yf.Ticker(ticker)
                data = stock.history(
                    start=self.start_date,
                    end=self.end_date
                )
                
                if len(data) > 0 and 'Close' in data.columns:
                    # Use Close price (it's already adjusted in newer yfinance)
                    prices_dict[ticker] = data['Close']
                    print("✓")
                else:
                    print("✗ (no data)")
                    
            except Exception as e:
                print(f"✗ (error: {e})")
                continue
        
        if len(prices_dict) == 0:
            print("\n✗ ERROR: Could not download any stock data!")
            print("This might be a yfinance API issue. Trying alternative method...")
            
            # Fallback: try downloading all at once
            try:
                data = yf.download(
                    tickers,
                    start=self.start_date,
                    end=self.end_date,
                    group_by='ticker',
                    auto_adjust=True
                )
                
                for ticker in tickers:
                    try:
                        if ticker in data.columns.levels[0]:
                            prices_dict[ticker] = data[ticker]['Close']
                            print(f"{ticker} ✓")
                    except:
                        pass
            except Exception as e:
                print(f"Fallback also failed: {e}")
        
        # Combine into single DataFrame
        prices = pd.DataFrame(prices_dict)
        
        if len(prices) == 0:
            raise ValueError("Could not download any stock data. Check internet connection or try again later.")
        
        # Remove any stocks with too much missing data
        threshold = 0.8 * len(prices)
        prices = prices.dropna(thresh=threshold, axis=1)
        
        # Forward fill any remaining missing values
        prices = prices.ffill()  # Updated syntax
        
        print(f"\n✓ Successfully downloaded data for {len(prices.columns)} stocks")
        print(f"Date range: {prices.index[0].date()} to {prices.index[-1].date()}")
        print(f"Total trading days: {len(prices)}")
        
        return prices
    
    def calculate_returns(self, prices):
        """
        Calculate returns from prices
        
        We use log returns because they're mathematically nicer:
        - Symmetric (10% up then 10% down ≈ back to start)
        - Additive (can sum across time)
        
        Args:
            prices: DataFrame of prices
            
        Returns:
            DataFrame of returns
        """
        # Log return = ln(Price_today / Price_yesterday)
        returns = np.log(prices / prices.shift(1))
        
        # First row will be NaN (no previous price), drop it
        returns = returns.dropna()
        
        print(f"Calculated returns for {len(returns)} days")
        return returns
    
    def get_fundamental_data(self, ticker):
        """
        Get fundamental metrics for a single stock
        
        This is what we'll use for factor calculations:
        - P/E ratio (value)
        - P/B ratio (value)
        - Market cap (size)
        - ROE (quality)
        - Debt/Equity (quality)
        
        Args:
            ticker: Stock symbol
            
        Returns:
            Dictionary of metrics
        """
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            
            # Extract the metrics we care about
            # Some might be missing, so we use .get() with default values
            metrics = {
                'ticker': ticker,
                'market_cap': info.get('marketCap', np.nan),
                'pe_ratio': info.get('trailingPE', np.nan),
                'pb_ratio': info.get('priceToBook', np.nan),
                'roe': info.get('returnOnEquity', np.nan),
                'debt_to_equity': info.get('debtToEquity', np.nan),
                'beta': info.get('beta', np.nan),
                'dividend_yield': info.get('dividendYield', np.nan)
            }
            
            return metrics
            
        except Exception as e:
            print(f"Error getting data for {ticker}: {e}")
            return None
    
    def get_all_fundamentals(self, tickers):
        """
        Get fundamental data for all tickers
        
        This is slow (API rate limits), so we'll cache the results
        
        Args:
            tickers: List of stock symbols
            
        Returns:
            DataFrame with fundamental metrics
        """
        print(f"Fetching fundamental data for {len(tickers)} stocks...")
        print("This may take a few minutes...")
        
        fundamentals = []
        
        for i, ticker in enumerate(tickers):
            if (i + 1) % 10 == 0:
                print(f"Progress: {i + 1}/{len(tickers)} stocks")
            
            metrics = self.get_fundamental_data(ticker)
            if metrics:
                fundamentals.append(metrics)
        
        df = pd.DataFrame(fundamentals)
        
        # Remove stocks with too much missing data
        # Need at least P/E, P/B, and market cap
        df = df.dropna(subset=['pe_ratio', 'pb_ratio', 'market_cap'])
        
        print(f"Successfully got fundamentals for {len(df)} stocks")
        return df


# Test the code
if __name__ == "__main__":
    # Create fetcher for 2019-2024 (5 years of data)
    fetcher = DataFetcher("2019-01-01", "2024-01-01")
    
    # Get tickers
    tickers = fetcher.get_sp500_tickers()
    
    # Get price data
    prices = fetcher.get_price_data(tickers)
    print("\nPrice data preview:")
    print(prices.head())
    
    # Calculate returns
    returns = fetcher.calculate_returns(prices)
    print("\nReturns preview:")
    print(returns.head())
    
    # Get fundamentals (this will be slow)
    fundamentals = fetcher.get_all_fundamentals(tickers)
    print("\nFundamentals preview:")
    print(fundamentals.head())
    
    # Save data so we don't have to download again
    prices.to_csv('prices.csv')
    returns.to_csv('returns.csv')
    fundamentals.to_csv('fundamentals.csv')
    print("\nData saved to CSV files!")