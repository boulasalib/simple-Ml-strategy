"""
Advanced ML Trading Strategy - Data Handler
Comprehensive data acquisition, preprocessing, and feature engineering
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import requests
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import warnings
warnings.filterwarnings('ignore')

class TradingDataHandler:
    def __init__(self):
        self.data_cache = {}
        self.last_update = {}
        self.symbols_universe = []
        
    def get_high_momentum_stocks(self, min_volume=1000000, min_price=10, max_price=500):
        """
        Get universe of high-momentum stocks suitable for ML trading
        Focus on liquid, volatile stocks with good momentum potential
        """
        # S&P 500 components for liquidity
        sp500_url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        try:
            tables = pd.read_html(sp500_url)
            sp500_symbols = tables[0]['Symbol'].tolist()[:100]  # Top 100 for speed
        except:
            # Fallback high-momentum stock universe (updated valid tickers)
            sp500_symbols = [
                'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'NVDA', 'META', 'NFLX',
                'AMD', 'CRM', 'ADBE', 'PYPL', 'ROKU', 'SHOP', 'DOCU', 'PTON',
                'MRNA', 'BNTX', 'TDOC', 'CRSP', 'EDIT', 'NTLA', 'BEAM', 'REGN',
                'COIN', 'RBLX', 'HOOD', 'UPST', 'AFRM', 'PLTR', 'SNOW', 'DDOG',
                'CRWD', 'ZS', 'OKTA', 'NET', 'FSLY', 'TWLO', 'WORK', 'UBER',
                'LYFT', 'ABNB', 'DASH', 'PINS', 'SNAP', 'TWTR', 'SPOT', 'ZM'
            ]
        
        # Filter for high momentum candidates
        momentum_stocks = []
        
        # First, try to get some basic data to test connectivity
        try:
            current_data = self.batch_download_data(sp500_symbols[:20], period="1mo")
        except Exception as e:
            print(f"Data download error: {e}")
            # If batch download fails, return a curated list of reliable stocks
            return [
                'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'NVDA', 'META', 'NFLX',
                'AMD', 'CRM', 'ADBE', 'PYPL', 'MRNA', 'REGN', 'COIN', 'RBLX'
            ]
        
        if current_data.empty:
            print("No data available, using default momentum stocks")
            return [
                'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'NVDA', 'META', 'NFLX',
                'AMD', 'CRM', 'ADBE', 'PYPL', 'MRNA', 'REGN', 'COIN', 'RBLX'
            ]
        
        for symbol in current_data.columns.levels[1]:
            try:
                symbol_data = current_data.xs(symbol, level=1, axis=1)
                
                # Volume and price filters
                avg_volume = symbol_data['Volume'].mean()
                current_price = symbol_data['Close'].iloc[-1]
                
                if avg_volume >= min_volume and min_price <= current_price <= max_price:
                    # Momentum and volatility criteria
                    returns_5d = symbol_data['Close'].pct_change(5).iloc[-1]
                    volatility = symbol_data['Close'].pct_change().rolling(20).std().iloc[-1]
                    
                    # Select high momentum or high volatility stocks
                    if abs(returns_5d) > 0.05 or volatility > 0.02:
                        momentum_stocks.append(symbol)
                        
            except Exception as e:
                continue
        
        # Ensure we have at least some stocks to trade
        if len(momentum_stocks) < 5:
            print("Adding reliable backup stocks due to insufficient momentum stocks")
            backup_stocks = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'NVDA', 'META', 'NFLX']
            momentum_stocks.extend([s for s in backup_stocks if s not in momentum_stocks])
        
        self.symbols_universe = momentum_stocks[:30]  # Top 30 for focused trading
        return self.symbols_universe
    
    def batch_download_data(self, symbols, period="1y", interval="1d"):
        """Download data for multiple symbols efficiently"""
        try:
            print(f"Downloading data for {len(symbols)} symbols...")
            
            # Use yfinance batch download for efficiency
            data = yf.download(symbols, period=period, interval=interval, 
                             group_by='ticker', progress=False, threads=True)
            
            if data.empty:
                print("No data downloaded")
                return pd.DataFrame()
            
            print(f"Downloaded data shape: {data.shape}")
            print(f"Data columns: {data.columns}")
            print(f"Data index type: {type(data.index)}")
            
            # Handle single vs multiple symbols
            if len(symbols) == 1:
                # For single symbol, create proper structure
                symbol = symbols[0]
                if not isinstance(data.columns, pd.MultiIndex):
                    data.columns = pd.MultiIndex.from_product([[symbol], data.columns])
            
            # Clean and forward-fill missing data
            data = data.dropna(how='all').fillna(method='ffill')
            
            print(f"Cleaned data shape: {data.shape}")
            return data
            
        except Exception as e:
            print(f"Error downloading batch data: {e}")
            import traceback
            traceback.print_exc()
            return pd.DataFrame()
    
    def get_real_time_data(self, symbols):
        """Get real-time price data for trading"""
        real_time_prices = {}
        
        def fetch_price(symbol):
            try:
                ticker = yf.Ticker(symbol)
                info = ticker.history(period="1d", interval="1m")
                if not info.empty:
                    return symbol, info['Close'].iloc[-1]
            except:
                pass
            return symbol, None
        
        # Use threading for faster real-time data retrieval
        with ThreadPoolExecutor(max_workers=10) as executor:
            future_to_symbol = {executor.submit(fetch_price, symbol): symbol 
                              for symbol in symbols}
            
            for future in as_completed(future_to_symbol):
                symbol, price = future.result()
                if price is not None:
                    real_time_prices[symbol] = price
        
        return real_time_prices
    
    def enhanced_feature_engineering(self, data):
        """
        Simplified but powerful feature engineering that works with any data structure
        """
        if data.empty:
            print("No data provided for feature engineering")
            return pd.DataFrame()
        
        print(f"Starting feature engineering on data shape: {data.shape}")
        print(f"Data columns: {list(data.columns)}")
        
        # Work with the raw data structure from yfinance
        enhanced_features = []
        
        # Check if we have MultiIndex columns (multiple symbols)
        if isinstance(data.columns, pd.MultiIndex):
            print("Processing MultiIndex data...")
            symbols = data.columns.levels[0]
            
            for symbol in symbols:
                try:
                    # Extract data for this symbol
                    symbol_data = data[symbol].copy()
                    symbol_data = symbol_data.dropna()
                    
                    if len(symbol_data) < 50:  # Need minimum data
                        print(f"Insufficient data for {symbol}: {len(symbol_data)} rows")
                        continue
                    
                    # Create features for this symbol
                    features_df = self.create_symbol_features(symbol_data, symbol)
                    
                    if not features_df.empty:
                        enhanced_features.append(features_df)
                        print(f"Created {features_df.shape[1]} features for {symbol}")
                        
                except Exception as e:
                    print(f"Error processing {symbol}: {e}")
                    continue
        else:
            print("Processing single symbol data...")
            # Single symbol data
            features_df = self.create_symbol_features(data, "SINGLE")
            if not features_df.empty:
                enhanced_features.append(features_df)
        
        # Combine all features
        if enhanced_features:
            result = pd.concat(enhanced_features, keys=[f"Symbol_{i}" for i in range(len(enhanced_features))])
            print(f"Final enhanced data shape: {result.shape}")
            return result
        else:
            print("No features created")
            return pd.DataFrame()
    
    def create_symbol_features(self, symbol_data, symbol_name):
        """Create features for a single symbol"""
        try:
            df = symbol_data.copy()
            
            # Ensure we have the basic OHLCV columns
            required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                print(f"Missing columns for {symbol_name}: {missing_cols}")
                return pd.DataFrame()
            
            # Price-based features
            for window in [5, 10, 20]:
                df[f'return_{window}d'] = df['Close'].pct_change(window)
                df[f'sma_{window}'] = df['Close'].rolling(window).mean()
                df[f'sma_ratio_{window}'] = df['Close'] / df[f'sma_{window}']
                df[f'volatility_{window}d'] = df['Close'].pct_change().rolling(window).std()
            
            # Volume features
            df['volume_sma_20'] = df['Volume'].rolling(20).mean()
            df['volume_ratio'] = df['Volume'] / df['volume_sma_20']
            df['price_volume_trend'] = df['Close'].pct_change() * df['volume_ratio']
            
            # Technical indicators
            df['rsi'] = self.calculate_rsi(df['Close'], 14)
            df['macd'], df['macd_signal'] = self.calculate_macd(df['Close'])
            
            # High-Low features
            df['hl_ratio'] = (df['High'] - df['Low']) / df['Close']
            df['close_position'] = (df['Close'] - df['Low']) / (df['High'] - df['Low'])
            
            # Gap and momentum features
            df['gap'] = (df['Open'] - df['Close'].shift(1)) / df['Close'].shift(1)
            df['intraday_return'] = (df['Close'] - df['Open']) / df['Open']
            
            # Trend features
            df['trend_5d'] = df['Close'].rolling(5).apply(lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) == 5 else 0)
            df['trend_20d'] = df['Close'].rolling(20).apply(lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) == 20 else 0)
            
            # Bollinger Bands position
            df['bb_position'] = self.bollinger_position(df['Close'])
            
            # Momentum oscillators
            df['williams_r'] = self.williams_r(df['High'], df['Low'], df['Close'])
            
            # Add symbol identifier
            df['symbol'] = symbol_name
            
            # Clean the data
            df = df.replace([np.inf, -np.inf], np.nan)
            df = df.dropna()
            
            print(f"Created {len(df)} samples with {len(df.columns)} features for {symbol_name}")
            return df
            
        except Exception as e:
            print(f"Error creating features for {symbol_name}: {e}")
            import traceback
            traceback.print_exc()
            return pd.DataFrame()
    
    def calculate_rsi(self, prices, period=14):
        """Calculate RSI for momentum confirmation"""
        try:
            delta = prices.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs))
            return rsi.fillna(50)  # Fill NaN with neutral RSI
        except:
            return pd.Series(50, index=prices.index)  # Return neutral RSI on error
    
    def calculate_macd(self, prices, fast=12, slow=26, signal=9):
        """MACD for trend momentum"""
        try:
            ema_fast = prices.ewm(span=fast).mean()
            ema_slow = prices.ewm(span=slow).mean()
            macd = ema_fast - ema_slow
            signal_line = macd.ewm(span=signal).mean()
            return macd.fillna(0), signal_line.fillna(0)
        except:
            return pd.Series(0, index=prices.index), pd.Series(0, index=prices.index)
    
    def bollinger_position(self, prices, period=20, std_dev=2):
        """Position within Bollinger Bands"""
        try:
            sma = prices.rolling(period).mean()
            std = prices.rolling(period).std()
            upper_band = sma + (std * std_dev)
            lower_band = sma - (std * std_dev)
            position = (prices - lower_band) / (upper_band - lower_band)
            return position.fillna(0.5)  # Fill with middle position
        except:
            return pd.Series(0.5, index=prices.index)
    
    def williams_r(self, high, low, close, period=14):
        """Williams %R oscillator"""
        try:
            highest_high = high.rolling(period).max()
            lowest_low = low.rolling(period).min()
            wr = -100 * (highest_high - close) / (highest_high - lowest_low)
            return wr.fillna(-50)  # Fill with neutral value
        except:
            return pd.Series(-50, index=close.index)
    
    def add_advanced_indicators(self, data):
        """Add sophisticated technical indicators"""
        df = data.copy()
        
        # Check if MultiIndex exists
        if isinstance(df.index, pd.MultiIndex):
            def apply_to_symbol(group):
                return self._calculate_indicators_for_group(group)
            return df.groupby(level=1).apply(apply_to_symbol)
        else:
            return self._calculate_indicators_for_group(df)
    
    def _calculate_indicators_for_group(self, group):
        """Calculate indicators for a single symbol group"""
        try:
            # Stochastic Oscillator
            low_min = group['Low'].rolling(14).min()
            high_max = group['High'].rolling(14).max()
            group['stoch_k'] = 100 * (group['Close'] - low_min) / (high_max - low_min)
            group['stoch_d'] = group['stoch_k'].rolling(3).mean()
            
            # Williams %R
            group['williams_r'] = -100 * (high_max - group['Close']) / (high_max - low_min)
            
            # Commodity Channel Index
            typical_price = (group['High'] + group['Low'] + group['Close']) / 3
            group['cci'] = (typical_price - typical_price.rolling(20).mean()) / (0.015 * typical_price.rolling(20).std())
            
            # Average True Range
            high_low = group['High'] - group['Low']
            high_close = np.abs(group['High'] - group['Close'].shift())
            low_close = np.abs(group['Low'] - group['Close'].shift())
            true_range = np.maximum(high_low, np.maximum(high_close, low_close))
            group['atr'] = true_range.rolling(14).mean()
            
            # Parabolic SAR approximation
            group['sar'] = group['Close'].rolling(20).min() * 1.02  # Simplified
            
            return group
        except Exception as e:
            print(f"Error calculating indicators: {e}")
            return group
    
    def add_microstructure_features(self, data):
        """Add market microstructure features for intraday patterns"""
        df = data.copy()
        
        if isinstance(df.index, pd.MultiIndex):
            def apply_to_symbol(group):
                return self._calculate_microstructure_for_group(group)
            return df.groupby(level=1).apply(apply_to_symbol)
        else:
            return self._calculate_microstructure_for_group(df)
    
    def _calculate_microstructure_for_group(self, group):
        """Calculate microstructure features for a single symbol group"""
        try:
            # Bid-Ask spread proxy using high-low
            group['spread_proxy'] = (group['High'] - group['Low']) / group['Close']
            
            # Price impact proxy
            group['price_impact'] = group['Close'].pct_change() / (group['Volume'] / group['Volume'].rolling(20).mean())
            
            # Intraday patterns
            group['open_close_ratio'] = group['Open'] / group['Close'].shift(1)
            group['high_close_ratio'] = group['High'] / group['Close']
            group['low_close_ratio'] = group['Low'] / group['Close']
            
            # Volume patterns
            group['volume_price_trend'] = (group['Close'] - group['Close'].shift(1)) * group['Volume']
            group['on_balance_volume'] = group['volume_price_trend'].cumsum()
            
            # Money Flow Index approximation
            typical_price = (group['High'] + group['Low'] + group['Close']) / 3
            money_flow = typical_price * group['Volume']
            positive_flow = money_flow.where(typical_price > typical_price.shift(1), 0).rolling(14).sum()
            negative_flow = money_flow.where(typical_price < typical_price.shift(1), 0).rolling(14).sum()
            group['money_flow_index'] = 100 - (100 / (1 + positive_flow / negative_flow))
            
            return group
        except Exception as e:
            print(f"Error calculating microstructure features: {e}")
            return group
    
    def add_regime_features(self, data):
        """Add market regime detection features"""
        df = data.copy()
        
        if isinstance(df.index, pd.MultiIndex):
            def apply_to_symbol(group):
                return self._calculate_regime_for_group(group)
            return df.groupby(level=1).apply(apply_to_symbol)
        else:
            return self._calculate_regime_for_group(df)
    
    def _calculate_regime_for_group(self, group):
        """Calculate regime features for a single symbol group"""
        try:
            # Trend strength
            returns = group['Close'].pct_change()
            
            # Trend consistency
            group['trend_consistency'] = returns.rolling(10).apply(
                lambda x: (x > 0).sum() / len(x) if len(x) > 0 else 0.5
            )
            
            # Volatility regime
            volatility = returns.rolling(20).std()
            group['vol_regime'] = volatility / volatility.rolling(60).mean()
            
            # Momentum regime
            momentum_5d = group['Close'].pct_change(5)
            momentum_20d = group['Close'].pct_change(20)
            group['momentum_regime'] = momentum_5d / momentum_20d
            
            # Market stress indicator
            group['stress_indicator'] = (volatility > volatility.rolling(60).quantile(0.8)).astype(int)
            
            return group
        except Exception as e:
            print(f"Error calculating regime features: {e}")
            return group
    
    def prepare_training_data(self, symbols, lookback_days=252):
        """Prepare comprehensive training dataset with robust error handling"""
        print("Downloading and preparing training data...")
        
        # Calculate period string for yfinance
        if lookback_days <= 60:
            period = "2mo"
        elif lookback_days <= 120:
            period = "6mo"
        elif lookback_days <= 365:
            period = "1y"
        elif lookback_days <= 730:
            period = "2y"
        else:
            period = "5y"
        
        # Download historical data using period parameter
        raw_data = self.batch_download_data(symbols, period=period)
        
        if raw_data.empty:
            print("Failed to download training data - trying individual symbol downloads...")
            # Fallback: try downloading symbols individually
            individual_data = []
            for symbol in symbols[:5]:  # Limit to 5 symbols for safety
                try:
                    single_data = yf.download(symbol, period=period, progress=False)
                    if not single_data.empty:
                        single_data['symbol'] = symbol
                        individual_data.append(single_data)
                        print(f"Downloaded data for {symbol}: {len(single_data)} rows")
                except Exception as e:
                    print(f"Failed to download {symbol}: {e}")
                    continue
            
            if individual_data:
                # Combine individual downloads
                raw_data = pd.concat(individual_data, keys=[df['symbol'].iloc[0] for df in individual_data])
                print(f"Combined individual downloads: {raw_data.shape}")
            else:
                print("All download attempts failed")
                return pd.DataFrame()
        
        # Enhance with features
        enhanced_data = self.enhanced_feature_engineering(raw_data)
        
        if enhanced_data.empty:
            print("Feature engineering failed")
            return pd.DataFrame()
        
        # Add target variables for different prediction horizons
        print("Adding target variables...")
        try:
            # Handle different data structures for target creation
            if isinstance(enhanced_data.index, pd.MultiIndex):
                # MultiIndex case - group by symbol level
                for horizon in [1, 3, 5]:
                    target_name = f'target_{horizon}d'
                    enhanced_data[target_name] = enhanced_data.groupby(level=1)['Close'].transform(
                        lambda x: x.shift(-horizon).pct_change(horizon)
                    )
            elif 'symbol' in enhanced_data.columns:
                # Symbol column case - group by symbol
                for horizon in [1, 3, 5]:
                    target_name = f'target_{horizon}d'
                    enhanced_data[target_name] = enhanced_data.groupby('symbol')['Close'].transform(
                        lambda x: x.shift(-horizon).pct_change(horizon)
                    )
            else:
                # Single symbol or flat structure
                for horizon in [1, 3, 5]:
                    target_name = f'target_{horizon}d'
                    enhanced_data[target_name] = enhanced_data['Close'].shift(-horizon).pct_change(horizon)
            
            # Remove rows without targets
            enhanced_data = enhanced_data.dropna()
            
        except Exception as e:
            print(f"Error adding targets: {e}")
            # At minimum, add a simple 5-day forward return
            try:
                enhanced_data['target_5d'] = enhanced_data['Close'].shift(-5).pct_change(5)
                enhanced_data = enhanced_data.dropna()
            except:
                print("Failed to add any targets")
                return pd.DataFrame()
        
        print(f"Prepared training data with {len(enhanced_data)} samples and {len(enhanced_data.columns)} features")
        
        # Final validation
        if len(enhanced_data) < 100:
            print("Warning: Very limited training data available")
            
        # Ensure we have basic required columns
        required_cols = ['Close', 'Volume']
        missing_required = [col for col in required_cols if col not in enhanced_data.columns]
        if missing_required:
            print(f"Warning: Missing required columns: {missing_required}")
        
        return enhanced_data
    
    def get_market_data_stream(self, symbols, update_interval=60):
        """Create a real-time data stream for live trading"""
        while True:
            try:
                # Get current prices
                current_prices = self.get_real_time_data(symbols)
                
                # Get latest daily data for feature calculation
                latest_data = self.batch_download_data(symbols, period="3mo")
                
                if not latest_data.empty:
                    # Enhance with features
                    enhanced_latest = self.enhanced_feature_engineering(latest_data)
                    
                    yield {
                        'timestamp': datetime.now(),
                        'prices': current_prices,
                        'features': enhanced_latest,
                        'symbols': symbols
                    }
                
                time.sleep(update_interval)
                
            except Exception as e:
                print(f"Error in data stream: {e}")
                time.sleep(update_interval)
                continue