"""
Advanced ML Trading Strategy - Main Strategy Implementation
High-Risk, High-Return Momentum Strategy with Adaptive ML Models
"""

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

class HighReturnMLTradingStrategy:
    def __init__(self, initial_capital=100000, risk_multiplier=2.5):
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.risk_multiplier = risk_multiplier  # High risk for max returns
        self.positions = {}
        self.portfolio_history = []
        self.trade_log = []
        
        # Adaptive model ensemble for maximum predictive power
        self.models = {
            'momentum_rf': RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42),
            'trend_gb': GradientBoostingRegressor(n_estimators=150, max_depth=8, learning_rate=0.1, random_state=42),
            'volatility_mlp': MLPRegressor(hidden_layer_sizes=(100, 50, 25), max_iter=500, random_state=42)
        }
        
        self.ensemble = VotingRegressor([
            ('rf', self.models['momentum_rf']),
            ('gb', self.models['trend_gb']),
            ('mlp', self.models['volatility_mlp'])
        ])
        
        self.scaler = RobustScaler()
        self.feature_importance = {}
        self.model_confidence = 0.0
        
    def create_advanced_features(self, data, symbol):
        """Create comprehensive feature set for maximum signal capture"""
        df = data.copy()
        
        # Price momentum features (multiple timeframes)
        for period in [5, 10, 20, 50]:
            df[f'return_{period}d'] = df['Close'].pct_change(period)
            df[f'sma_ratio_{period}'] = df['Close'] / df['Close'].rolling(period).mean()
            df[f'momentum_score_{period}'] = df['Close'].rolling(period).apply(
                lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) == period else 0
            )
        
        # Volatility features for risk-adjusted signals
        df['volatility_5d'] = df['Close'].pct_change().rolling(5).std()
        df['volatility_20d'] = df['Close'].pct_change().rolling(20).std()
        df['vol_ratio'] = df['volatility_5d'] / df['volatility_20d']
        
        # Volume-price relationship (strong momentum indicator)
        df['volume_sma'] = df['Volume'].rolling(20).mean()
        df['volume_ratio'] = df['Volume'] / df['volume_sma']
        df['price_volume_trend'] = df['Close'].pct_change() * df['volume_ratio']
        
        # Technical momentum indicators
        df['rsi'] = self.calculate_rsi(df['Close'], 14)
        df['macd'], df['macd_signal'] = self.calculate_macd(df['Close'])
        df['bb_position'] = self.bollinger_position(df['Close'])
        
        # Gap and breakout features
        df['gap'] = (df['Open'] - df['Close'].shift(1)) / df['Close'].shift(1)
        df['intraday_return'] = (df['Close'] - df['Open']) / df['Open']
        
        # High-frequency momentum patterns
        df['overnight_gap'] = df['gap']
        df['intraday_momentum'] = df['intraday_return']
        df['gap_fill_ratio'] = np.where(df['gap'] != 0, df['intraday_return'] / df['gap'], 0)
        
        # Market regime detection
        df['trend_strength'] = abs(df['momentum_score_20'])
        df['volatility_regime'] = pd.qcut(df['volatility_20d'].dropna(), 3, labels=[0, 1, 2])
        
        return df.dropna()
    
    def calculate_rsi(self, prices, period=14):
        """Calculate RSI for momentum confirmation"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))
    
    def calculate_macd(self, prices, fast=12, slow=26, signal=9):
        """MACD for trend momentum"""
        ema_fast = prices.ewm(span=fast).mean()
        ema_slow = prices.ewm(span=slow).mean()
        macd = ema_fast - ema_slow
        signal_line = macd.ewm(span=signal).mean()
        return macd, signal_line
    
    def bollinger_position(self, prices, period=20, std_dev=2):
        """Position within Bollinger Bands"""
        sma = prices.rolling(period).mean()
        std = prices.rolling(period).std()
        upper_band = sma + (std * std_dev)
        lower_band = sma - (std * std_dev)
        return (prices - lower_band) / (upper_band - lower_band)
    
    def prepare_ml_data(self, df, target_days=5):
        """Prepare data for ML models with forward-looking returns"""
        try:
            # Target: future return (what we want to predict)
            if 'Close' in df.columns:
                df_copy = df.copy()
                df_copy['target'] = df_copy['Close'].shift(-target_days).pct_change(target_days)
            else:
                print("No 'Close' column found")
                return pd.DataFrame(), pd.Series(), []
            
            # Feature columns (exclude target and basic price data)
            exclude_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'target', 'symbol']
            feature_cols = [col for col in df_copy.columns if col not in exclude_cols]
            
            if not feature_cols:
                print("No feature columns found")
                return pd.DataFrame(), pd.Series(), []
            
            # Get features and target, removing rows without targets
            X = df_copy[feature_cols].iloc[:-target_days] if len(df_copy) > target_days else df_copy[feature_cols]
            y = df_copy['target'].iloc[:-target_days] if len(df_copy) > target_days else df_copy['target']
            
            # Remove NaN values
            valid_idx = ~y.isna() & ~X.isna().any(axis=1)
            X = X[valid_idx]
            y = y[valid_idx]
            
            return X, y, feature_cols
            
        except Exception as e:
            print(f"Error in prepare_ml_data: {e}")
            return pd.DataFrame(), pd.Series(), []
    
    def train_adaptive_model(self, X, y, retrain_threshold=0.7):
        """Train ensemble model with adaptive retraining"""
        if len(X) < 100:  # Need sufficient data
            return False
            
        # Time series cross-validation for robust training
        tscv = TimeSeriesSplit(n_splits=5)
        scores = []
        
        # Scale features for neural network
        X_scaled = self.scaler.fit_transform(X)
        
        for train_idx, val_idx in tscv.split(X_scaled):
            X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            # Train ensemble
            self.ensemble.fit(X_train, y_train)
            
            # Validate
            y_pred = self.ensemble.predict(X_val)
            score = r2_score(y_val, y_pred)
            scores.append(score)
        
        # Calculate model confidence
        self.model_confidence = np.mean(scores)
        
        # Final training on all data
        self.ensemble.fit(X_scaled, y)
        
        # Store feature importance
        if hasattr(self.ensemble.named_estimators_['rf'], 'feature_importances_'):
            self.feature_importance = dict(zip(
                X.columns, 
                self.ensemble.named_estimators_['rf'].feature_importances_
            ))
        
        return True
    
    def generate_signals(self, df, symbols):
        """Generate high-conviction trading signals"""
        signals = {}
        
        if df.empty:
            return signals
        
        for symbol in symbols:
            try:
                # Extract symbol data based on data structure
                symbol_data = None
                
                # Method 1: Try MultiIndex with symbol column
                if 'symbol' in df.columns:
                    symbol_mask = df['symbol'] == symbol
                    symbol_data = df[symbol_mask].copy()
                
                # Method 2: Try MultiIndex with levels
                elif hasattr(df.index, 'levels') and len(df.index.levels) > 1:
                    try:
                        symbol_data = df.xs(symbol, level=1, axis=0)
                    except:
                        continue
                
                # Method 3: Try to find symbol in any way
                if symbol_data is None or symbol_data.empty:
                    # Look for the symbol in the data somehow
                    symbol_found = False
                    for key in df.index:
                        if isinstance(key, tuple) and symbol in str(key):
                            symbol_found = True
                            break
                        elif symbol in str(key):
                            symbol_found = True
                            break
                    
                    if not symbol_found:
                        continue
                    
                    # Try to filter the data for this symbol
                    try:
                        if hasattr(df.index, 'get_level_values'):
                            # MultiIndex case
                            mask = df.index.get_level_values(1) == symbol
                            symbol_data = df[mask].copy()
                        else:
                            # Look in columns or other ways
                            continue
                    except:
                        continue
                
                if symbol_data is None or symbol_data.empty or len(symbol_data) < 60:
                    continue
                
                # Prepare ML data
                X, y, feature_cols = self.prepare_ml_data(symbol_data)
                if len(X) == 0:
                    continue
                
                # Train or retrain model
                if not self.train_adaptive_model(X, y):
                    continue
                
                # Generate prediction for latest data
                latest_features = X.iloc[-1:].values
                latest_scaled = self.scaler.transform(latest_features)
                
                predicted_return = self.ensemble.predict(latest_scaled)[0]
                
                # High-conviction signal generation
                confidence_multiplier = max(self.model_confidence, 0.1)
                signal_strength = predicted_return * confidence_multiplier
                
                # Only trade high-conviction signals
                if abs(signal_strength) > 0.02:  # 2% threshold
                    # Position sizing based on conviction and volatility
                    try:
                        if 'volatility_20d' in symbol_data.columns:
                            volatility = symbol_data['volatility_20d'].iloc[-1]
                        else:
                            # Calculate basic volatility
                            returns = symbol_data['Close'].pct_change()
                            volatility = returns.rolling(20).std().iloc[-1]
                        
                        volatility_adj = min(volatility, 0.05) if not pd.isna(volatility) else 0.02
                    except:
                        volatility_adj = 0.02  # Default volatility
                    
                    position_size = (abs(signal_strength) / volatility_adj) * self.risk_multiplier
                    position_size = min(position_size, 0.3)  # Max 30% per position
                    
                    signals[symbol] = {
                        'direction': 1 if signal_strength > 0 else -1,
                        'conviction': abs(signal_strength),
                        'position_size': position_size,
                        'predicted_return': predicted_return,
                        'confidence': self.model_confidence
                    }
                    
                    print(f"Generated signal for {symbol}: {predicted_return:.3f} return, {position_size:.2f} size")
                
            except Exception as e:
                print(f"Error generating signal for {symbol}: {e}")
                continue
        
        return signals
    
    def execute_trades(self, signals, current_prices):
        """Execute high-conviction trades with dynamic position sizing"""
        total_trades = 0
        
        for symbol, signal in signals.items():
            if symbol not in current_prices:
                continue
                
            current_price = current_prices[symbol]
            direction = signal['direction']
            position_size = signal['position_size']
            
            # Calculate position value
            position_value = self.capital * position_size
            shares = int(position_value / current_price)
            
            if shares == 0:
                continue
            
            # Execute trade
            if symbol in self.positions:
                # Close existing position first
                existing_shares = self.positions[symbol]['shares']
                existing_price = self.positions[symbol]['entry_price']
                
                # Calculate P&L
                pnl = existing_shares * (current_price - existing_price)
                self.capital += pnl
                
                # Log trade
                self.trade_log.append({
                    'symbol': symbol,
                    'action': 'CLOSE',
                    'shares': existing_shares,
                    'price': current_price,
                    'pnl': pnl,
                    'capital': self.capital
                })
            
            # Open new position
            actual_investment = shares * current_price
            self.positions[symbol] = {
                'shares': shares * direction,  # Negative for short
                'entry_price': current_price,
                'investment': actual_investment,
                'signal_data': signal
            }
            
            self.capital -= actual_investment
            total_trades += 1
            
            # Log new trade
            self.trade_log.append({
                'symbol': symbol,
                'action': 'OPEN',
                'shares': shares * direction,
                'price': current_price,
                'investment': actual_investment,
                'conviction': signal['conviction'],
                'predicted_return': signal['predicted_return']
            })
        
        return total_trades
    
    def calculate_portfolio_value(self, current_prices):
        """Calculate current portfolio value"""
        portfolio_value = self.capital
        
        for symbol, position in self.positions.items():
            if symbol in current_prices:
                current_price = current_prices[symbol]
                position_value = position['shares'] * current_price
                portfolio_value += position_value
        
        return portfolio_value
    
    def get_performance_metrics(self):
        """Calculate comprehensive performance metrics"""
        if not self.portfolio_history:
            return {}
        
        values = [h['total_value'] for h in self.portfolio_history]
        returns = pd.Series(values).pct_change().dropna()
        
        total_return = (values[-1] - self.initial_capital) / self.initial_capital
        sharpe_ratio = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0
        max_drawdown = (pd.Series(values).cummax() - pd.Series(values)).max() / pd.Series(values).cummax().max()
        
        win_trades = [t for t in self.trade_log if t.get('pnl', 0) > 0]
        win_rate = len(win_trades) / len([t for t in self.trade_log if 'pnl' in t]) if self.trade_log else 0
        
        return {
            'total_return': total_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'total_trades': len(self.trade_log),
            'final_capital': values[-1] if values else self.initial_capital
        }