"""
Advanced ML Trading Strategy - Live Trading Engine
Real-time execution with risk management and performance monitoring
"""

import time
import json
import logging
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from threading import Thread, Event
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import warnings
warnings.filterwarnings('ignore')

class LiveTradingEngine:
    def __init__(self, strategy, data_handler, initial_capital=100000, 
                 max_positions=10, max_daily_loss=0.05, trading_hours=(9, 16)):
        self.strategy = strategy
        self.data_handler = data_handler
        self.initial_capital = initial_capital
        self.max_positions = max_positions
        self.max_daily_loss = max_daily_loss  # 5% max daily loss
        self.trading_hours = trading_hours
        
        # Trading state
        self.is_trading = False
        self.trading_thread = None
        self.stop_event = Event()
        
        # Risk management
        self.daily_start_capital = initial_capital
        self.daily_pnl = 0
        self.max_position_size = 0.15  # 15% max per position
        
        # Performance monitoring
        self.performance_log = []
        self.trade_history = []
        self.error_log = []
        
        # Setup logging
        self.setup_logging()
        
    def setup_logging(self):
        """Setup comprehensive logging system"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(f'trading_log_{datetime.now().strftime("%Y%m%d")}.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def start_live_trading(self, symbols, update_interval=300):
        """Start live trading with specified update interval (seconds)"""
        if self.is_trading:
            self.logger.warning("Trading already active!")
            return
        
        self.is_trading = True
        self.stop_event.clear()
        self.daily_start_capital = self.strategy.capital
        
        self.logger.info(f"Starting live trading with {len(symbols)} symbols")
        self.logger.info(f"Initial capital: ${self.strategy.capital:,.0f}")
        
        # Start trading thread
        self.trading_thread = Thread(
            target=self._trading_loop,
            args=(symbols, update_interval),
            daemon=True
        )
        self.trading_thread.start()
        
        # Start monitoring thread
        monitor_thread = Thread(target=self._monitoring_loop, daemon=True)
        monitor_thread.start()
        
        return True
    
    def stop_live_trading(self):
        """Safely stop live trading"""
        self.logger.info("Stopping live trading...")
        self.is_trading = False
        self.stop_event.set()
        
        if self.trading_thread:
            self.trading_thread.join(timeout=10)
        
        # Close all positions
        self._emergency_close_all_positions()
        self.logger.info("Live trading stopped successfully")
    
    def _trading_loop(self, symbols, update_interval):
        """Main trading loop"""
        last_trade_time = None
        
        while self.is_trading and not self.stop_event.is_set():
            try:
                current_time = datetime.now()
                
                # Check trading hours
                if not self._is_market_hours(current_time):
                    self.logger.info("Outside trading hours, waiting...")
                    time.sleep(300)  # Check every 5 minutes
                    continue
                
                # Check daily loss limit
                if self._check_daily_loss_limit():
                    self.logger.critical("Daily loss limit reached, stopping trading")
                    self.stop_live_trading()
                    break
                
                # Get current market data
                market_data = self._get_current_market_data(symbols)
                if market_data is None:
                    time.sleep(60)  # Wait 1 minute and retry
                    continue
                
                # Generate trading signals
                signals = self.strategy.generate_signals(
                    market_data['features'], 
                    symbols
                )
                
                # Apply risk management filters
                filtered_signals = self._apply_risk_filters(signals, market_data['prices'])
                
                # Execute trades
                if filtered_signals:
                    trades_executed = self.strategy.execute_trades(
                        filtered_signals, 
                        market_data['prices']
                    )
                    
                    if trades_executed > 0:
                        self.logger.info(f"Executed {trades_executed} trades")
                        last_trade_time = current_time
                        self._log_trade_execution(filtered_signals, market_data['prices'])
                
                # Update performance tracking
                self._update_performance_tracking(market_data['prices'])
                
                # Log current status
                portfolio_value = self.strategy.calculate_portfolio_value(market_data['prices'])
                self.logger.info(f"Portfolio value: ${portfolio_value:,.0f} | "
                               f"Positions: {len(self.strategy.positions)} | "
                               f"Cash: ${self.strategy.capital:,.0f}")
                
                # Wait for next iteration
                time.sleep(update_interval)
                
            except Exception as e:
                self.logger.error(f"Error in trading loop: {e}")
                self.error_log.append({
                    'timestamp': datetime.now(),
                    'error': str(e),
                    'type': 'trading_loop'
                })
                time.sleep(60)  # Wait before retrying
    
    def _get_current_market_data(self, symbols):
        """Get current market data for decision making"""
        try:
            # Get real-time prices
            current_prices = self.data_handler.get_real_time_data(symbols)
            
            if not current_prices:
                self.logger.warning("No real-time price data available")
                return None
            
            # Get recent historical data for features
            historical_data = self.data_handler.batch_download_data(symbols, period="3mo")
            
            if historical_data.empty:
                self.logger.warning("No historical data available")
                return None
            
            # Enhance with features
            enhanced_data = self.data_handler.enhanced_feature_engineering(historical_data)
            
            return {
                'timestamp': datetime.now(),
                'prices': current_prices,
                'features': enhanced_data,
                'symbols': symbols
            }
            
        except Exception as e:
            self.logger.error(f"Error getting market data: {e}")
            return None
    
    def _apply_risk_filters(self, signals, current_prices):
        """Apply comprehensive risk management filters"""
        if not signals:
            return {}
        
        filtered_signals = {}
        
        for symbol, signal in signals.items():
            # Position count limit
            if len(self.strategy.positions) >= self.max_positions and symbol not in self.strategy.positions:
                self.logger.info(f"Skipping {symbol} - max positions reached")
                continue
            
            # Position size limit
            if signal['position_size'] > self.max_position_size:
                signal['position_size'] = self.max_position_size
                self.logger.info(f"Reduced position size for {symbol} to {self.max_position_size}")
            
            # Price validation
            if symbol not in current_prices:
                self.logger.warning(f"No price data for {symbol}")
                continue
            
            current_price = current_prices[symbol]
            if current_price <= 0:
                self.logger.warning(f"Invalid price for {symbol}: {current_price}")
                continue
            
            # Volatility check
            if self._is_excessive_volatility(symbol, current_price):
                self.logger.info(f"Skipping {symbol} - excessive volatility detected")
                continue
            
            # Conviction threshold
            if signal['conviction'] < 0.03:  # 3% minimum conviction
                self.logger.info(f"Skipping {symbol} - low conviction: {signal['conviction']}")
                continue
            
            # Correlation check (avoid too many correlated positions)
            if self._check_correlation_risk(symbol):
                self.logger.info(f"Skipping {symbol} - correlation risk")
                continue
            
            filtered_signals[symbol] = signal
        
        return filtered_signals
    
    def _is_excessive_volatility(self, symbol, current_price):
        """Check if stock has excessive volatility"""
        try:
            # Get recent price data
            ticker_data = self.data_handler.batch_download_data([symbol], period="1mo")
            if ticker_data.empty:
                return False
            
            symbol_data = ticker_data.xs(symbol, level=1, axis=1)
            recent_volatility = symbol_data['Close'].pct_change().rolling(5).std().iloc[-1]
            
            # Flag if daily volatility > 8%
            return recent_volatility > 0.08
            
        except:
            return False
    
    def _check_correlation_risk(self, symbol):
        """Check if adding this position increases correlation risk"""
        if len(self.strategy.positions) < 3:
            return False
        
        # Simple sector-based correlation check
        # In practice, you would use more sophisticated correlation analysis
        current_symbols = list(self.strategy.positions.keys())
        
        # Basic check: limit to 3 positions in similar sectors
        # This is a simplified version - implement sector classification as needed
        tech_symbols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'NVDA', 'AMD']
        
        if symbol in tech_symbols:
            tech_positions = sum(1 for s in current_symbols if s in tech_symbols)
            return tech_positions >= 3
        
        return False
    
    def _check_daily_loss_limit(self):
        """Check if daily loss limit has been reached"""
        current_portfolio_value = self.strategy.calculate_portfolio_value(
            self.data_handler.get_real_time_data(list(self.strategy.positions.keys()))
        )
        
        daily_loss = (self.daily_start_capital - current_portfolio_value) / self.daily_start_capital
        self.daily_pnl = current_portfolio_value - self.daily_start_capital
        
        if daily_loss > self.max_daily_loss:
            self.logger.critical(f"Daily loss limit reached: {daily_loss:.2%}")
            return True
        
        return False
    
    def _is_market_hours(self, current_time):
        """Check if current time is within trading hours"""
        current_hour = current_time.hour
        
        # Check if weekend
        if current_time.weekday() >= 5:  # Saturday = 5, Sunday = 6
            return False
        
        # Check trading hours (9 AM to 4 PM ET by default)
        return self.trading_hours[0] <= current_hour < self.trading_hours[1]
    
    def _emergency_close_all_positions(self):
        """Emergency close all positions"""
        if not self.strategy.positions:
            return
        
        self.logger.info("Emergency closing all positions")
        
        symbols = list(self.strategy.positions.keys())
        current_prices = self.data_handler.get_real_time_data(symbols)
        
        for symbol in symbols:
            if symbol in current_prices:
                try:
                    position = self.strategy.positions[symbol]
                    shares = position['shares']
                    current_price = current_prices[symbol]
                    
                    # Calculate P&L
                    pnl = shares * (current_price - position['entry_price'])
                    self.strategy.capital += pnl
                    
                    # Log emergency close
                    self.strategy.trade_log.append({
                        'timestamp': datetime.now(),
                        'symbol': symbol,
                        'action': 'EMERGENCY_CLOSE',
                        'shares': shares,
                        'price': current_price,
                        'pnl': pnl
                    })
                    
                    # Remove position
                    del self.strategy.positions[symbol]
                    
                except Exception as e:
                    self.logger.error(f"Error closing position {symbol}: {e}")
    
    def _log_trade_execution(self, signals, prices):
        """Log trade execution details"""
        for symbol, signal in signals.items():
            self.trade_history.append({
                'timestamp': datetime.now(),
                'symbol': symbol,
                'signal': signal,
                'price': prices.get(symbol),
                'portfolio_value': self.strategy.calculate_portfolio_value(prices)
            })
    
    def _update_performance_tracking(self, current_prices):
        """Update performance tracking metrics"""
        portfolio_value = self.strategy.calculate_portfolio_value(current_prices)
        
        performance_snapshot = {
            'timestamp': datetime.now(),
            'portfolio_value': portfolio_value,
            'cash': self.strategy.capital,
            'positions_count': len(self.strategy.positions),
            'daily_pnl': self.daily_pnl,
            'total_return': (portfolio_value - self.initial_capital) / self.initial_capital
        }
        
        self.performance_log.append(performance_snapshot)
        
        # Keep only last 1000 entries to manage memory
        if len(self.performance_log) > 1000:
            self.performance_log = self.performance_log[-1000:]
    
    def _monitoring_loop(self):
        """Background monitoring and alerting loop"""
        while self.is_trading and not self.stop_event.is_set():
            try:
                # Performance monitoring
                if len(self.performance_log) > 10:
                    recent_performance = self.performance_log[-10:]
                    
                    # Check for significant portfolio changes
                    value_change = (recent_performance[-1]['portfolio_value'] - 
                                  recent_performance[0]['portfolio_value']) / recent_performance[0]['portfolio_value']
                    
                    if abs(value_change) > 0.02:  # 2% change alert
                        self.logger.warning(f"Significant portfolio change: {value_change:.2%}")
                
                # Risk monitoring
                self._monitor_position_risks()
                
                # System health check
                self._system_health_check()
                
                time.sleep(60)  # Check every minute
                
            except Exception as e:
                self.logger.error(f"Error in monitoring loop: {e}")
                time.sleep(60)
    
    def _monitor_position_risks(self):
        """Monitor individual position risks"""
        if not self.strategy.positions:
            return
        
        symbols = list(self.strategy.positions.keys())
        current_prices = self.data_handler.get_real_time_data(symbols)
        
        for symbol, position in self.strategy.positions.items():
            if symbol not in current_prices:
                continue
            
            current_price = current_prices[symbol]
            entry_price = position['entry_price']
            position_pnl = position['shares'] * (current_price - entry_price)
            position_return = position_pnl / abs(position['investment'])
            
            # Alert on large losses
            if position_return < -0.1:  # 10% loss
                self.logger.warning(f"Large loss in {symbol}: {position_return:.2%}")
            
            # Alert on large gains (consider taking profits)
            if position_return > 0.2:  # 20% gain
                self.logger.info(f"Large gain in {symbol}: {position_return:.2%}")
    
    def _system_health_check(self):
        """Check system health and connectivity"""
        try:
            # Test data connectivity
            test_symbols = ['AAPL']  # Simple connectivity test
            test_data = self.data_handler.get_real_time_data(test_symbols)
            
            if not test_data:
                self.logger.error("Data connectivity issue detected")
                return False
            
            # Check error rate
            recent_errors = [e for e in self.error_log 
                           if (datetime.now() - e['timestamp']).seconds < 3600]  # Last hour
            
            if len(recent_errors) > 10:  # More than 10 errors in an hour
                self.logger.warning(f"High error rate: {len(recent_errors)} errors in last hour")
            
            return True
            
        except Exception as e:
            self.logger.error(f"System health check failed: {e}")
            return False
    
    def get_live_performance_summary(self):
        """Get current live trading performance summary"""
        if not self.performance_log:
            return {"status": "No performance data available"}
        
        latest = self.performance_log[-1]
        
        # Calculate metrics
        total_return = latest['total_return']
        current_positions = len(self.strategy.positions)
        daily_pnl = latest['daily_pnl']
        
        # Recent performance trend
        if len(self.performance_log) >= 60:  # Last hour (assuming 1-minute updates)
            hour_ago_value = self.performance_log[-60]['portfolio_value']
            hourly_return = (latest['portfolio_value'] - hour_ago_value) / hour_ago_value
        else:
            hourly_return = 0
        
        return {
            "timestamp": latest['timestamp'],
            "portfolio_value": latest['portfolio_value'],
            "total_return": total_return,
            "daily_pnl": daily_pnl,
            "hourly_return": hourly_return,
            "positions_count": current_positions,
            "cash_balance": latest['cash'],
            "is_trading": self.is_trading,
            "status": "Active" if self.is_trading else "Stopped"
        }
    
    def save_trading_session(self, filename=None):
        """Save current trading session data"""
        if filename is None:
            filename = f"trading_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        session_data = {
            "session_info": {
                "start_time": datetime.now().isoformat(),
                "initial_capital": self.initial_capital,
                "strategy_params": {
                    "risk_multiplier": self.strategy.risk_multiplier,
                    "max_positions": self.max_positions,
                    "max_daily_loss": self.max_daily_loss
                }
            },
            "performance_log": [
                {**log, "timestamp": log["timestamp"].isoformat()} 
                for log in self.performance_log
            ],
            "trade_history": [
                {**trade, "timestamp": trade["timestamp"].isoformat()} 
                for trade in self.trade_history
            ],
            "current_positions": dict(self.strategy.positions),
            "strategy_trade_log": self.strategy.trade_log
        }
        
        try:
            with open(filename, 'w') as f:
                json.dump(session_data, f, indent=2, default=str)
            self.logger.info(f"Trading session saved to {filename}")
            return filename
        except Exception as e:
            self.logger.error(f"Error saving session: {e}")
            return None
    
    def send_performance_alert(self, email_config=None):
        """Send performance alert via email"""
        if not email_config:
            self.logger.info("No email configuration provided")
            return
        
        try:
            summary = self.get_live_performance_summary()
            
            subject = f"Trading Alert - Portfolio: ${summary['portfolio_value']:,.0f}"
            
            body = f"""
Trading Performance Alert
========================

Timestamp: {summary['timestamp']}
Portfolio Value: ${summary['portfolio_value']:,.0f}
Total Return: {summary['total_return']:.2%}
Daily P&L: ${summary['daily_pnl']:,.0f}
Hourly Return: {summary['hourly_return']:.2%}
Active Positions: {summary['positions_count']}
Cash Balance: ${summary['cash_balance']:,.0f}
Status: {summary['status']}

Recent Trades:
{self._format_recent_trades()}

Risk Metrics:
- Daily Loss Limit: {self.max_daily_loss:.1%}
- Max Positions: {self.max_positions}
- Current Utilization: {(summary['positions_count']/self.max_positions)*100:.1f}%

This is an automated alert from your ML Trading System.
            """
            
            msg = MIMEMultipart()
            msg['From'] = email_config['from_email']
            msg['To'] = email_config['to_email']
            msg['Subject'] = subject
            
            msg.attach(MIMEText(body, 'plain'))
            
            server = smtplib.SMTP(email_config['smtp_server'], email_config['smtp_port'])
            server.starttls()
            server.login(email_config['username'], email_config['password'])
            server.send_message(msg)
            server.quit()
            
            self.logger.info("Performance alert sent successfully")
            
        except Exception as e:
            self.logger.error(f"Error sending email alert: {e}")
    
    def _format_recent_trades(self, num_trades=5):
        """Format recent trades for reporting"""
        if not self.strategy.trade_log:
            return "No recent trades"
        
        recent_trades = self.strategy.trade_log[-num_trades:]
        formatted_trades = []
        
        for trade in recent_trades:
            if 'pnl' in trade:
                formatted_trades.append(
                    f"- {trade['symbol']}: {trade['action']} {trade['shares']} @ ${trade['price']:.2f} "
                    f"P&L: ${trade['pnl']:,.0f}"
                )
            else:
                formatted_trades.append(
                    f"- {trade['symbol']}: {trade['action']} {trade['shares']} @ ${trade['price']:.2f}"
                )
        
        return "\n".join(formatted_trades)
    
    def run_paper_trading(self, symbols, duration_hours=1):
        """Run paper trading for testing without real money"""
        self.logger.info(f"Starting paper trading for {duration_hours} hour(s)")
        
        start_time = datetime.now()
        end_time = start_time + timedelta(hours=duration_hours)
        
        paper_results = {
            'trades': [],
            'portfolio_values': [],
            'signals_generated': 0,
            'trades_executed': 0
        }
        
        while datetime.now() < end_time:
            try:
                # Get market data
                market_data = self._get_current_market_data(symbols)
                if market_data is None:
                    time.sleep(30)
                    continue
                
                # Generate signals
                signals = self.strategy.generate_signals(
                    market_data['features'], 
                    symbols
                )
                
                paper_results['signals_generated'] += len(signals)
                
                # Simulate trade execution
                if signals:
                    filtered_signals = self._apply_risk_filters(signals, market_data['prices'])
                    
                    for symbol, signal in filtered_signals.items():
                        paper_trade = {
                            'timestamp': datetime.now(),
                            'symbol': symbol,
                            'direction': signal['direction'],
                            'conviction': signal['conviction'],
                            'position_size': signal['position_size'],
                            'price': market_data['prices'][symbol],
                            'predicted_return': signal['predicted_return']
                        }
                        paper_results['trades'].append(paper_trade)
                        paper_results['trades_executed'] += 1
                
                # Track portfolio value
                portfolio_value = self.strategy.calculate_portfolio_value(market_data['prices'])
                paper_results['portfolio_values'].append({
                    'timestamp': datetime.now(),
                    'value': portfolio_value
                })
                
                time.sleep(60)  # Update every minute for paper trading
                
            except Exception as e:
                self.logger.error(f"Error in paper trading: {e}")
                time.sleep(30)
        
        # Generate paper trading report
        self.logger.info("Paper trading completed")
        self.logger.info(f"Signals generated: {paper_results['signals_generated']}")
        self.logger.info(f"Trades executed: {paper_results['trades_executed']}")
        
        if paper_results['portfolio_values']:
            initial_value = paper_results['portfolio_values'][0]['value']
            final_value = paper_results['portfolio_values'][-1]['value']
            paper_return = (final_value - initial_value) / initial_value
            self.logger.info(f"Paper trading return: {paper_return:.2%}")
        
        return paper_results