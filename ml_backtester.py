"""
Advanced ML Trading Strategy - Comprehensive Backtesting Engine
High-performance backtesting with realistic execution and risk management
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class AdvancedBacktester:
    def __init__(self, initial_capital=100000, commission=0.001, slippage=0.0005):
        self.initial_capital = initial_capital
        self.commission = commission  # 0.1% commission
        self.slippage = slippage      # 0.05% slippage
        
        # Backtesting results storage
        self.results = {
            'portfolio_values': [],
            'trades': [],
            'positions': [],
            'daily_returns': [],
            'metrics': {}
        }
        
    def run_comprehensive_backtest(self, strategy, data, symbols, 
                                 start_date=None, end_date=None, 
                                 rebalance_freq='daily'):
        """
        Run comprehensive backtest with realistic execution costs
        """
        print("Starting comprehensive backtest...")
        
        # Handle data structure and get dates
        try:
            # The data has MultiIndex on columns, not index - need to get actual dates
            if hasattr(data.index, 'get_level_values'):
                # If MultiIndex on index, get level 0
                dates = data.index.get_level_values(0).unique()
            else:
                # Regular DatetimeIndex
                dates = data.index.unique()
            
            # Filter out any non-datetime entries
            dates = pd.to_datetime(dates, errors='coerce').dropna().sort_values()
            
        except Exception as e:
            print(f"Error getting dates: {e}")
            # Fallback - try to get dates from the actual data index
            try:
                dates = pd.to_datetime(data.index).unique()
                dates = dates[~pd.isna(dates)]
            except:
                print("Could not extract valid dates from data")
                return {'portfolio_values': [self.initial_capital], 'trades': [], 'positions': [], 'daily_returns': [0]}
        
        if len(dates) == 0:
            print("No valid dates found in data")
            return {'portfolio_values': [self.initial_capital], 'trades': [], 'positions': [], 'daily_returns': [0]}
        
        # Filter dates if specified
        if start_date:
            dates = dates[dates >= pd.to_datetime(start_date)]
        if end_date:
            dates = dates[dates <= pd.to_datetime(end_date)]
        
        if len(dates) < 10:
            print("Insufficient date range for backtesting")
            return {'portfolio_values': [self.initial_capital], 'trades': [], 'positions': [], 'daily_returns': [0]}
        
        print(f"Backtesting on {len(dates)} dates from {dates[0].date()} to {dates[-1].date()}")
        
        # Initialize tracking variables
        portfolio_values = [self.initial_capital]
        daily_returns = [0]
        trades_executed = []
        positions_history = []
        
        # Backtest loop - sample every 5th date for speed
        sample_dates = dates[::5]  # Every 5th date
        
        for i, current_date in enumerate(sample_dates[10:]):  # Start after 10 samples
            try:
                # Get current market data up to this date
                current_data = self._get_data_up_to_date(data, current_date, symbols)
                
                if not current_data or len(current_data) == 0:
                    print(f"No data available for {current_date}")
                    continue
                
                # Get current prices
                current_prices = self._extract_current_prices(current_data, symbols)
                
                if not current_prices:
                    print(f"No prices extracted for {current_date}")
                    continue
                
                print(f"Processing {current_date.date()}: {len(current_prices)} prices available")
                
                # Generate signals using the strategy
                signals = strategy.generate_signals(current_data, symbols)
                print(f"Generated {len(signals)} signals for {current_date.date()}")
                
                # Execute trades with realistic costs
                if signals:
                    trades_count = self.execute_backtest_trades(
                        strategy, signals, current_prices, current_date
                    )
                    if trades_count > 0:
                        trades_executed.extend(strategy.trade_log[-trades_count:])
                        print(f"Date {current_date.date()}: Executed {trades_count} trades")
                else:
                    print(f"No signals generated for {current_date.date()}")
                
                # Calculate portfolio value
                portfolio_value = strategy.calculate_portfolio_value(current_prices)
                portfolio_values.append(portfolio_value)
                
                # Calculate daily return
                if len(portfolio_values) > 1:
                    daily_return = (portfolio_value - portfolio_values[-2]) / portfolio_values[-2]
                    daily_returns.append(daily_return)
                
                # Store position snapshot
                positions_snapshot = {
                    'date': current_date,
                    'cash': strategy.capital,
                    'positions': dict(strategy.positions),
                    'total_value': portfolio_value
                }
                positions_history.append(positions_snapshot)
                
                # Progress update
                if i % 5 == 0:  # More frequent updates
                    progress = (i / len(sample_dates[10:])) * 100
                    returns = (portfolio_value - self.initial_capital) / self.initial_capital
                    print(f"Progress: {progress:.1f}% - Portfolio: ${portfolio_value:,.0f} ({returns:.1%}) - Positions: {len(strategy.positions)}")
                    
            except Exception as e:
                print(f"Error on {current_date}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        # Store results
        self.results = {
            'portfolio_values': portfolio_values,
            'daily_returns': daily_returns,
            'trades': trades_executed,
            'positions': positions_history,
            'dates': sample_dates[10:len(portfolio_values)+9] if len(sample_dates) > 10 else sample_dates
        }
        
        # Calculate comprehensive metrics
        self.results['metrics'] = self.calculate_comprehensive_metrics()
        
        print(f"Backtest completed! Final portfolio value: ${portfolio_values[-1]:,.0f}")
        return self.results
    
    def _get_data_up_to_date(self, data, current_date, symbols):
        """Get data up to current date"""
        try:
            if hasattr(data.index, 'levels') and len(data.index.levels) > 1:
                # MultiIndex case
                mask = data.index.get_level_values(0) <= current_date
                return data[mask]
            elif 'symbol' in data.columns:
                # Symbol column case
                mask = data.index <= current_date
                return data[mask]
            else:
                # Regular index
                mask = data.index <= current_date
                return data[mask]
        except Exception as e:
            print(f"Error filtering data to date {current_date}: {e}")
            return data
    
    def _extract_current_prices(self, data, symbols):
        """Extract current prices from data"""
        current_prices = {}
        
        try:
            # The data structure is complex with MultiIndex columns
            # Data columns look like: ('AAPL', 'Close'), ('MSFT', 'Close'), etc.
            
            for symbol in symbols:
                try:
                    # Try to access the Close price for this symbol
                    if (symbol, 'Close') in data.columns:
                        symbol_close_data = data[(symbol, 'Close')]
                        if not symbol_close_data.empty and not pd.isna(symbol_close_data.iloc[-1]):
                            current_prices[symbol] = float(symbol_close_data.iloc[-1])
                    elif f'{symbol}_Close' in data.columns:
                        symbol_close_data = data[f'{symbol}_Close']
                        if not symbol_close_data.empty and not pd.isna(symbol_close_data.iloc[-1]):
                            current_prices[symbol] = float(symbol_close_data.iloc[-1])
                    else:
                        # Try to find the symbol in the data somehow
                        for col in data.columns:
                            if isinstance(col, tuple) and col[0] == symbol and col[1] == 'Close':
                                symbol_close_data = data[col]
                                if not symbol_close_data.empty and not pd.isna(symbol_close_data.iloc[-1]):
                                    current_prices[symbol] = float(symbol_close_data.iloc[-1])
                                break
                except Exception as e:
                    print(f"Error extracting price for {symbol}: {e}")
                    continue
        
        except Exception as e:
            print(f"Error extracting prices: {e}")
        
        print(f"Extracted prices for {len(current_prices)} symbols: {list(current_prices.keys())}")
        return current_prices
    
    def execute_backtest_trades(self, strategy, signals, current_prices, current_date):
        """Execute trades with realistic execution costs"""
        trades_before = len(strategy.trade_log)
        
        for symbol, signal in signals.items():
            if symbol not in current_prices:
                continue
                
            # Apply slippage based on direction
            execution_price = current_prices[symbol]
            if signal['direction'] > 0:  # Buy
                execution_price *= (1 + self.slippage)
            else:  # Sell
                execution_price *= (1 - self.slippage)
            
            # Calculate position size with commission consideration
            position_value = strategy.capital * signal['position_size']
            commission_cost = position_value * self.commission
            
            # Adjust for commission
            available_capital = position_value - commission_cost
            shares = int(available_capital / execution_price)
            
            if shares <= 0:
                continue
            
            # Execute the trade logic from strategy
            direction = signal['direction']
            
            # Close existing position if any
            if symbol in strategy.positions:
                existing_shares = strategy.positions[symbol]['shares']
                existing_price = strategy.positions[symbol]['entry_price']
                
                # Calculate P&L with commission
                pnl = existing_shares * (execution_price - existing_price)
                commission_close = abs(existing_shares * execution_price * self.commission)
                net_pnl = pnl - commission_close
                
                strategy.capital += net_pnl
                
                # Log close trade
                strategy.trade_log.append({
                    'date': current_date,
                    'symbol': symbol,
                    'action': 'CLOSE',
                    'shares': existing_shares,
                    'price': execution_price,
                    'pnl': net_pnl,
                    'commission': commission_close,
                    'capital': strategy.capital
                })
            
            # Open new position
            actual_investment = shares * execution_price
            commission_open = actual_investment * self.commission
            total_cost = actual_investment + commission_open
            
            strategy.positions[symbol] = {
                'shares': shares * direction,
                'entry_price': execution_price,
                'investment': actual_investment,
                'signal_data': signal,
                'entry_date': current_date
            }
            
            strategy.capital -= total_cost
            
            # Log open trade
            strategy.trade_log.append({
                'date': current_date,
                'symbol': symbol,
                'action': 'OPEN',
                'shares': shares * direction,
                'price': execution_price,
                'investment': actual_investment,
                'commission': commission_open,
                'conviction': signal['conviction'],
                'predicted_return': signal['predicted_return']
            })
        
        return len(strategy.trade_log) - trades_before
    
    def calculate_comprehensive_metrics(self):
        """Calculate comprehensive performance metrics"""
        if not self.results['portfolio_values']:
            return {}
        
        portfolio_values = np.array(self.results['portfolio_values'])
        daily_returns = np.array(self.results['daily_returns'][1:])  # Skip first zero
        
        # Basic metrics
        total_return = (portfolio_values[-1] - self.initial_capital) / self.initial_capital
        annualized_return = (portfolio_values[-1] / self.initial_capital) ** (252 / len(portfolio_values)) - 1
        
        # Risk metrics
        volatility = np.std(daily_returns) * np.sqrt(252)
        sharpe_ratio = (np.mean(daily_returns) * 252) / volatility if volatility > 0 else 0
        
        # Drawdown analysis
        peak = np.maximum.accumulate(portfolio_values)
        drawdown = (peak - portfolio_values) / peak
        max_drawdown = np.max(drawdown)
        
        # Advanced metrics
        sortino_ratio = self.calculate_sortino_ratio(daily_returns)
        calmar_ratio = annualized_return / max_drawdown if max_drawdown > 0 else 0
        
        # Trade analysis
        trade_metrics = self.analyze_trades()
        
        # Win rate and profit factor
        winning_trades = [t for t in self.results['trades'] if t.get('pnl', 0) > 0]
        losing_trades = [t for t in self.results['trades'] if t.get('pnl', 0) < 0]
        
        win_rate = len(winning_trades) / len([t for t in self.results['trades'] if 'pnl' in t]) if self.results['trades'] else 0
        
        total_wins = sum(t['pnl'] for t in winning_trades)
        total_losses = abs(sum(t['pnl'] for t in losing_trades))
        profit_factor = total_wins / total_losses if total_losses > 0 else float('inf')
        
        return {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'max_drawdown': max_drawdown,
            'calmar_ratio': calmar_ratio,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'total_trades': len(self.results['trades']),
            'avg_trade_return': np.mean([t.get('pnl', 0) for t in self.results['trades']]) if self.results['trades'] else 0,
            **trade_metrics
        }
    
    def calculate_sortino_ratio(self, returns):
        """Calculate Sortino ratio (downside deviation)"""
        downside_returns = returns[returns < 0]
        if len(downside_returns) == 0:
            return float('inf')
        
        downside_std = np.std(downside_returns) * np.sqrt(252)
        return (np.mean(returns) * 252) / downside_std if downside_std > 0 else 0
    
    def analyze_trades(self):
        """Analyze trade characteristics"""
        if not self.results['trades']:
            return {}
        
        trades_with_pnl = [t for t in self.results['trades'] if 'pnl' in t]
        if not trades_with_pnl:
            return {}
        
        returns = [t['pnl'] for t in trades_with_pnl]
        
        return {
            'avg_win': np.mean([r for r in returns if r > 0]) if any(r > 0 for r in returns) else 0,
            'avg_loss': np.mean([r for r in returns if r < 0]) if any(r < 0 for r in returns) else 0,
            'largest_win': max(returns) if returns else 0,
            'largest_loss': min(returns) if returns else 0,
            'win_loss_ratio': np.mean([r for r in returns if r > 0]) / abs(np.mean([r for r in returns if r < 0])) if any(r < 0 for r in returns) else float('inf')
        }
    
    def generate_performance_report(self, save_plots=True):
        """Generate comprehensive performance report with visualizations"""
        if not self.results.get('portfolio_values') or len(self.results['portfolio_values']) == 0:
            print("No portfolio data available for reporting")
            return {
                'total_return': 0.0,
                'annualized_return': 0.0,
                'volatility': 0.0,
                'sharpe_ratio': 0.0,
                'sortino_ratio': 0.0,
                'max_drawdown': 0.0,
                'calmar_ratio': 0.0,
                'win_rate': 0.0,
                'profit_factor': 0.0,
                'total_trades': 0
            }
        
        metrics = self.results['metrics']
        
        print("\n" + "="*60)
        print("COMPREHENSIVE BACKTESTING RESULTS")
        print("="*60)
        
        print(f"Initial Capital: ${self.initial_capital:,.0f}")
        print(f"Final Portfolio Value: ${self.results['portfolio_values'][-1]:,.0f}")
        print(f"Total Return: {metrics['total_return']:.2%}")
        print(f"Annualized Return: {metrics['annualized_return']:.2%}")
        print(f"Volatility: {metrics['volatility']:.2%}")
        print(f"Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
        print(f"Sortino Ratio: {metrics['sortino_ratio']:.2f}")
        print(f"Maximum Drawdown: {metrics['max_drawdown']:.2%}")
        print(f"Calmar Ratio: {metrics['calmar_ratio']:.2f}")
        print(f"Win Rate: {metrics['win_rate']:.2%}")
        print(f"Profit Factor: {metrics['profit_factor']:.2f}")
        print(f"Total Trades: {metrics['total_trades']}")
        
        if save_plots and len(self.results['portfolio_values']) > 1:
            self.create_performance_plots()
        
        return metrics
    
    def create_performance_plots(self):
        """Create comprehensive performance visualization"""
        try:
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            fig.suptitle('ML Trading Strategy Performance Analysis', fontsize=16, fontweight='bold')
            
            # Portfolio value over time
            axes[0, 0].plot(self.results['portfolio_values'], linewidth=2, color='navy')
            axes[0, 0].axhline(y=self.initial_capital, color='red', linestyle='--', alpha=0.7)
            axes[0, 0].set_title('Portfolio Value Over Time')
            axes[0, 0].set_ylabel('Portfolio Value ($)')
            axes[0, 0].grid(True, alpha=0.3)
            
            # Daily returns distribution
            daily_returns = self.results['daily_returns'][1:]
            axes[0, 1].hist(daily_returns, bins=50, alpha=0.7, color='green', edgecolor='black')
            axes[0, 1].axvline(x=np.mean(daily_returns), color='red', linestyle='--', label=f'Mean: {np.mean(daily_returns):.4f}')
            axes[0, 1].set_title('Daily Returns Distribution')
            axes[0, 1].set_xlabel('Daily Return')
            axes[0, 1].set_ylabel('Frequency')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
            
            # Drawdown chart
            portfolio_values = np.array(self.results['portfolio_values'])
            peak = np.maximum.accumulate(portfolio_values)
            drawdown = (peak - portfolio_values) / peak * 100
            axes[0, 2].fill_between(range(len(drawdown)), drawdown, 0, alpha=0.7, color='red')
            axes[0, 2].set_title('Drawdown Analysis')
            axes[0, 2].set_ylabel('Drawdown (%)')
            axes[0, 2].grid(True, alpha=0.3)
            
            # Rolling Sharpe ratio
            returns_series = pd.Series(daily_returns)
            rolling_sharpe = returns_series.rolling(60).mean() / returns_series.rolling(60).std() * np.sqrt(252)
            axes[1, 0].plot(rolling_sharpe, linewidth=2, color='purple')
            axes[1, 0].axhline(y=1, color='red', linestyle='--', alpha=0.7, label='Sharpe = 1')
            axes[1, 0].set_title('Rolling 60-Day Sharpe Ratio')
            axes[1, 0].set_ylabel('Sharpe Ratio')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
            
            # Trade P&L distribution
            trade_pnl = [t.get('pnl', 0) for t in self.results['trades'] if 'pnl' in t]
            if trade_pnl:
                axes[1, 1].hist(trade_pnl, bins=30, alpha=0.7, color='orange', edgecolor='black')
                axes[1, 1].axvline(x=0, color='black', linestyle='-', alpha=0.8)
                axes[1, 1].axvline(x=np.mean(trade_pnl), color='red', linestyle='--', label=f'Mean: ${np.mean(trade_pnl):.0f}')
                axes[1, 1].set_title('Trade P&L Distribution')
                axes[1, 1].set_xlabel('P&L per Trade ($)')
                axes[1, 1].set_ylabel('Frequency')
                axes[1, 1].legend()
                axes[1, 1].grid(True, alpha=0.3)
            
            # Monthly returns heatmap
            if len(self.results['daily_returns']) > 60:
                monthly_returns = self.calculate_monthly_returns()
                if not monthly_returns.empty:
                    sns.heatmap(monthly_returns, annot=True, fmt='.1%', cmap='RdYlGn', 
                               center=0, ax=axes[1, 2], cbar_kws={'label': 'Monthly Return'})
                    axes[1, 2].set_title('Monthly Returns Heatmap')
            
            plt.tight_layout()
            plt.savefig('ml_trading_performance.png', dpi=300, bbox_inches='tight')
            plt.show()
        except Exception as e:
            print(f"Error creating plots: {e}")
    
    def calculate_monthly_returns(self):
        """Calculate monthly returns for heatmap"""
        try:
            dates = pd.to_datetime(self.results['dates'])
            returns = pd.Series(self.results['daily_returns'][1:], index=dates[:len(self.results['daily_returns'])-1])
            monthly_returns = returns.resample('M').apply(lambda x: (1 + x).prod() - 1)
            
            # Reshape for heatmap
            monthly_returns.index = pd.to_datetime(monthly_returns.index)
            monthly_table = monthly_returns.groupby([monthly_returns.index.year, monthly_returns.index.month]).first().unstack()
            monthly_table.columns = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
            
            return monthly_table.fillna(0)
        except:
            return pd.DataFrame()
    
    def run_monte_carlo_simulation(self, strategy, num_simulations=1000):
        """Run Monte Carlo simulation for strategy robustness testing"""
        print(f"Running {num_simulations} Monte Carlo simulations...")
        
        # Check if we have daily returns data
        if not self.results.get('daily_returns') or len(self.results['daily_returns']) <= 1:
            print("No daily returns data available for Monte Carlo simulation")
            return {
                'mean_return': 0.0,
                'std_return': 0.0,
                'var_95': 0.0,
                'var_99': 0.0,
                'probability_positive': 0.0,
                'probability_outperform_10pct': 0.0
            }
        
        daily_returns = self.results['daily_returns'][1:]  # Skip first zero
        
        if len(daily_returns) == 0:
            print("No valid daily returns for simulation")
            return {
                'mean_return': 0.0,
                'std_return': 0.0,
                'var_95': 0.0,
                'var_99': 0.0,
                'probability_positive': 0.0,
                'probability_outperform_10pct': 0.0
            }
        
        simulation_results = []
        
        for i in range(num_simulations):
            # Randomly sample from historical returns
            simulated_returns = np.random.choice(
                daily_returns, 
                size=len(daily_returns), 
                replace=True
            )
            
            # Calculate simulated portfolio value
            simulated_values = [self.initial_capital]
            for ret in simulated_returns:
                simulated_values.append(simulated_values[-1] * (1 + ret))
            
            final_value = simulated_values[-1]
            total_return = (final_value - self.initial_capital) / self.initial_capital
            simulation_results.append(total_return)
            
            if i % 100 == 0:
                print(f"Simulation progress: {i/num_simulations*100:.1f}%")
        
        # Analysis of simulation results
        simulation_stats = {
            'mean_return': np.mean(simulation_results),
            'std_return': np.std(simulation_results),
            'var_95': np.percentile(simulation_results, 5),  # 95% VaR
            'var_99': np.percentile(simulation_results, 1),  # 99% VaR
            'probability_positive': np.mean(np.array(simulation_results) > 0),
            'probability_outperform_10pct': np.mean(np.array(simulation_results) > 0.1)
        }
        
        print("\nMonte Carlo Simulation Results:")
        print(f"Mean Return: {simulation_stats['mean_return']:.2%}")
        print(f"Standard Deviation: {simulation_stats['std_return']:.2%}")
        print(f"95% VaR: {simulation_stats['var_95']:.2%}")
        print(f"99% VaR: {simulation_stats['var_99']:.2%}")
        print(f"Probability of Positive Return: {simulation_stats['probability_positive']:.2%}")
        print(f"Probability of >10% Return: {simulation_stats['probability_outperform_10pct']:.2%}")
        
        return simulation_stats