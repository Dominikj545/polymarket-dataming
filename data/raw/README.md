# Data Directory

Place your Polymarket CSV files in this directory.

## File Naming Conventions

The data loader will automatically detect files based on patterns:

### 5-Minute Bar Data
- Pattern: `*_bars_*.csv` or `*bar*.csv`
- Example: `bitcoin_bars_yes_2024.csv`, `bitcoin_bars_no_2024.csv`

**Important**: Files should indicate whether they contain YES or NO token data in the filename (e.g., `_yes_` or `_no_`).

### Trade Data
- Pattern: `*_trades_*.csv` or `*trade*.csv`
- Example: `bitcoin_trades_2024_01.csv`, `bitcoin_trades_jan.csv`

### User/Wallet Data
- Pattern: `*_users_*.csv` or `*user*.csv` or `*wallet*.csv`
- Example: `bitcoin_users_stats.csv`, `wallet_analytics.csv`

## Expected Columns

### Bar Data Files
```
bar_start_utc, bar_end_utc, token_id, trade_open, trade_high,
trade_low, trade_close, logit_open, logit_close, logit_ret,
rv_logit, vol_shares, vol_notional, num_trades, ofi, illiquidity,
unique_traders
```

### Trade Data Files
```
timestamp_utc, timestamp_unix, block_number, tx_hash, log_index,
token_id, price, size_shares, taker_side, maker_addr, taker_addr,
fee_paid, order_hash, maker_amount, taker_amount, contract_address,
source_file, source_date, market_id, outcome
```

### User Data Files
```
wallet_addr, total_trades, trades_as_maker, trades_as_taker,
unique_markets, total_volume_shares, total_volume_notional,
avg_trade_size_shares, avg_trade_size_notional, total_buys,
total_sells, first_trade_time, last_trade_time, trading_period_days,
avg_time_between_trades_hours, realized_pnl, settlement_pnl,
total_pnl, win_count, loss_count, win_rate, avg_win, avg_loss,
profit_factor, sharpe_estimate, most_traded_market, trades_in_most_traded,
market_concentration
```

## Example Directory Structure

```
data/raw/
├── bitcoin_bars_yes_2024.csv
├── bitcoin_bars_no_2024.csv
├── bitcoin_trades_2024_01.csv
├── bitcoin_trades_2024_02.csv
└── bitcoin_users_stats.csv
```

## Tips

1. **Consistent naming**: Use consistent prefixes for related markets (e.g., `bitcoin_`, `eth_`)
2. **Date ranges**: Include date information in filenames for organization
3. **Yes/No pairing**: Ensure you have both YES and NO files for each market/time period
4. **CSV format**: Ensure files are properly formatted CSV with headers

## Loading Custom Files

If your files don't match the default patterns, you can specify custom patterns:

```python
from src.data_loader import PolymarketDataLoader

loader = PolymarketDataLoader("data/raw")

# Custom patterns
bar_data = loader.load_bar_data(pattern="my_custom_bars*.csv")
trade_data = loader.load_trade_data(pattern="my_trades*.csv")
user_data = loader.load_user_data(pattern="my_users*.csv")
```
