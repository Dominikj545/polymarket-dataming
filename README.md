# Polymarket ML Training

Machine learning pipeline for training predictive models on Polymarket trading data.

## Overview

This project provides a complete ML pipeline for analyzing and predicting Polymarket outcomes using:
- 5-minute bar data (OHLC, volume, order flow imbalance, volatility)
- Trade-level data
- User/wallet statistics

## Project Structure

```
polymarket-dataming/
├── src/
│   ├── data_loader.py          # Data loading utilities
│   ├── feature_engineering.py  # Feature creation
│   └── train.py                # Model training pipeline
├── data/
│   ├── raw/                    # Place your CSV files here
│   └── processed/              # Processed data outputs
├── models/                     # Trained models
├── notebooks/                  # Jupyter notebooks for analysis
├── config.yaml                 # Configuration file
└── requirements.txt            # Python dependencies
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd polymarket-dataming
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Data Format

Place your CSV files in the `data/raw/` directory with the following formats:

### 5-Minute Bar Data
Files: `*_bars_*.csv` (separate files for yes/no tokens)

Columns: `bar_start_utc`, `bar_end_utc`, `token_id`, `trade_open`, `trade_high`, `trade_low`, `trade_close`, `logit_open`, `logit_close`, `logit_ret`, `rv_logit`, `vol_shares`, `vol_notional`, `num_trades`, `ofi`, `illiquidity`, `unique_traders`

### Trade Data
Files: `*_trades_*.csv`

Columns: `timestamp_utc`, `timestamp_unix`, `block_number`, `tx_hash`, `log_index`, `token_id`, `price`, `size_shares`, `taker_side`, `maker_addr`, `taker_addr`, `fee_paid`, `order_hash`, `maker_amount`, `taker_amount`, `contract_address`, `source_file`, `source_date`, `market_id`, `outcome`

### User Data
Files: `*_users_*.csv`

Columns: `wallet_addr`, `total_trades`, `trades_as_maker`, `trades_as_taker`, `unique_markets`, `total_volume_shares`, `total_volume_notional`, `avg_trade_size_shares`, `avg_trade_size_notional`, `total_buys`, `total_sells`, `first_trade_time`, `last_trade_time`, `trading_period_days`, `avg_time_between_trades_hours`, `realized_pnl`, `settlement_pnl`, `total_pnl`, `win_count`, `loss_count`, `win_rate`, `avg_win`, `avg_loss`, `profit_factor`, `sharpe_estimate`, `most_traded_market`, `trades_in_most_traded`, `market_concentration`

## Usage

### Basic Training

Run the default training pipeline:

```bash
python src/train.py
```

This will:
1. Load all CSV files from `data/raw/`
2. Create features from bar, trade, and user data
3. Train multiple models (XGBoost, LightGBM, Random Forest)
4. Evaluate and save models to `models/`
5. Save results to JSON files

### Custom Training

```python
from src.train import PolymarketTrainer

# Initialize trainer
trainer = PolymarketTrainer(
    data_dir="data/raw",
    output_dir="models"
)

# Load and prepare data
X_train, X_test, y_train, y_test, features = trainer.load_and_prepare_data(
    merge_yes_no=True,        # Merge yes/no token data
    use_trade_features=True,  # Add trade aggregations
    use_user_features=True,   # Add user statistics
    target_horizon=1,         # Predict 1 bar ahead (5 minutes)
    target_type='direction'   # Binary classification (up/down)
)

# Train a specific model
trainer.train_model(
    X_train, y_train,
    model_type='xgboost',
    params={'n_estimators': 300, 'max_depth': 8}
)

# Evaluate
results = trainer.evaluate_model(X_test, y_test)

# Save model
trainer.save_model('my_model.joblib')
```

### Feature Engineering Only

```python
from src.data_loader import PolymarketDataLoader
from src.feature_engineering import FeatureEngineer

# Load data
loader = PolymarketDataLoader("data/raw")
bar_data, trade_data, user_data = loader.load_all_data()

# Create features
engineer = FeatureEngineer()
bar_features = engineer.create_bar_features(bar_data)

# Merge yes/no and create cross-token features
merged = loader.merge_bar_data_yes_no(bar_data)
merged_features = engineer.create_yes_no_features(merged)

# Save processed data
merged_features.to_csv("data/processed/features.csv", index=False)
```

## Features

The pipeline automatically creates 100+ features including:

### Price Features
- Moving averages (SMA/EMA) for multiple windows
- Price momentum and returns
- Price position in recent range
- High/low spreads

### Volume Features
- Volume changes and momentum
- Volume moving averages
- Volume ratios

### Order Flow
- Order flow imbalance (OFI) aggregations
- OFI moving averages and sums
- Buy/sell pressure indicators

### Volatility
- Realized volatility (logit space)
- Volatility moving averages
- Volatility trends

### Market Microstructure
- Illiquidity measures
- Number of trades
- Unique traders
- Trade size statistics

### Yes/No Cross-Token Features
- Price spreads between yes/no
- Arbitrage gaps (yes + no ≠ 1.0)
- Volume ratios
- OFI differences

### User/Wallet Features
- Aggregated trader statistics
- Win rates and PnL metrics
- Sharpe estimates
- Market concentration

### Time Features
- Hour of day (cyclical encoding)
- Day of week (cyclical encoding)
- Weekend indicator

## Model Types

Supported models:
- **XGBoost**: Gradient boosting (default)
- **LightGBM**: Fast gradient boosting
- **Random Forest**: Ensemble of decision trees
- **Gradient Boosting**: Sklearn gradient boosting
- **Logistic Regression**: Linear baseline

## Prediction Targets

Configure the prediction target:

1. **Direction** (classification): Predict if price goes up (1) or down (0)
2. **Return** (regression): Predict percentage return
3. **Price** (regression): Predict future price

Adjust `target_horizon` to predict 1, 2, 3+ bars ahead (5-min increments).

## Configuration

Edit `config.yaml` to customize:
- Data paths and file patterns
- Feature engineering parameters
- Model hyperparameters
- Training settings

## Output

### Trained Models
Saved to `models/` directory as `.joblib` files containing:
- Trained model
- Feature names
- Model metadata

### Results
Saved to `models/` as JSON files with:
- Accuracy, precision, recall, F1 score
- ROC AUC
- Confusion matrix
- Top 20 feature importances

### Logs
Training progress and metrics printed to console with timestamps.

## Advanced Usage

### Load a Trained Model

```python
from src.train import PolymarketTrainer

trainer = PolymarketTrainer()
trainer.load_model('models/model_xgboost_20250105_120000.joblib')

# Make predictions on new data
predictions = trainer.model.predict(X_new)
```

### Cross-Validation

```python
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

tscv = TimeSeriesSplit(n_splits=5)
scores = cross_val_score(
    trainer.model, X_train, y_train,
    cv=tscv, scoring='roc_auc'
)
print(f"Cross-validation ROC AUC: {scores.mean():.4f} (+/- {scores.std():.4f})")
```

### Hyperparameter Tuning

```python
from sklearn.model_selection import RandomizedSearchCV

param_distributions = {
    'n_estimators': [100, 200, 300],
    'max_depth': [4, 6, 8, 10],
    'learning_rate': [0.01, 0.05, 0.1]
}

search = RandomizedSearchCV(
    xgb.XGBClassifier(),
    param_distributions,
    n_iter=20,
    cv=TimeSeriesSplit(n_splits=3),
    scoring='roc_auc'
)

search.fit(X_train, y_train)
print(f"Best params: {search.best_params_}")
```

## Example Workflow

1. **Collect data**: Place CSV files in `data/raw/`
2. **Quick start**: `python src/train.py`
3. **Review results**: Check `models/results_*.json`
4. **Iterate**: Adjust features or hyperparameters
5. **Deploy**: Load best model for predictions

## Tips

- Start with 5-minute predictions (horizon=1) before longer horizons
- Use time-based splits for evaluation (not random splits)
- Monitor feature importances to understand model behavior
- For Bitcoin markets, ensure CSV files are properly filtered
- Consider ensemble methods for combining multiple models

## Requirements

- Python 3.8+
- pandas, numpy, scikit-learn
- xgboost, lightgbm
- See `requirements.txt` for full list

## License

MIT

## Contributing

Contributions welcome! Please open an issue or PR.
