"""
Feature engineering module for Polymarket data.
Creates ML features from bar, trade, and user data.
"""

import pandas as pd
import numpy as np
from typing import Optional, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Feature engineering for Polymarket trading data."""

    def __init__(self):
        """Initialize the feature engineer."""
        pass

    def create_bar_features(self, bar_data: pd.DataFrame) -> pd.DataFrame:
        """
        Create features from 5-minute bar data.

        Args:
            bar_data: DataFrame with bar data

        Returns:
            DataFrame with engineered features
        """
        df = bar_data.copy()

        # Price momentum features
        if 'trade_close' in df.columns:
            df['price_change'] = df.groupby('token_id')['trade_close'].diff()
            df['price_change_pct'] = df.groupby('token_id')['trade_close'].pct_change()

            # Moving averages
            for window in [3, 6, 12, 24]:  # 15min, 30min, 1hr, 2hr
                df[f'sma_{window}'] = df.groupby('token_id')['trade_close'].transform(
                    lambda x: x.rolling(window, min_periods=1).mean()
                )
                df[f'ema_{window}'] = df.groupby('token_id')['trade_close'].transform(
                    lambda x: x.ewm(span=window, adjust=False).mean()
                )

            # Price position in recent range
            for window in [6, 12, 24]:
                rolling_max = df.groupby('token_id')['trade_high'].transform(
                    lambda x: x.rolling(window, min_periods=1).max()
                )
                rolling_min = df.groupby('token_id')['trade_low'].transform(
                    lambda x: x.rolling(window, min_periods=1).min()
                )
                df[f'price_position_{window}'] = (
                    (df['trade_close'] - rolling_min) / (rolling_max - rolling_min + 1e-8)
                )

        # Volatility features
        if 'rv_logit' in df.columns:
            for window in [3, 6, 12]:
                df[f'rv_ma_{window}'] = df.groupby('token_id')['rv_logit'].transform(
                    lambda x: x.rolling(window, min_periods=1).mean()
                )
                df[f'rv_std_{window}'] = df.groupby('token_id')['rv_logit'].transform(
                    lambda x: x.rolling(window, min_periods=1).std()
                )

        # Volume features
        if 'vol_shares' in df.columns:
            df['vol_change'] = df.groupby('token_id')['vol_shares'].diff()
            df['vol_change_pct'] = df.groupby('token_id')['vol_shares'].pct_change()

            for window in [3, 6, 12]:
                df[f'vol_ma_{window}'] = df.groupby('token_id')['vol_shares'].transform(
                    lambda x: x.rolling(window, min_periods=1).mean()
                )

            # Volume ratio (current / average)
            df['vol_ratio_6'] = df['vol_shares'] / (df['vol_ma_6'] + 1e-8)

        # Order flow imbalance features
        if 'ofi' in df.columns:
            for window in [3, 6, 12]:
                df[f'ofi_ma_{window}'] = df.groupby('token_id')['ofi'].transform(
                    lambda x: x.rolling(window, min_periods=1).mean()
                )
                df[f'ofi_sum_{window}'] = df.groupby('token_id')['ofi'].transform(
                    lambda x: x.rolling(window, min_periods=1).sum()
                )

        # Illiquidity features
        if 'illiquidity' in df.columns:
            for window in [3, 6, 12]:
                df[f'illiq_ma_{window}'] = df.groupby('token_id')['illiquidity'].transform(
                    lambda x: x.rolling(window, min_periods=1).mean()
                )

        # Trading activity features
        if 'num_trades' in df.columns:
            df['num_trades_change'] = df.groupby('token_id')['num_trades'].diff()

            for window in [3, 6, 12]:
                df[f'trades_ma_{window}'] = df.groupby('token_id')['num_trades'].transform(
                    lambda x: x.rolling(window, min_periods=1).mean()
                )

        # Trader diversity
        if 'unique_traders' in df.columns:
            for window in [3, 6, 12]:
                df[f'traders_ma_{window}'] = df.groupby('token_id')['unique_traders'].transform(
                    lambda x: x.rolling(window, min_periods=1).mean()
                )

        # Logit features
        if 'logit_ret' in df.columns:
            for window in [3, 6, 12]:
                df[f'logit_ret_ma_{window}'] = df.groupby('token_id')['logit_ret'].transform(
                    lambda x: x.rolling(window, min_periods=1).mean()
                )
                df[f'logit_ret_std_{window}'] = df.groupby('token_id')['logit_ret'].transform(
                    lambda x: x.rolling(window, min_periods=1).std()
                )

        # Time features
        if 'bar_start_utc' in df.columns:
            df['hour'] = df['bar_start_utc'].dt.hour
            df['day_of_week'] = df['bar_start_utc'].dt.dayofweek
            df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)

            # Cyclical encoding
            df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
            df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
            df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
            df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)

        logger.info(f"Created bar features: {df.shape[1] - bar_data.shape[1]} new features")
        return df

    def create_yes_no_features(self, merged_bar_data: pd.DataFrame) -> pd.DataFrame:
        """
        Create features from merged yes/no token data.

        Args:
            merged_bar_data: DataFrame with yes and no data merged

        Returns:
            DataFrame with engineered features
        """
        df = merged_bar_data.copy()

        # Price spread between yes and no
        if 'trade_close_yes' in df.columns and 'trade_close_no' in df.columns:
            df['yes_no_spread'] = df['trade_close_yes'] - df['trade_close_no']
            df['yes_no_ratio'] = df['trade_close_yes'] / (df['trade_close_no'] + 1e-8)

            # Check for arbitrage opportunities (yes + no should equal 1)
            df['price_sum'] = df['trade_close_yes'] + df['trade_close_no']
            df['arbitrage_gap'] = abs(df['price_sum'] - 1.0)

        # Volume comparison
        if 'vol_shares_yes' in df.columns and 'vol_shares_no' in df.columns:
            df['vol_yes_no_ratio'] = df['vol_shares_yes'] / (df['vol_shares_no'] + 1e-8)
            df['vol_total'] = df['vol_shares_yes'] + df['vol_shares_no']
            df['vol_yes_pct'] = df['vol_shares_yes'] / (df['vol_total'] + 1e-8)

        # OFI comparison
        if 'ofi_yes' in df.columns and 'ofi_no' in df.columns:
            df['ofi_diff'] = df['ofi_yes'] - df['ofi_no']
            df['ofi_total'] = df['ofi_yes'] + df['ofi_no']

        # Volatility comparison
        if 'rv_logit_yes' in df.columns and 'rv_logit_no' in df.columns:
            df['rv_yes_no_ratio'] = df['rv_logit_yes'] / (df['rv_logit_no'] + 1e-8)

        logger.info(f"Created yes/no features: {df.shape[1] - merged_bar_data.shape[1]} new features")
        return df

    def aggregate_trade_features(
        self,
        trade_data: pd.DataFrame,
        bar_data: pd.DataFrame,
        time_col: str = 'bar_start_utc'
    ) -> pd.DataFrame:
        """
        Aggregate trade-level data to bar-level features.

        Args:
            trade_data: DataFrame with trade data
            bar_data: DataFrame with bar data (to merge on)
            time_col: Column name for time in bar_data

        Returns:
            DataFrame with aggregated trade features
        """
        if trade_data.empty:
            return bar_data

        df = bar_data.copy()

        # Create 5-minute bins for trades
        trade_data['bar_time'] = trade_data['timestamp_utc'].dt.floor('5min')

        # Aggregate by bar time
        trade_agg = trade_data.groupby(['token_id', 'bar_time']).agg({
            'size_shares': ['sum', 'mean', 'std', 'count'],
            'price': ['first', 'last', 'mean', 'std'],
            'taker_addr': 'nunique',
            'maker_addr': 'nunique',
        }).reset_index()

        trade_agg.columns = ['_'.join(col).strip('_') for col in trade_agg.columns.values]
        trade_agg.rename(columns={'token_id': 'token_id', 'bar_time': 'bar_start_utc'}, inplace=True)

        # Merge with bar data
        df = df.merge(trade_agg, on=['token_id', time_col], how='left')

        logger.info(f"Added {len(trade_agg.columns) - 2} trade aggregation features")
        return df

    def add_user_features(
        self,
        bar_data: pd.DataFrame,
        user_data: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Add user/wallet statistics as features.

        Args:
            bar_data: DataFrame with bar data
            user_data: DataFrame with user data

        Returns:
            DataFrame with user features added
        """
        if user_data.empty:
            return bar_data

        df = bar_data.copy()

        # Aggregate user stats by market (if market_id available)
        if 'market_id' in user_data.columns:
            user_agg = user_data.groupby('market_id').agg({
                'total_trades': ['mean', 'sum', 'std'],
                'total_volume_shares': ['mean', 'sum'],
                'win_rate': ['mean', 'median'],
                'sharpe_estimate': ['mean', 'median'],
                'profit_factor': ['mean', 'median'],
                'market_concentration': ['mean', 'median'],
                'wallet_addr': 'nunique'
            }).reset_index()

            user_agg.columns = ['_'.join(col).strip('_') if col[1] else col[0]
                                for col in user_agg.columns.values]

            # Merge with bar data
            if 'market_id' in df.columns:
                df = df.merge(user_agg, on='market_id', how='left')
                logger.info(f"Added {len(user_agg.columns) - 1} user features")

        return df

    def create_target(
        self,
        df: pd.DataFrame,
        target_col: str = 'trade_close',
        horizon: int = 1,
        target_type: str = 'direction'
    ) -> pd.DataFrame:
        """
        Create target variable for prediction.

        Args:
            df: DataFrame with bar data
            target_col: Column to use for target creation
            horizon: Number of bars ahead to predict
            target_type: 'direction' (up/down), 'return' (continuous), or 'price' (future price)

        Returns:
            DataFrame with target column added
        """
        df = df.copy()

        # Future price
        df['future_price'] = df.groupby('token_id')[target_col].shift(-horizon)

        if target_type == 'direction':
            # Binary classification: 1 if price goes up, 0 if down
            df['target'] = (df['future_price'] > df[target_col]).astype(int)

        elif target_type == 'return':
            # Regression: percentage return
            df['target'] = (df['future_price'] - df[target_col]) / (df[target_col] + 1e-8)

        elif target_type == 'price':
            # Regression: future price
            df['target'] = df['future_price']

        logger.info(f"Created target with horizon={horizon}, type={target_type}")
        return df

    def prepare_training_data(
        self,
        df: pd.DataFrame,
        exclude_cols: Optional[List[str]] = None
    ) -> tuple:
        """
        Prepare features and target for model training.

        Args:
            df: DataFrame with features and target
            exclude_cols: Columns to exclude from features

        Returns:
            Tuple of (X, y, feature_names)
        """
        if exclude_cols is None:
            exclude_cols = [
                'target', 'future_price', 'bar_start_utc', 'bar_end_utc',
                'timestamp_utc', 'token_id', 'market_id', 'wallet_addr',
                'tx_hash', 'log_index', 'block_number', 'maker_addr',
                'taker_addr', 'order_hash', 'contract_address', 'source_file',
                'source_date', 'outcome', 'first_trade_time', 'last_trade_time'
            ]

        # Remove rows with missing target
        df_clean = df[df['target'].notna()].copy()

        # Select feature columns
        feature_cols = [col for col in df_clean.columns if col not in exclude_cols]

        # Remove columns with too many missing values
        missing_pct = df_clean[feature_cols].isna().mean()
        valid_cols = missing_pct[missing_pct < 0.5].index.tolist()

        X = df_clean[valid_cols].copy()
        y = df_clean['target'].copy()

        # Fill remaining missing values
        X = X.fillna(X.mean())

        logger.info(f"Prepared training data: X shape {X.shape}, y shape {y.shape}")
        logger.info(f"Using {len(valid_cols)} features")

        return X, y, valid_cols


if __name__ == "__main__":
    # Example usage
    from data_loader import PolymarketDataLoader

    loader = PolymarketDataLoader()
    bar_data, trade_data, user_data = loader.load_all_data()

    engineer = FeatureEngineer()

    # Create features
    bar_features = engineer.create_bar_features(bar_data)
    bar_features = engineer.create_target(bar_features, horizon=1, target_type='direction')

    # Prepare for training
    X, y, feature_names = engineer.prepare_training_data(bar_features)

    print(f"Feature matrix shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Number of features: {len(feature_names)}")
