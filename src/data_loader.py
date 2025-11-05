"""
Data loading module for Polymarket CSV data.
Handles loading and initial processing of bar data, trade data, and user data.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import glob
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PolymarketDataLoader:
    """Loader for Polymarket market data from CSV files."""

    def __init__(self, data_dir: str = "data/raw"):
        """
        Initialize the data loader.

        Args:
            data_dir: Directory containing raw CSV files
        """
        self.data_dir = Path(data_dir)

    def load_bar_data(self, pattern: str = "*_bars_*.csv") -> pd.DataFrame:
        """
        Load 5-minute bar data for yes/no tokens.

        Args:
            pattern: Glob pattern to match bar CSV files

        Returns:
            DataFrame with combined bar data
        """
        logger.info(f"Loading bar data from {self.data_dir}")

        files = list(self.data_dir.glob(pattern))
        if not files:
            logger.warning(f"No bar files found matching pattern: {pattern}")
            return pd.DataFrame()

        dfs = []
        for file in files:
            logger.info(f"Loading {file.name}")
            df = pd.read_csv(file)

            # Extract market info from filename if available
            filename_parts = file.stem.split('_')
            if 'yes' in file.name.lower():
                df['outcome'] = 'yes'
            elif 'no' in file.name.lower():
                df['outcome'] = 'no'

            dfs.append(df)

        combined = pd.concat(dfs, ignore_index=True)

        # Convert timestamps
        combined['bar_start_utc'] = pd.to_datetime(combined['bar_start_utc'])
        combined['bar_end_utc'] = pd.to_datetime(combined['bar_end_utc'])

        # Sort by time
        combined = combined.sort_values(['token_id', 'bar_start_utc']).reset_index(drop=True)

        logger.info(f"Loaded {len(combined)} bar records from {len(files)} files")
        return combined

    def load_trade_data(self, pattern: str = "*_trades_*.csv") -> pd.DataFrame:
        """
        Load trade-level data.

        Args:
            pattern: Glob pattern to match trade CSV files

        Returns:
            DataFrame with combined trade data
        """
        logger.info(f"Loading trade data from {self.data_dir}")

        files = list(self.data_dir.glob(pattern))
        if not files:
            logger.warning(f"No trade files found matching pattern: {pattern}")
            return pd.DataFrame()

        dfs = []
        for file in files:
            logger.info(f"Loading {file.name}")
            df = pd.read_csv(file)
            dfs.append(df)

        combined = pd.concat(dfs, ignore_index=True)

        # Convert timestamps
        combined['timestamp_utc'] = pd.to_datetime(combined['timestamp_utc'])

        # Sort by time
        combined = combined.sort_values('timestamp_utc').reset_index(drop=True)

        logger.info(f"Loaded {len(combined)} trade records from {len(files)} files")
        return combined

    def load_user_data(self, pattern: str = "*_users_*.csv") -> pd.DataFrame:
        """
        Load user/wallet statistics data.

        Args:
            pattern: Glob pattern to match user CSV files

        Returns:
            DataFrame with combined user data
        """
        logger.info(f"Loading user data from {self.data_dir}")

        files = list(self.data_dir.glob(pattern))
        if not files:
            logger.warning(f"No user files found matching pattern: {pattern}")
            return pd.DataFrame()

        dfs = []
        for file in files:
            logger.info(f"Loading {file.name}")
            df = pd.read_csv(file)
            dfs.append(df)

        combined = pd.concat(dfs, ignore_index=True)

        # Convert timestamps if present
        if 'first_trade_time' in combined.columns:
            combined['first_trade_time'] = pd.to_datetime(combined['first_trade_time'])
        if 'last_trade_time' in combined.columns:
            combined['last_trade_time'] = pd.to_datetime(combined['last_trade_time'])

        logger.info(f"Loaded {len(combined)} user records from {len(files)} files")
        return combined

    def load_all_data(
        self,
        bar_pattern: str = "*_bars_*.csv",
        trade_pattern: str = "*_trades_*.csv",
        user_pattern: str = "*_users_*.csv"
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load all data types.

        Returns:
            Tuple of (bar_data, trade_data, user_data)
        """
        bar_data = self.load_bar_data(bar_pattern)
        trade_data = self.load_trade_data(trade_pattern)
        user_data = self.load_user_data(user_pattern)

        return bar_data, trade_data, user_data

    def merge_bar_data_yes_no(self, bar_data: pd.DataFrame) -> pd.DataFrame:
        """
        Merge yes and no token bar data for the same market/time.

        Args:
            bar_data: DataFrame with bar data containing 'outcome' column

        Returns:
            Merged DataFrame with yes and no data side-by-side
        """
        if 'outcome' not in bar_data.columns:
            logger.warning("No 'outcome' column found, returning original data")
            return bar_data

        yes_data = bar_data[bar_data['outcome'] == 'yes'].copy()
        no_data = bar_data[bar_data['outcome'] == 'no'].copy()

        if yes_data.empty or no_data.empty:
            logger.warning("Missing yes or no data, returning original data")
            return bar_data

        # Merge on time and token
        merge_keys = ['bar_start_utc', 'bar_end_utc']
        if 'market_id' in yes_data.columns:
            merge_keys.append('market_id')

        merged = yes_data.merge(
            no_data,
            on=merge_keys,
            suffixes=('_yes', '_no')
        )

        logger.info(f"Merged {len(merged)} bar records (yes+no)")
        return merged


if __name__ == "__main__":
    # Example usage
    loader = PolymarketDataLoader()
    bar_data, trade_data, user_data = loader.load_all_data()

    print(f"Bar data shape: {bar_data.shape}")
    print(f"Trade data shape: {trade_data.shape}")
    print(f"User data shape: {user_data.shape}")
