"""
Prediction module for making real-time predictions with trained models.
"""

import pandas as pd
import numpy as np
import joblib
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List

from data_loader import PolymarketDataLoader
from feature_engineering import FeatureEngineer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PolymarketPredictor:
    """Make predictions using trained Polymarket models."""

    def __init__(self, model_path: str):
        """
        Initialize predictor with a trained model.

        Args:
            model_path: Path to the saved model file
        """
        self.model_path = model_path
        self.model_data = joblib.load(model_path)

        self.model = self.model_data['model']
        self.feature_names = self.model_data['feature_names']
        self.model_type = self.model_data['model_type']

        logger.info(f"Loaded {self.model_type} model from {model_path}")
        logger.info(f"Model expects {len(self.feature_names)} features")

    def prepare_features(
        self,
        bar_data: pd.DataFrame,
        trade_data: Optional[pd.DataFrame] = None,
        user_data: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Prepare features from raw data.

        Args:
            bar_data: Bar data
            trade_data: Optional trade data
            user_data: Optional user data

        Returns:
            DataFrame with features
        """
        engineer = FeatureEngineer()

        # Create bar features
        df = engineer.create_bar_features(bar_data)

        # Add trade features if available
        if trade_data is not None and not trade_data.empty:
            df = engineer.aggregate_trade_features(trade_data, df)

        # Add user features if available
        if user_data is not None and not user_data.empty:
            df = engineer.add_user_features(df, user_data)

        return df

    def predict(
        self,
        features: pd.DataFrame,
        return_probabilities: bool = False
    ) -> np.ndarray:
        """
        Make predictions.

        Args:
            features: DataFrame with features
            return_probabilities: If True, return probabilities instead of classes

        Returns:
            Array of predictions
        """
        # Select only the features the model was trained on
        X = features[self.feature_names].copy()

        # Fill missing values
        X = X.fillna(X.mean())

        # Make predictions
        if return_probabilities:
            predictions = self.model.predict_proba(X)[:, 1]
        else:
            predictions = self.model.predict(X)

        return predictions

    def predict_latest(
        self,
        data_dir: str = "data/raw",
        n_bars: int = 100,
        return_probabilities: bool = True
    ) -> pd.DataFrame:
        """
        Make predictions on the latest data.

        Args:
            data_dir: Directory containing CSV files
            n_bars: Number of recent bars to load
            return_probabilities: If True, return probabilities

        Returns:
            DataFrame with predictions
        """
        logger.info("Loading latest data...")

        # Load data
        loader = PolymarketDataLoader(data_dir)
        bar_data, trade_data, user_data = loader.load_all_data()

        if bar_data.empty:
            raise ValueError("No bar data found")

        # Get latest bars
        bar_data = bar_data.sort_values('bar_start_utc').tail(n_bars)

        logger.info(f"Using {len(bar_data)} most recent bars")

        # Prepare features
        features = self.prepare_features(bar_data, trade_data, user_data)

        # Make predictions
        predictions = self.predict(features, return_probabilities=return_probabilities)

        # Create results dataframe
        results = features[['bar_start_utc', 'token_id']].copy()

        if return_probabilities:
            results['probability_up'] = predictions
            results['probability_down'] = 1 - predictions
            results['prediction'] = (predictions > 0.5).astype(int)
        else:
            results['prediction'] = predictions

        results['confidence'] = np.where(
            predictions > 0.5,
            predictions,
            1 - predictions
        )

        # Add current price if available
        if 'trade_close' in features.columns:
            results['current_price'] = features['trade_close'].values

        logger.info(f"Generated {len(results)} predictions")

        return results

    def predict_with_features(
        self,
        data_dir: str = "data/raw",
        return_top_features: int = 10
    ) -> Dict[str, Any]:
        """
        Make predictions and return feature importance for interpretation.

        Args:
            data_dir: Directory containing CSV files
            return_top_features: Number of top features to return

        Returns:
            Dictionary with predictions and feature analysis
        """
        # Load data
        loader = PolymarketDataLoader(data_dir)
        bar_data, trade_data, user_data = loader.load_all_data()

        # Prepare features
        features = self.prepare_features(bar_data, trade_data, user_data)

        # Get latest data point
        latest = features.iloc[-1:].copy()

        # Make prediction
        prediction_proba = self.predict(latest, return_probabilities=True)[0]

        # Get feature values for latest prediction
        feature_values = latest[self.feature_names].iloc[0].to_dict()

        # Get feature importances from model
        if hasattr(self.model, 'feature_importances_'):
            feature_importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.model.feature_importances_,
                'value': [feature_values[f] for f in self.feature_names]
            }).sort_values('importance', ascending=False)

            top_features = feature_importance.head(return_top_features).to_dict('records')
        else:
            top_features = []

        return {
            'prediction': int(prediction_proba > 0.5),
            'probability_up': float(prediction_proba),
            'probability_down': float(1 - prediction_proba),
            'confidence': float(max(prediction_proba, 1 - prediction_proba)),
            'timestamp': latest['bar_start_utc'].iloc[0].isoformat(),
            'token_id': latest['token_id'].iloc[0] if 'token_id' in latest.columns else None,
            'current_price': float(latest['trade_close'].iloc[0]) if 'trade_close' in latest.columns else None,
            'top_features': top_features
        }


def main():
    """Example prediction usage."""
    import sys

    if len(sys.argv) < 2:
        print("Usage: python predict.py <model_path>")
        print("Example: python predict.py models/model_xgboost_20250105.joblib")
        sys.exit(1)

    model_path = sys.argv[1]

    # Initialize predictor
    predictor = PolymarketPredictor(model_path)

    # Make predictions on latest data
    logger.info("\n" + "="*60)
    logger.info("Making predictions on latest data")
    logger.info("="*60)

    predictions = predictor.predict_latest(
        data_dir="data/raw",
        n_bars=20,
        return_probabilities=True
    )

    # Display results
    print("\nLatest Predictions:")
    print("-" * 80)
    print(predictions.tail(10).to_string(index=False))

    # Detailed prediction with feature analysis
    logger.info("\n" + "="*60)
    logger.info("Detailed prediction with feature analysis")
    logger.info("="*60)

    detailed = predictor.predict_with_features()

    print("\nCurrent Prediction:")
    print(f"  Time: {detailed['timestamp']}")
    print(f"  Current Price: {detailed['current_price']:.4f}")
    print(f"  Prediction: {'UP' if detailed['prediction'] == 1 else 'DOWN'}")
    print(f"  Probability: {detailed['probability_up']:.2%} up, {detailed['probability_down']:.2%} down")
    print(f"  Confidence: {detailed['confidence']:.2%}")

    print("\n  Top Contributing Features:")
    for i, feat in enumerate(detailed['top_features'][:5], 1):
        print(f"    {i}. {feat['feature']}: {feat['value']:.4f} (importance: {feat['importance']:.4f})")


if __name__ == "__main__":
    main()
