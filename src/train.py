"""
Main training script for Polymarket ML models.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import json
import logging
from datetime import datetime
from typing import Dict, Any, Optional

from sklearn.model_selection import train_test_split, TimeSeriesSplit, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix,
    mean_squared_error, mean_absolute_error, r2_score
)
import xgboost as xgb
import lightgbm as lgb

from data_loader import PolymarketDataLoader
from feature_engineering import FeatureEngineer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PolymarketTrainer:
    """Trainer for Polymarket prediction models."""

    def __init__(
        self,
        data_dir: str = "data/raw",
        output_dir: str = "models",
        random_state: int = 42
    ):
        """
        Initialize the trainer.

        Args:
            data_dir: Directory containing raw CSV files
            output_dir: Directory to save trained models
            random_state: Random seed for reproducibility
        """
        self.data_dir = data_dir
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.random_state = random_state

        self.loader = PolymarketDataLoader(data_dir)
        self.engineer = FeatureEngineer()

        self.model = None
        self.feature_names = None
        self.model_type = None

    def load_and_prepare_data(
        self,
        merge_yes_no: bool = True,
        use_trade_features: bool = True,
        use_user_features: bool = True,
        target_horizon: int = 1,
        target_type: str = 'direction'
    ) -> tuple:
        """
        Load data and create features.

        Args:
            merge_yes_no: Whether to merge yes/no token data
            use_trade_features: Whether to add trade aggregation features
            use_user_features: Whether to add user features
            target_horizon: Number of bars ahead to predict
            target_type: Type of target ('direction', 'return', 'price')

        Returns:
            Tuple of (X_train, X_test, y_train, y_test, feature_names)
        """
        logger.info("Loading data...")
        bar_data, trade_data, user_data = self.loader.load_all_data()

        if bar_data.empty:
            raise ValueError("No bar data found. Please add CSV files to data/raw directory")

        # Merge yes/no if requested
        if merge_yes_no and 'outcome' in bar_data.columns:
            logger.info("Merging yes/no token data...")
            bar_data = self.loader.merge_bar_data_yes_no(bar_data)
            bar_data = self.engineer.create_yes_no_features(bar_data)

        # Create bar features
        logger.info("Creating bar features...")
        df = self.engineer.create_bar_features(bar_data)

        # Add trade features
        if use_trade_features and not trade_data.empty:
            logger.info("Adding trade aggregation features...")
            df = self.engineer.aggregate_trade_features(trade_data, df)

        # Add user features
        if use_user_features and not user_data.empty:
            logger.info("Adding user features...")
            df = self.engineer.add_user_features(df, user_data)

        # Create target
        logger.info(f"Creating target (horizon={target_horizon}, type={target_type})...")
        df = self.engineer.create_target(df, horizon=target_horizon, target_type=target_type)

        # Prepare training data
        logger.info("Preparing training data...")
        X, y, feature_names = self.engineer.prepare_training_data(df)

        self.feature_names = feature_names

        # Time-based split (important for time series)
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        logger.info(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
        logger.info(f"Target distribution - Train: {y_train.value_counts(normalize=True).to_dict()}")
        logger.info(f"Target distribution - Test: {y_test.value_counts(normalize=True).to_dict()}")

        return X_train, X_test, y_train, y_test, feature_names

    def train_model(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        model_type: str = 'xgboost',
        params: Optional[Dict[str, Any]] = None
    ):
        """
        Train a model.

        Args:
            X_train: Training features
            y_train: Training target
            model_type: Type of model ('xgboost', 'lightgbm', 'random_forest', 'gradient_boosting', 'logistic')
            params: Model hyperparameters
        """
        logger.info(f"Training {model_type} model...")

        if params is None:
            params = self._get_default_params(model_type)

        if model_type == 'xgboost':
            self.model = xgb.XGBClassifier(**params, random_state=self.random_state)

        elif model_type == 'lightgbm':
            self.model = lgb.LGBMClassifier(**params, random_state=self.random_state)

        elif model_type == 'random_forest':
            self.model = RandomForestClassifier(**params, random_state=self.random_state)

        elif model_type == 'gradient_boosting':
            self.model = GradientBoostingClassifier(**params, random_state=self.random_state)

        elif model_type == 'logistic':
            self.model = LogisticRegression(**params, random_state=self.random_state)

        else:
            raise ValueError(f"Unknown model type: {model_type}")

        self.model_type = model_type
        self.model.fit(X_train, y_train)

        logger.info("Model training completed")

    def _get_default_params(self, model_type: str) -> Dict[str, Any]:
        """Get default hyperparameters for each model type."""
        params = {
            'xgboost': {
                'n_estimators': 200,
                'max_depth': 6,
                'learning_rate': 0.05,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'objective': 'binary:logistic',
                'eval_metric': 'logloss'
            },
            'lightgbm': {
                'n_estimators': 200,
                'max_depth': 6,
                'learning_rate': 0.05,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'objective': 'binary',
                'metric': 'binary_logloss',
                'verbose': -1
            },
            'random_forest': {
                'n_estimators': 200,
                'max_depth': 10,
                'min_samples_split': 5,
                'min_samples_leaf': 2,
                'n_jobs': -1
            },
            'gradient_boosting': {
                'n_estimators': 200,
                'max_depth': 5,
                'learning_rate': 0.05,
                'subsample': 0.8
            },
            'logistic': {
                'max_iter': 1000,
                'C': 1.0,
                'solver': 'lbfgs',
                'n_jobs': -1
            }
        }
        return params.get(model_type, {})

    def evaluate_model(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        save_results: bool = True
    ) -> Dict[str, Any]:
        """
        Evaluate the trained model.

        Args:
            X_test: Test features
            y_test: Test target
            save_results: Whether to save results to file

        Returns:
            Dictionary with evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        logger.info("Evaluating model...")

        # Predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]

        # Metrics
        results = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'model_type': self.model_type
        }

        logger.info(f"Accuracy: {results['accuracy']:.4f}")
        logger.info(f"Precision: {results['precision']:.4f}")
        logger.info(f"Recall: {results['recall']:.4f}")
        logger.info(f"F1 Score: {results['f1_score']:.4f}")
        logger.info(f"ROC AUC: {results['roc_auc']:.4f}")

        # Feature importance
        if hasattr(self.model, 'feature_importances_'):
            feature_importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)

            results['top_features'] = feature_importance.head(20).to_dict('records')

            logger.info("\nTop 10 Features:")
            for idx, row in feature_importance.head(10).iterrows():
                logger.info(f"  {row['feature']}: {row['importance']:.4f}")

        # Save results
        if save_results:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            results_file = self.output_dir / f"results_{self.model_type}_{timestamp}.json"

            with open(results_file, 'w') as f:
                json.dump(results, f, indent=2)

            logger.info(f"Results saved to {results_file}")

        return results

    def save_model(self, model_name: Optional[str] = None):
        """
        Save the trained model.

        Args:
            model_name: Name for the saved model file
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        if model_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_name = f"model_{self.model_type}_{timestamp}.joblib"

        model_path = self.output_dir / model_name

        # Save model and metadata
        model_data = {
            'model': self.model,
            'feature_names': self.feature_names,
            'model_type': self.model_type
        }

        joblib.dump(model_data, model_path)
        logger.info(f"Model saved to {model_path}")

    def load_model(self, model_path: str):
        """
        Load a saved model.

        Args:
            model_path: Path to the saved model file
        """
        model_data = joblib.load(model_path)

        self.model = model_data['model']
        self.feature_names = model_data['feature_names']
        self.model_type = model_data['model_type']

        logger.info(f"Model loaded from {model_path}")


def main():
    """Main training pipeline."""
    logger.info("Starting Polymarket ML training pipeline")

    # Initialize trainer
    trainer = PolymarketTrainer(
        data_dir="data/raw",
        output_dir="models"
    )

    # Load and prepare data
    X_train, X_test, y_train, y_test, feature_names = trainer.load_and_prepare_data(
        merge_yes_no=True,
        use_trade_features=True,
        use_user_features=True,
        target_horizon=1,
        target_type='direction'
    )

    # Train multiple models
    models = ['xgboost', 'lightgbm', 'random_forest']

    results = {}
    for model_type in models:
        logger.info(f"\n{'='*50}")
        logger.info(f"Training {model_type.upper()} model")
        logger.info(f"{'='*50}\n")

        trainer.train_model(X_train, y_train, model_type=model_type)
        results[model_type] = trainer.evaluate_model(X_test, y_test)
        trainer.save_model()

    # Summary
    logger.info("\n" + "="*50)
    logger.info("TRAINING SUMMARY")
    logger.info("="*50)

    for model_type, metrics in results.items():
        logger.info(f"\n{model_type.upper()}:")
        logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"  ROC AUC:  {metrics['roc_auc']:.4f}")
        logger.info(f"  F1 Score: {metrics['f1_score']:.4f}")

    logger.info("\nTraining pipeline completed!")


if __name__ == "__main__":
    main()
