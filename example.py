"""
Example script demonstrating the Polymarket ML pipeline.
"""

from src.data_loader import PolymarketDataLoader
from src.feature_engineering import FeatureEngineer
from src.train import PolymarketTrainer


def example_1_basic_training():
    """Example 1: Basic model training with default settings."""
    print("="*60)
    print("Example 1: Basic Training")
    print("="*60)

    trainer = PolymarketTrainer(
        data_dir="data/raw",
        output_dir="models"
    )

    # Load and prepare data
    X_train, X_test, y_train, y_test, features = trainer.load_and_prepare_data(
        merge_yes_no=True,
        target_horizon=1,
        target_type='direction'
    )

    # Train XGBoost model
    trainer.train_model(X_train, y_train, model_type='xgboost')

    # Evaluate
    results = trainer.evaluate_model(X_test, y_test)

    # Save
    trainer.save_model('bitcoin_xgb_5min.joblib')

    print("\n✓ Training complete!")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"ROC AUC: {results['roc_auc']:.4f}")


def example_2_feature_exploration():
    """Example 2: Explore and save features without training."""
    print("\n" + "="*60)
    print("Example 2: Feature Exploration")
    print("="*60)

    # Load data
    loader = PolymarketDataLoader("data/raw")
    bar_data, trade_data, user_data = loader.load_all_data()

    print(f"\nLoaded data:")
    print(f"  Bar records: {len(bar_data)}")
    print(f"  Trade records: {len(trade_data)}")
    print(f"  User records: {len(user_data)}")

    # Create features
    engineer = FeatureEngineer()

    # Bar features
    bar_features = engineer.create_bar_features(bar_data)
    print(f"\nBar features created: {bar_features.shape[1]} columns")

    # Merge yes/no
    if 'outcome' in bar_data.columns:
        merged = loader.merge_bar_data_yes_no(bar_data)
        merged_features = engineer.create_yes_no_features(merged)
        print(f"Merged yes/no features: {merged_features.shape[1]} columns")

        # Save
        merged_features.to_csv("data/processed/features_merged.csv", index=False)
        print("\n✓ Features saved to data/processed/features_merged.csv")
    else:
        bar_features.to_csv("data/processed/features_bar.csv", index=False)
        print("\n✓ Features saved to data/processed/features_bar.csv")


def example_3_multiple_models():
    """Example 3: Train and compare multiple models."""
    print("\n" + "="*60)
    print("Example 3: Multiple Model Comparison")
    print("="*60)

    trainer = PolymarketTrainer()

    # Prepare data
    X_train, X_test, y_train, y_test, features = trainer.load_and_prepare_data()

    models = ['xgboost', 'lightgbm', 'random_forest']
    results = {}

    for model_type in models:
        print(f"\n--- Training {model_type.upper()} ---")

        trainer.train_model(X_train, y_train, model_type=model_type)
        results[model_type] = trainer.evaluate_model(X_test, y_test, save_results=False)

    # Compare
    print("\n" + "="*60)
    print("Model Comparison")
    print("="*60)
    print(f"{'Model':<20} {'Accuracy':<12} {'ROC AUC':<12} {'F1 Score':<12}")
    print("-" * 60)

    for model_type, metrics in results.items():
        print(f"{model_type.upper():<20} "
              f"{metrics['accuracy']:<12.4f} "
              f"{metrics['roc_auc']:<12.4f} "
              f"{metrics['f1_score']:<12.4f}")

    # Find best model
    best_model = max(results.items(), key=lambda x: x[1]['roc_auc'])
    print(f"\n✓ Best model: {best_model[0].upper()} (ROC AUC: {best_model[1]['roc_auc']:.4f})")


def example_4_custom_prediction_horizon():
    """Example 4: Predict multiple bars ahead."""
    print("\n" + "="*60)
    print("Example 4: Custom Prediction Horizon")
    print("="*60)

    trainer = PolymarketTrainer()

    horizons = [1, 2, 6, 12]  # 5min, 10min, 30min, 1hr
    results = {}

    for horizon in horizons:
        print(f"\n--- Horizon: {horizon} bars ({horizon*5} minutes) ---")

        X_train, X_test, y_train, y_test, features = trainer.load_and_prepare_data(
            target_horizon=horizon
        )

        trainer.train_model(X_train, y_train, model_type='xgboost')
        results[horizon] = trainer.evaluate_model(X_test, y_test, save_results=False)

    # Compare
    print("\n" + "="*60)
    print("Horizon Comparison")
    print("="*60)
    print(f"{'Horizon (bars)':<20} {'Minutes':<12} {'ROC AUC':<12}")
    print("-" * 60)

    for horizon, metrics in results.items():
        print(f"{horizon:<20} {horizon*5:<12} {metrics['roc_auc']:<12.4f}")


def example_5_load_and_predict():
    """Example 5: Load a saved model and make predictions."""
    print("\n" + "="*60)
    print("Example 5: Load Model and Predict")
    print("="*60)

    # This example requires a previously saved model
    # Adjust the path to your saved model file

    try:
        trainer = PolymarketTrainer()

        # Load model (adjust path as needed)
        model_path = "models/bitcoin_xgb_5min.joblib"
        trainer.load_model(model_path)

        print(f"✓ Model loaded: {trainer.model_type}")
        print(f"  Features: {len(trainer.feature_names)}")

        # Load new data for prediction
        X_train, X_test, y_train, y_test, features = trainer.load_and_prepare_data()

        # Make predictions
        predictions = trainer.model.predict(X_test)
        probabilities = trainer.model.predict_proba(X_test)

        print(f"\n✓ Predictions generated for {len(predictions)} samples")
        print(f"  Predicted Up: {sum(predictions)} ({sum(predictions)/len(predictions)*100:.1f}%)")
        print(f"  Predicted Down: {len(predictions) - sum(predictions)} "
              f"({(len(predictions) - sum(predictions))/len(predictions)*100:.1f}%)")

    except FileNotFoundError:
        print("⚠ No saved model found. Run example 1 first to train and save a model.")


if __name__ == "__main__":
    print("Polymarket ML Training Examples")
    print("="*60)
    print("\nThese examples demonstrate the ML pipeline.")
    print("Make sure you have CSV files in data/raw/ before running.\n")

    # Run examples (comment out ones you don't want to run)

    # example_1_basic_training()
    # example_2_feature_exploration()
    # example_3_multiple_models()
    # example_4_custom_prediction_horizon()
    # example_5_load_and_predict()

    print("\n" + "="*60)
    print("To run an example, uncomment it in example.py")
    print("="*60)
