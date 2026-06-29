"""
WeatherGuard AI - Master Pipeline Runner
==========================================
Run this script to execute the complete ML pipeline:
1. Download real weather data from Open-Meteo API
2. Preprocess and clean the data
3. Engineer features
4. Train all ML models
5. Generate evaluation plots

Usage: python run_pipeline.py

Author: Tirth & Rahul
"""

import os
import sys
import time

# Ensure project root is in path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.data_loader import WeatherDataLoader
from src.preprocessor import WeatherPreprocessor
from src.feature_engine import FeatureEngineer
from src.model_trainer import WeatherModelTrainer


def main():
    start_time = time.time()

    print("\n" + "=" * 70)
    print("  WeatherGuard AI - Complete ML Pipeline")
    print("  Downloading REAL data -> Preprocessing -> Feature Engineering -> Training")
    print("=" * 70)

    # ============================================================
    # STEP 1: Download Real Weather Data
    # ============================================================
    print("\n" + "=" * 70)
    print("STEP 1: DOWNLOADING REAL WEATHER DATA")
    print("=" * 70)

    loader = WeatherDataLoader()

    # Try to load saved data first
    daily_df = loader.load_saved_data(granularity="daily")

    if daily_df is None:
        # Download fresh real data from Open-Meteo API
        print("[INFO] No saved data found. Downloading from Open-Meteo API...")
        daily_df = loader.download_all_cities(granularity="daily", save_csv=True)

        if daily_df is None:
            print("[FATAL] Failed to download data. Check your internet connection.")
            sys.exit(1)

    loader.get_data_summary(daily_df)

    # ============================================================
    # STEP 2: Preprocess Data
    # ============================================================
    print("\n" + "=" * 70)
    print("STEP 2: PREPROCESSING")
    print("=" * 70)

    preprocessor = WeatherPreprocessor()
    clean_df = preprocessor.run_full_pipeline(daily_df, granularity="daily")

    # ============================================================
    # STEP 3: Feature Engineering
    # ============================================================
    print("\n" + "=" * 70)
    print("STEP 3: FEATURE ENGINEERING")
    print("=" * 70)

    feature_eng = FeatureEngineer()
    featured_df = feature_eng.run_full_pipeline(clean_df, date_col='date')

    # ============================================================
    # STEP 4: Train All Models
    # ============================================================
    print("\n" + "=" * 70)
    print("STEP 4: MODEL TRAINING")
    print("=" * 70)

    trainer = WeatherModelTrainer()
    results = trainer.train_all_models(featured_df, date_col='date')

    # ============================================================
    # PIPELINE COMPLETE
    # ============================================================
    elapsed = time.time() - start_time
    minutes = elapsed / 60

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE!")
    print("=" * 70)
    print(f"  Total time: {minutes:.1f} minutes")
    print(f"  Data records: {len(featured_df):,}")
    print(f"  Features: {len(featured_df.columns)}")
    print(f"  Models trained: {len(results)}")
    print(f"\n  Saved artifacts:")
    print(f"    - data/raw/kaggle/india_weather_daily_real_data.csv")
    print(f"    - data/processed/cleaned_daily_data.csv")
    print(f"    - data/processed/featured_daily_data.csv")
    print(f"    - data/models/temperature_rf_model.pkl")
    print(f"    - data/models/rainfall_gb_model.pkl")
    print(f"    - data/models/severity_rf_classifier.pkl")
    print(f"    - data/models/plots/*.png")
    print(f"\n  Next step: python app/app.py (to start the dashboard)")
    print("=" * 70)


if __name__ == "__main__":
    main()
