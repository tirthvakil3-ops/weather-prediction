"""
WeatherGuard AI - Data Preprocessor
=====================================
Cleans and preprocesses real weather data for ML model training.

Preprocessing Steps:
1. Handle missing values (forward-fill + interpolation)
2. Remove physical outliers (impossible weather values)
3. Encode categorical variables
4. Normalize numerical features
5. Time-aware train/validation/test split (no data leakage)

Author: Tirth & Rahul
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import os
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PROCESSED_DATA_DIR


class WeatherPreprocessor:
    """
    Preprocesses real weather data for machine learning models.

    This class implements a complete preprocessing pipeline that handles
    the specific challenges of Indian weather data:
    - Monsoon season creates extreme rainfall outliers (valid data, not errors)
    - Desert cities (Jaipur) have very different ranges than coastal (Chennai)
    - Missing data patterns differ between day and night observations
    """

    def __init__(self):
        self.scaler = MinMaxScaler()
        self.label_encoder = LabelEncoder()
        self.feature_columns = []
        self.target_columns = []
        self.scaler_fitted = False

    def clean_data(self, df, granularity="daily"):
        """
        Step 1: Clean raw weather data by handling missing values and
        removing physically impossible values.

        Parameters:
        -----------
        df : pd.DataFrame
            Raw weather data from data_loader
        granularity : str
            'daily' or 'hourly'

        Returns:
        --------
        pd.DataFrame : Cleaned data
        """
        print(f"\n[PREPROCESSING] Starting data cleaning...")
        print(f"  Input shape: {df.shape}")
        print(f"  Missing values before: {df.isnull().sum().sum():,}")

        df = df.copy()

        # ---- Remove Physically Impossible Values ----
        # These are instrument errors, not real weather
        if granularity == "daily":
            # Temperature limits for India: -15°C to 55°C
            temp_cols = [c for c in df.columns if 'temperature' in c.lower()]
            for col in temp_cols:
                if col in df.columns:
                    invalid = ((df[col] < -15) | (df[col] > 55)).sum()
                    df.loc[(df[col] < -15) | (df[col] > 55), col] = np.nan
                    if invalid > 0:
                        print(f"  Removed {invalid} impossible values from {col}")

            # Precipitation: 0 to 500 mm/day (India record is ~400mm)
            precip_cols = [c for c in df.columns if 'precipitation' in c.lower() or 'rain' in c.lower()]
            for col in precip_cols:
                if col in df.columns and 'hours' not in col:
                    df.loc[df[col] < 0, col] = 0
                    df.loc[df[col] > 500, col] = np.nan

            # Wind speed: 0 to 250 km/h
            wind_cols = [c for c in df.columns if 'wind_speed' in c.lower() or 'wind_gusts' in c.lower()]
            for col in wind_cols:
                if col in df.columns:
                    df.loc[df[col] < 0, col] = 0
                    df.loc[df[col] > 250, col] = np.nan

        elif granularity == "hourly":
            # Temperature limits
            if 'temperature_2m' in df.columns:
                df.loc[(df['temperature_2m'] < -15) | (df['temperature_2m'] > 55), 'temperature_2m'] = np.nan

            # Humidity: 0-100%
            if 'relative_humidity_2m' in df.columns:
                df.loc[(df['relative_humidity_2m'] < 0) | (df['relative_humidity_2m'] > 100),
                       'relative_humidity_2m'] = np.nan

            # Pressure: 850-1100 hPa (India ranges)
            if 'surface_pressure' in df.columns:
                df.loc[(df['surface_pressure'] < 850) | (df['surface_pressure'] > 1100),
                       'surface_pressure'] = np.nan

            # Cloud cover: 0-100%
            if 'cloud_cover' in df.columns:
                df.loc[(df['cloud_cover'] < 0) | (df['cloud_cover'] > 100), 'cloud_cover'] = np.nan

        # ---- Handle Missing Values ----
        # Strategy: Forward-fill for time-series continuity, then interpolate
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        # Group by city for city-specific filling
        for city in df['city'].unique():
            city_mask = df['city'] == city
            # Forward fill within each city's time series
            df.loc[city_mask, numeric_cols] = df.loc[city_mask, numeric_cols].ffill()
            # Backward fill for any remaining NaN at start
            df.loc[city_mask, numeric_cols] = df.loc[city_mask, numeric_cols].bfill()
            # Linear interpolation for any remaining gaps
            df.loc[city_mask, numeric_cols] = df.loc[city_mask, numeric_cols].interpolate(
                method='linear', limit_direction='both'
            )

        # Drop any remaining rows with NaN (should be very few)
        remaining_nan = df.isnull().sum().sum()
        if remaining_nan > 0:
            print(f"  Dropping {remaining_nan} remaining NaN values")
            df = df.dropna(subset=numeric_cols)

        print(f"  Output shape: {df.shape}")
        print(f"  Missing values after: {df.isnull().sum().sum()}")
        print(f"[PREPROCESSING] Data cleaning complete!")

        return df

    def create_severity_labels(self, df, granularity="daily"):
        """
        Step 2: Create weather severity classification labels.

        Categories:
        - 0: Normal (safe conditions)
        - 1: Advisory (mild alert)
        - 2: Warning (moderate risk)
        - 3: Severe (high risk - immediate action needed)

        This is used for the severe weather classification model.
        """
        print(f"\n[PREPROCESSING] Creating severity labels...")
        df = df.copy()

        if granularity == "daily":
            conditions = []
            # Check precipitation
            precip_col = 'precipitation_sum' if 'precipitation_sum' in df.columns else 'rain_sum'
            if precip_col in df.columns:
                conditions.append(df[precip_col] > 115.5)  # IMD Very Heavy Rain threshold

            # Check temperature extremes
            if 'temperature_2m_max' in df.columns:
                conditions.append(df['temperature_2m_max'] > 43)  # Severe heat

            if 'temperature_2m_min' in df.columns:
                conditions.append(df['temperature_2m_min'] < 4)  # Severe cold

            # Check wind
            if 'wind_speed_10m_max' in df.columns:
                conditions.append(df['wind_speed_10m_max'] > 70)  # Storm warning

            # Combine conditions for severity
            if conditions:
                severe_mask = pd.concat(conditions, axis=1).any(axis=1)
                warning_conditions = []
                if precip_col in df.columns:
                    warning_conditions.append(
                        (df[precip_col] > 64.5) & (df[precip_col] <= 115.5)
                    )
                if 'temperature_2m_max' in df.columns:
                    warning_conditions.append(
                        (df['temperature_2m_max'] > 40) & (df['temperature_2m_max'] <= 43)
                    )
                if 'wind_speed_10m_max' in df.columns:
                    warning_conditions.append(
                        (df['wind_speed_10m_max'] > 40) & (df['wind_speed_10m_max'] <= 70)
                    )
                warning_mask = pd.concat(warning_conditions, axis=1).any(axis=1) if warning_conditions else pd.Series(False, index=df.index)

                advisory_conditions = []
                if precip_col in df.columns:
                    advisory_conditions.append(
                        (df[precip_col] > 15.5) & (df[precip_col] <= 64.5)
                    )
                if 'temperature_2m_max' in df.columns:
                    advisory_conditions.append(
                        (df['temperature_2m_max'] > 37) & (df['temperature_2m_max'] <= 40)
                    )
                advisory_mask = pd.concat(advisory_conditions, axis=1).any(axis=1) if advisory_conditions else pd.Series(False, index=df.index)

                df['severity'] = 0  # Normal
                df.loc[advisory_mask, 'severity'] = 1  # Advisory
                df.loc[warning_mask, 'severity'] = 2  # Warning
                df.loc[severe_mask, 'severity'] = 3  # Severe
            else:
                df['severity'] = 0

        severity_counts = df['severity'].value_counts().sort_index()
        print(f"  Severity distribution:")
        labels = {0: 'Normal', 1: 'Advisory', 2: 'Warning', 3: 'Severe'}
        for sev, count in severity_counts.items():
            pct = count / len(df) * 100
            print(f"    {labels.get(sev, sev)}: {count:,} ({pct:.1f}%)")

        return df

    def create_rain_labels(self, df):
        """
        Create binary rain classification labels for rain prediction model.

        Labels:
        - 0: No significant rain (< 2.5 mm)
        - 1: Rain day (>= 2.5 mm, IMD standard)
        """
        df = df.copy()
        precip_col = None
        for col in ['precipitation_sum', 'rain_sum', 'precipitation', 'rain']:
            if col in df.columns:
                precip_col = col
                break

        if precip_col:
            df['is_rainy'] = (df[precip_col] >= 2.5).astype(int)
            rain_pct = df['is_rainy'].mean() * 100
            print(f"  Rain day classification: {rain_pct:.1f}% rainy days")
        else:
            print("  [WARNING] No precipitation column found")
            df['is_rainy'] = 0

        return df

    def normalize_features(self, df, feature_cols=None, method="minmax"):
        """
        Step 3: Normalize numerical features.

        Parameters:
        -----------
        df : pd.DataFrame
        feature_cols : list
            Columns to normalize. If None, all numeric columns are used.
        method : str
            'minmax' (0-1 range) or 'standard' (zero mean, unit variance)

        Returns:
        --------
        pd.DataFrame, scaler : Normalized data and fitted scaler
        """
        df = df.copy()

        if feature_cols is None:
            feature_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            # Don't normalize labels/targets
            exclude = ['severity', 'is_rainy', 'latitude', 'longitude',
                       'weather_code', 'wind_direction_10m_dominant']
            feature_cols = [c for c in feature_cols if c not in exclude]

        scaler = MinMaxScaler() if method == "minmax" else StandardScaler()
        df[feature_cols] = scaler.fit_transform(df[feature_cols])
        self.scaler = scaler
        self.scaler_fitted = True
        self.feature_columns = feature_cols

        print(f"[PREPROCESSING] Normalized {len(feature_cols)} features using {method}")
        return df, scaler

    def split_data(self, df, target_col, feature_cols=None, test_size=0.15,
                   val_size=0.15, time_aware=True, date_col='date'):
        """
        Step 4: Split data into train/validation/test sets.

        IMPORTANT: Uses time-aware splitting to prevent data leakage.
        We never use future data to predict the past.

        Parameters:
        -----------
        time_aware : bool
            If True, split chronologically (recommended for time-series)
        """
        df = df.copy()

        if feature_cols is None:
            exclude = [target_col, 'city', 'state', 'date', 'datetime',
                       'weather_description', 'latitude', 'longitude']
            feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                           if c not in exclude]

        X = df[feature_cols]
        y = df[target_col]

        if time_aware and date_col in df.columns:
            # Sort by date to ensure chronological order
            df_sorted = df.sort_values(date_col)
            X = df_sorted[feature_cols]
            y = df_sorted[target_col]

            n = len(df_sorted)
            train_end = int(n * (1 - test_size - val_size))
            val_end = int(n * (1 - test_size))

            X_train = X.iloc[:train_end]
            y_train = y.iloc[:train_end]
            X_val = X.iloc[train_end:val_end]
            y_val = y.iloc[train_end:val_end]
            X_test = X.iloc[val_end:]
            y_test = y.iloc[val_end:]
        else:
            # Random split (not recommended for time-series)
            X_train, X_temp, y_train, y_temp = train_test_split(
                X, y, test_size=(test_size + val_size), random_state=42
            )
            X_val, X_test, y_val, y_test = train_test_split(
                X_temp, y_temp,
                test_size=test_size / (test_size + val_size),
                random_state=42
            )

        print(f"\n[SPLIT] Data split complete:")
        print(f"  Training:   {len(X_train):,} samples ({len(X_train)/len(X)*100:.0f}%)")
        print(f"  Validation: {len(X_val):,} samples ({len(X_val)/len(X)*100:.0f}%)")
        print(f"  Test:       {len(X_test):,} samples ({len(X_test)/len(X)*100:.0f}%)")
        print(f"  Features:   {len(feature_cols)}")
        print(f"  Target:     {target_col}")

        return {
            'X_train': X_train, 'y_train': y_train,
            'X_val': X_val, 'y_val': y_val,
            'X_test': X_test, 'y_test': y_test,
            'feature_names': feature_cols,
        }

    def run_full_pipeline(self, df, granularity="daily"):
        """
        Run the complete preprocessing pipeline end-to-end.

        Returns:
        --------
        pd.DataFrame : Fully preprocessed data, ready for feature engineering
        """
        print("\n" + "=" * 70)
        print("WEATHERGUARD AI - FULL PREPROCESSING PIPELINE")
        print("=" * 70)

        # Step 1: Clean data
        df = self.clean_data(df, granularity)

        # Step 2: Create classification labels
        df = self.create_severity_labels(df, granularity)
        df = self.create_rain_labels(df)

        # Step 3: Encode city as numeric (for models)
        df['city_encoded'] = self.label_encoder.fit_transform(df['city'])

        # Save processed data
        os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
        output_path = os.path.join(PROCESSED_DATA_DIR, f"cleaned_{granularity}_data.csv")
        df.to_csv(output_path, index=False)
        print(f"\n[SAVED] Preprocessed data: {output_path}")
        print(f"[SAVED] Shape: {df.shape}")

        print("\n" + "=" * 70)
        print("PREPROCESSING PIPELINE COMPLETE")
        print("=" * 70)

        return df
