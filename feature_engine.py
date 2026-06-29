"""
WeatherGuard AI - Feature Engineering Module
==============================================
Creates domain-specific features from raw weather data to improve
ML model performance.

Feature Categories:
1. Temporal Features (cyclical encoding of time)
2. Lag Features (past weather values)
3. Rolling Statistics (moving averages, std)
4. Derived Features (heat index, dew point, pressure change rate)
5. Interaction Features (temperature × humidity)

Author: Tirth & Rahul
"""

import pandas as pd
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PROCESSED_DATA_DIR


class FeatureEngineer:
    """
    Creates advanced features from weather data for ML models.

    Why Feature Engineering Matters:
    - Raw weather variables alone give ~75% accuracy
    - With engineered features, models can reach ~90%+ accuracy
    - Lag features capture temporal dependencies
    - Cyclical encoding prevents the model from thinking Dec 31
      and Jan 1 are far apart
    """

    def __init__(self):
        self.feature_names = []

    def add_temporal_features(self, df, date_col='date'):
        """
        Create cyclical temporal features from dates.

        Why cyclical encoding?
        - Month 12 (Dec) and Month 1 (Jan) are adjacent, not 11 apart
        - sin/cos encoding preserves this circular relationship
        - This significantly improves seasonal weather prediction
        """
        df = df.copy()

        if date_col not in df.columns:
            print(f"[WARNING] Date column '{date_col}' not found")
            return df

        df[date_col] = pd.to_datetime(df[date_col])

        # Day of year (1-366)
        df['day_of_year'] = df[date_col].dt.dayofyear
        df['day_of_year_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365.25)
        df['day_of_year_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365.25)

        # Month (1-12)
        df['month'] = df[date_col].dt.month
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

        # Day of week (0-6)
        df['day_of_week'] = df[date_col].dt.dayofweek
        df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)

        # Week of year
        df['week_of_year'] = df[date_col].dt.isocalendar().week.astype(int)

        # Season (Indian meteorological seasons)
        # Winter: Jan-Feb, Summer: Mar-May, Monsoon: Jun-Sep, Post-Monsoon: Oct-Dec
        season_map = {
            1: 0, 2: 0,          # Winter
            3: 1, 4: 1, 5: 1,    # Summer (Pre-Monsoon)
            6: 2, 7: 2, 8: 2, 9: 2,  # Monsoon
            10: 3, 11: 3, 12: 3  # Post-Monsoon
        }
        df['season'] = df['month'].map(season_map)
        df['is_monsoon'] = (df['month'].isin([6, 7, 8, 9])).astype(int)

        # Year (for trend analysis)
        df['year'] = df[date_col].dt.year

        print(f"[FEATURES] Added {10} temporal features")
        return df

    def add_lag_features(self, df, columns=None, lags=None, group_col='city'):
        """
        Create lag features - past values as predictors.

        Why lags?
        - Yesterday's temperature is the best predictor of today's
        - Pressure changes over 24-48h indicate incoming weather systems
        - Rainfall patterns often persist for multiple days
        """
        df = df.copy()

        if columns is None:
            columns = [c for c in ['temperature_2m_mean', 'precipitation_sum',
                                    'wind_speed_10m_max', 'temperature_2m_max',
                                    'temperature_2m_min']
                       if c in df.columns]

        if lags is None:
            lags = [1, 2, 3, 7]  # 1-day, 2-day, 3-day, 7-day lookback

        count = 0
        for col in columns:
            for lag in lags:
                new_col = f"{col}_lag_{lag}d"
                df[new_col] = df.groupby(group_col)[col].shift(lag)
                count += 1

        print(f"[FEATURES] Added {count} lag features")
        return df

    def add_rolling_features(self, df, columns=None, windows=None, group_col='city'):
        """
        Create rolling window statistics.

        Why rolling stats?
        - Moving averages smooth out daily noise
        - Rolling std captures weather volatility/instability
        - A sudden increase in std often precedes severe weather
        """
        df = df.copy()

        if columns is None:
            columns = [c for c in ['temperature_2m_mean', 'precipitation_sum',
                                    'wind_speed_10m_max']
                       if c in df.columns]

        if windows is None:
            windows = [3, 7, 14]  # 3-day, 7-day, 14-day windows

        count = 0
        for col in columns:
            for window in windows:
                # Rolling mean
                df[f"{col}_rmean_{window}d"] = (
                    df.groupby(group_col)[col]
                    .transform(lambda x: x.rolling(window, min_periods=1).mean())
                )

                # Rolling standard deviation
                df[f"{col}_rstd_{window}d"] = (
                    df.groupby(group_col)[col]
                    .transform(lambda x: x.rolling(window, min_periods=1).std())
                )

                # Rolling max
                df[f"{col}_rmax_{window}d"] = (
                    df.groupby(group_col)[col]
                    .transform(lambda x: x.rolling(window, min_periods=1).max())
                )
                count += 3

        print(f"[FEATURES] Added {count} rolling statistics features")
        return df

    def add_derived_features(self, df):
        """
        Create physically meaningful derived features.

        These features encode domain knowledge about meteorology:
        - Temperature range indicates atmospheric stability
        - Pressure change rate indicates incoming weather fronts
        - Heat index accounts for humidity making heat feel worse
        """
        df = df.copy()
        count = 0

        # ---- Temperature Range (Daily) ----
        if 'temperature_2m_max' in df.columns and 'temperature_2m_min' in df.columns:
            df['temp_range'] = df['temperature_2m_max'] - df['temperature_2m_min']
            count += 1

        # ---- Temperature Change Rate ----
        if 'temperature_2m_mean' in df.columns:
            df['temp_change_1d'] = df.groupby('city')['temperature_2m_mean'].diff(1)
            df['temp_change_3d'] = df.groupby('city')['temperature_2m_mean'].diff(3)
            count += 2

        # ---- Precipitation Intensity ----
        if 'precipitation_sum' in df.columns and 'precipitation_hours' in df.columns:
            df['precip_intensity'] = np.where(
                df['precipitation_hours'] > 0,
                df['precipitation_sum'] / df['precipitation_hours'],
                0
            )
            count += 1

        # ---- Wind Gust Ratio ----
        if 'wind_gusts_10m_max' in df.columns and 'wind_speed_10m_max' in df.columns:
            df['wind_gust_ratio'] = np.where(
                df['wind_speed_10m_max'] > 0,
                df['wind_gusts_10m_max'] / df['wind_speed_10m_max'],
                1
            )
            count += 1

        # ---- Apparent Temperature Difference ----
        if 'apparent_temperature_max' in df.columns and 'temperature_2m_max' in df.columns:
            df['feels_like_diff'] = df['apparent_temperature_max'] - df['temperature_2m_max']
            count += 1

        # ---- Evapotranspiration Rate ----
        if 'et0_fao_evapotranspiration' in df.columns and 'temperature_2m_mean' in df.columns:
            df['et0_per_degree'] = np.where(
                df['temperature_2m_mean'] > 0,
                df['et0_fao_evapotranspiration'] / df['temperature_2m_mean'],
                0
            )
            count += 1

        # ---- Cumulative Precipitation (monsoon tracking) ----
        if 'precipitation_sum' in df.columns:
            df['precip_cumsum_7d'] = (
                df.groupby('city')['precipitation_sum']
                .transform(lambda x: x.rolling(7, min_periods=1).sum())
            )
            df['precip_cumsum_30d'] = (
                df.groupby('city')['precipitation_sum']
                .transform(lambda x: x.rolling(30, min_periods=1).sum())
            )
            count += 2

        # ---- Is Extreme Day Flag ----
        if 'temperature_2m_max' in df.columns and 'precipitation_sum' in df.columns:
            df['is_extreme_heat'] = (df['temperature_2m_max'] > 42).astype(int)
            df['is_heavy_rain'] = (df['precipitation_sum'] > 64.5).astype(int)
            count += 2

        print(f"[FEATURES] Added {count} derived features")
        return df

    def run_full_pipeline(self, df, date_col='date'):
        """
        Run the complete feature engineering pipeline.

        Returns:
        --------
        pd.DataFrame : Data with all engineered features
        """
        print("\n" + "=" * 70)
        print("WEATHERGUARD AI - FEATURE ENGINEERING PIPELINE")
        print("=" * 70)
        print(f"  Input shape: {df.shape}")

        # Step 1: Temporal features
        df = self.add_temporal_features(df, date_col)

        # Step 2: Lag features
        df = self.add_lag_features(df)

        # Step 3: Rolling statistics
        df = self.add_rolling_features(df)

        # Step 4: Derived features
        df = self.add_derived_features(df)

        # Drop rows with NaN from lag/rolling features (first few rows per city)
        initial_len = len(df)
        df = df.dropna()
        dropped = initial_len - len(df)

        print(f"\n  Output shape: {df.shape}")
        print(f"  Total features: {len(df.columns)}")
        print(f"  Rows dropped (lag NaN): {dropped}")

        # Save feature-engineered data
        os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
        output_path = os.path.join(PROCESSED_DATA_DIR, "featured_daily_data.csv")
        df.to_csv(output_path, index=False)
        print(f"\n[SAVED] Feature-engineered data: {output_path}")

        # Store feature names (for model training)
        exclude = ['date', 'datetime', 'city', 'state', 'weather_description',
                   'severity', 'is_rainy']
        self.feature_names = [c for c in df.select_dtypes(include=[np.number]).columns
                              if c not in exclude]

        print(f"[FEATURES] {len(self.feature_names)} numeric features available for modeling")
        print("=" * 70)

        return df
