"""
WeatherGuard AI - Test Suite
==============================
Unit tests for preprocessor, alert engine, and API routes.

Run: python -m pytest tests/ -v
"""

import pytest
import sys
import os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.alert_engine import AlertEngine
from src.preprocessor import WeatherPreprocessor
from src.feature_engine import FeatureEngineer


# ============================================================
# ALERT ENGINE TESTS
# ============================================================
class TestAlertEngine:
    """Tests for the personalized alert engine."""

    def setup_method(self):
        self.engine = AlertEngine()

    def test_no_alert_normal_conditions(self):
        """Normal weather should produce no alerts."""
        weather = {'temperature_max': 30, 'precipitation': 0, 'wind_speed': 10}
        alerts = self.engine.generate_alerts(weather, "Delhi")
        assert len(alerts) == 0

    def test_heavy_rain_yellow_alert(self):
        """Rain between 64.5-115.5mm should trigger yellow alert."""
        alert = self.engine.check_alert('heavy_rain', 80.0, 'Mumbai')
        assert alert is not None
        assert alert['severity'] == 'yellow'

    def test_heavy_rain_red_alert(self):
        """Rain > 204.5mm should trigger red alert."""
        alert = self.engine.check_alert('heavy_rain', 250.0, 'Mumbai')
        assert alert is not None
        assert alert['severity'] == 'red'

    def test_heatwave_alert(self):
        """Temperature > 43°C should trigger orange alert."""
        alert = self.engine.check_alert('temperature_high', 44.0, 'Ahmedabad')
        assert alert is not None
        assert alert['severity'] == 'orange'

    def test_extreme_heat_alert(self):
        """Temperature > 46°C should trigger red alert."""
        alert = self.engine.check_alert('temperature_high', 48.0, 'Jaipur')
        assert alert is not None
        assert alert['severity'] == 'red'

    def test_cold_wave_alert(self):
        """Temperature < 4°C should trigger orange cold alert."""
        alert = self.engine.check_alert('temperature_low', 2.0, 'Delhi')
        assert alert is not None
        assert alert['severity'] == 'orange'

    def test_storm_wind_alert(self):
        """Wind > 70 km/h should trigger orange alert."""
        alert = self.engine.check_alert('wind_speed', 80.0, 'Chennai')
        assert alert is not None
        assert alert['severity'] == 'orange'

    def test_cyclone_wind_alert(self):
        """Wind > 100 km/h should trigger red alert."""
        alert = self.engine.check_alert('wind_speed', 120.0, 'Kolkata')
        assert alert is not None
        assert alert['severity'] == 'red'

    def test_multiple_alerts_sorted(self):
        """Multiple alerts should be sorted by severity (highest first)."""
        weather = {
            'temperature_max': 47,   # Red
            'precipitation': 80,     # Yellow
            'wind_speed': 75,        # Orange
        }
        alerts = self.engine.generate_alerts(weather, "Delhi")
        assert len(alerts) >= 2
        # Check sorted by severity
        for i in range(len(alerts) - 1):
            assert alerts[i]['severity_level'] >= alerts[i+1]['severity_level']

    def test_alert_message_contains_city(self):
        """Alert messages should contain the city name."""
        alert = self.engine.check_alert('heavy_rain', 250.0, 'Ahmedabad')
        assert 'Ahmedabad' in alert['message']

    def test_overall_status_green(self):
        """No alerts should return green status."""
        status = self.engine.get_overall_status([])
        assert status['color'] == 'green'
        assert status['level'] == 0

    def test_recommendations_generated(self):
        """Alerts should produce safety recommendations."""
        weather = {'temperature_max': 45, 'precipitation': 100}
        alerts = self.engine.generate_alerts(weather, "Delhi")
        recs = self.engine.generate_recommendations(alerts)
        assert len(recs) > 0

    def test_fog_alert(self):
        """Low visibility should trigger fog alert."""
        alert = self.engine.check_alert('visibility', 300, 'Delhi')
        assert alert is not None
        assert alert['severity'] == 'orange'


# ============================================================
# PREPROCESSOR TESTS
# ============================================================
class TestPreprocessor:
    """Tests for the data preprocessing pipeline."""

    def setup_method(self):
        self.preprocessor = WeatherPreprocessor()

    def _create_sample_df(self, n=100):
        """Create a realistic test DataFrame."""
        np.random.seed(42)
        dates = pd.date_range('2023-01-01', periods=n, freq='D')
        return pd.DataFrame({
            'date': dates,
            'temperature_2m_max': np.random.uniform(20, 45, n),
            'temperature_2m_min': np.random.uniform(10, 30, n),
            'temperature_2m_mean': np.random.uniform(15, 37, n),
            'precipitation_sum': np.random.exponential(5, n),
            'precipitation_hours': np.random.randint(0, 12, n),
            'wind_speed_10m_max': np.random.uniform(5, 50, n),
            'wind_gusts_10m_max': np.random.uniform(10, 80, n),
            'wind_direction_10m_dominant': np.random.randint(0, 360, n),
            'apparent_temperature_max': np.random.uniform(22, 48, n),
            'apparent_temperature_min': np.random.uniform(8, 28, n),
            'et0_fao_evapotranspiration': np.random.uniform(1, 8, n),
            'city': np.random.choice(['Delhi', 'Mumbai', 'Bangalore'], n),
            'state': 'Test',
            'latitude': 28.61,
            'longitude': 77.21,
        })

    def test_clean_removes_impossible_temps(self):
        """Cleaning should remove temperature > 55°C."""
        df = self._create_sample_df()
        df.loc[5, 'temperature_2m_max'] = 60  # Impossible
        cleaned = self.preprocessor.clean_data(df, "daily")
        # Should be NaN-filled or removed, not 60
        assert cleaned['temperature_2m_max'].max() <= 55

    def test_clean_handles_missing_values(self):
        """Cleaning should fill missing values."""
        df = self._create_sample_df()
        df.loc[10:15, 'temperature_2m_max'] = np.nan
        cleaned = self.preprocessor.clean_data(df, "daily")
        assert cleaned['temperature_2m_max'].isnull().sum() == 0

    def test_severity_labels_created(self):
        """Severity labels should be added with values 0-3."""
        df = self._create_sample_df()
        df = self.preprocessor.create_severity_labels(df, "daily")
        assert 'severity' in df.columns
        assert df['severity'].min() >= 0
        assert df['severity'].max() <= 3

    def test_rain_labels_created(self):
        """Binary rain labels should be added."""
        df = self._create_sample_df()
        df = self.preprocessor.create_rain_labels(df)
        assert 'is_rainy' in df.columns
        assert set(df['is_rainy'].unique()).issubset({0, 1})

    def test_data_split_sizes(self):
        """Data split should produce correct proportions."""
        df = self._create_sample_df(1000)
        df['target'] = np.random.uniform(0, 1, 1000)
        split = self.preprocessor.split_data(df, 'target', test_size=0.15,
                                              val_size=0.15, time_aware=False)
        total = len(split['X_train']) + len(split['X_val']) + len(split['X_test'])
        assert total == 1000


# ============================================================
# FEATURE ENGINEERING TESTS
# ============================================================
class TestFeatureEngineer:
    """Tests for the feature engineering pipeline."""

    def setup_method(self):
        self.engineer = FeatureEngineer()

    def _create_sample_df(self, n=200):
        np.random.seed(42)
        dates = pd.date_range('2023-01-01', periods=n, freq='D')
        return pd.DataFrame({
            'date': dates,
            'temperature_2m_mean': np.random.uniform(15, 40, n),
            'temperature_2m_max': np.random.uniform(20, 45, n),
            'temperature_2m_min': np.random.uniform(10, 30, n),
            'precipitation_sum': np.random.exponential(5, n),
            'precipitation_hours': np.random.randint(0, 12, n),
            'wind_speed_10m_max': np.random.uniform(5, 50, n),
            'wind_gusts_10m_max': np.random.uniform(10, 80, n),
            'apparent_temperature_max': np.random.uniform(22, 48, n),
            'et0_fao_evapotranspiration': np.random.uniform(1, 8, n),
            'city': np.random.choice(['Delhi', 'Mumbai'], n),
        })

    def test_temporal_features_added(self):
        """Temporal features (sin/cos month, season) should be added."""
        df = self._create_sample_df()
        result = self.engineer.add_temporal_features(df, 'date')
        assert 'month_sin' in result.columns
        assert 'month_cos' in result.columns
        assert 'is_monsoon' in result.columns
        assert 'season' in result.columns

    def test_cyclical_encoding_range(self):
        """Sin/cos values should be in [-1, 1]."""
        df = self._create_sample_df()
        result = self.engineer.add_temporal_features(df, 'date')
        assert result['month_sin'].min() >= -1
        assert result['month_sin'].max() <= 1

    def test_lag_features_added(self):
        """Lag features should be added with correct names."""
        df = self._create_sample_df()
        result = self.engineer.add_lag_features(df)
        lag_cols = [c for c in result.columns if '_lag_' in c]
        assert len(lag_cols) > 0

    def test_rolling_features_added(self):
        """Rolling stats should be added."""
        df = self._create_sample_df()
        result = self.engineer.add_rolling_features(df)
        rolling_cols = [c for c in result.columns if '_rmean_' in c or '_rstd_' in c]
        assert len(rolling_cols) > 0

    def test_derived_features_added(self):
        """Derived features like temp_range should be created."""
        df = self._create_sample_df()
        result = self.engineer.add_derived_features(df)
        assert 'temp_range' in result.columns

    def test_monsoon_flag_correct(self):
        """June-Sep should be flagged as monsoon."""
        df = self._create_sample_df()
        result = self.engineer.add_temporal_features(df, 'date')
        monsoon_months = result[result['month'].isin([6, 7, 8, 9])]
        assert monsoon_months['is_monsoon'].all() == True


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
