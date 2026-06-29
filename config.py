"""
WeatherGuard AI - Configuration File
=====================================
Central configuration for all project settings including
city coordinates, API endpoints, model parameters, and alert thresholds.
"""

import os

# ============================================================
# PROJECT PATHS
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
MODELS_DIR = os.path.join(DATA_DIR, "models")

# ============================================================
# INDIAN CITIES WITH REAL COORDINATES
# ============================================================
CITIES = {
    "Delhi": {"lat": 28.6139, "lon": 77.2090, "state": "Delhi"},
    "Mumbai": {"lat": 19.0760, "lon": 72.8777, "state": "Maharashtra"},
    "Bangalore": {"lat": 12.9716, "lon": 77.5946, "state": "Karnataka"},
    "Chennai": {"lat": 13.0827, "lon": 80.2707, "state": "Tamil Nadu"},
    "Kolkata": {"lat": 22.5726, "lon": 88.3639, "state": "West Bengal"},
    "Hyderabad": {"lat": 17.3850, "lon": 78.4867, "state": "Telangana"},
    "Ahmedabad": {"lat": 23.0225, "lon": 72.5714, "state": "Gujarat"},
    "Pune": {"lat": 18.5204, "lon": 73.8567, "state": "Maharashtra"},
    "Jaipur": {"lat": 26.9124, "lon": 75.7873, "state": "Rajasthan"},
    "Lucknow": {"lat": 26.8467, "lon": 80.9462, "state": "Uttar Pradesh"},
}

# ============================================================
# OPEN-METEO API (Free, No API Key Required)
# ============================================================
OPEN_METEO_HISTORICAL_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# Variables to fetch from Open-Meteo (real meteorological parameters)
HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "apparent_temperature",
    "precipitation",
    "rain",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "visibility",
    "weather_code",
]

DAILY_VARIABLES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "apparent_temperature_max",
    "apparent_temperature_min",
    "precipitation_sum",
    "rain_sum",
    "precipitation_hours",
    "wind_speed_10m_max",
    "wind_gusts_10m_max",
    "wind_direction_10m_dominant",
    "et0_fao_evapotranspiration",
]

# ============================================================
# DATA COLLECTION SETTINGS
# ============================================================
# Historical data range for training (3 years of real data)
HISTORICAL_START_DATE = "2021-01-01"
HISTORICAL_END_DATE = "2024-12-31"

# ============================================================
# MOSDAC SETTINGS
# ============================================================
MOSDAC_DATASETS = {
    "SST": "3RIMG_L2B_SST",       # Sea Surface Temperature
    "HEM": "3RIMG_L2B_HEM",       # Hydro-Estimator Rainfall
    "CMK": "3RIMG_L2B_CMK",       # Cloud Mask
    "OLR": "3RIMG_L2B_OLR",       # Outgoing Longwave Radiation
    "UTH": "3RIMG_L2B_UTH",       # Upper Tropospheric Humidity
}

# ============================================================
# MODEL PARAMETERS
# ============================================================
MODEL_CONFIG = {
    "test_size": 0.15,
    "validation_size": 0.15,
    "random_state": 42,
    "n_splits_cv": 5,  # 5-fold time-series cross-validation

    # Random Forest parameters
    "rf_params": {
        "n_estimators": 200,
        "max_depth": 20,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "random_state": 42,
        "n_jobs": -1,
    },

    # Gradient Boosting parameters
    "gb_params": {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.1,
        "min_samples_split": 5,
        "random_state": 42,
    },

    # LSTM parameters
    "lstm_params": {
        "sequence_length": 24,  # 24 hours lookback
        "units": 64,
        "dropout": 0.2,
        "epochs": 50,
        "batch_size": 32,
    },
}

# ============================================================
# ALERT THRESHOLDS (Based on IMD standards)
# ============================================================
ALERT_THRESHOLDS = {
    "heavy_rain": {
        "yellow": 64.5,    # mm/day - Heavy Rain
        "orange": 115.5,   # mm/day - Very Heavy Rain
        "red": 204.5,      # mm/day - Extremely Heavy Rain
    },
    "temperature_high": {
        "yellow": 40.0,    # °C - Heat Alert
        "orange": 43.0,    # °C - Severe Heat
        "red": 46.0,       # °C - Extreme Heat
    },
    "temperature_low": {
        "yellow": 10.0,    # °C - Cold Alert
        "orange": 4.0,     # °C - Severe Cold
        "red": 0.0,        # °C - Extreme Cold / Frost
    },
    "wind_speed": {
        "yellow": 40.0,    # km/h - Strong Wind
        "orange": 70.0,    # km/h - Storm Warning
        "red": 100.0,      # km/h - Cyclone Warning
    },
    "rain_probability": {
        "yellow": 60.0,    # % - Likely Rain
        "orange": 80.0,    # % - Heavy Rain Likely
        "red": 95.0,       # % - Almost Certain Heavy Rain
    },
    "visibility": {
        "yellow": 1000,    # meters - Moderate Fog
        "orange": 500,     # meters - Dense Fog
        "red": 200,        # meters - Very Dense Fog
    },
}

# WMO Weather Codes mapping (used by Open-Meteo)
WMO_WEATHER_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}

# ============================================================
# FLASK SETTINGS
# ============================================================
FLASK_CONFIG = {
    "SECRET_KEY": "weatherguard-ai-secret-key-2026",
    "DATABASE": os.path.join(BASE_DIR, "app", "database.db"),
    "DEBUG": True,
    "HOST": "0.0.0.0",
    "PORT": 5000,
}
