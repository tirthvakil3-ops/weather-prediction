"""
WeatherGuard AI - Utility Functions
=====================================
Common utility functions used across the project.

Author: Tirth & Rahul
"""

import os
import sys
import json
import hashlib
from datetime import datetime, timedelta


def get_project_root():
    """Get the absolute path to the project root directory."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ensure_dir(path):
    """Create directory if it doesn't exist."""
    os.makedirs(path, exist_ok=True)
    return path


def get_wind_direction_label(degrees):
    """
    Convert wind direction degrees to compass label.

    Parameters:
    -----------
    degrees : float
        Wind direction in degrees (0-360)

    Returns:
    --------
    str : Compass direction (N, NE, E, SE, S, SW, W, NW)
    """
    if degrees is None:
        return "N/A"

    directions = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE',
                  'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW']
    index = round(degrees / 22.5) % 16
    return directions[index]


def calculate_heat_index(temperature_c, humidity_pct):
    """
    Calculate the Heat Index (feels-like temperature).

    Uses the Rothfusz regression equation (NWS standard).

    Parameters:
    -----------
    temperature_c : float
        Temperature in Celsius
    humidity_pct : float
        Relative humidity as percentage (0-100)

    Returns:
    --------
    float : Heat index in Celsius
    """
    # Convert to Fahrenheit for the equation
    T = temperature_c * 9 / 5 + 32
    RH = humidity_pct

    if T < 80:
        # Simple formula for lower temperatures
        HI = 0.5 * (T + 61.0 + ((T - 68.0) * 1.2) + (RH * 0.094))
    else:
        # Rothfusz regression
        HI = (-42.379 + 2.04901523 * T + 10.14333127 * RH
               - 0.22475541 * T * RH - 6.83783e-3 * T**2
               - 5.481717e-2 * RH**2 + 1.22874e-3 * T**2 * RH
               + 8.5282e-4 * T * RH**2 - 1.99e-6 * T**2 * RH**2)

        # Adjustments
        if RH < 13 and 80 <= T <= 112:
            HI -= ((13 - RH) / 4) * ((17 - abs(T - 95)) / 17) ** 0.5
        elif RH > 85 and 80 <= T <= 87:
            HI += ((RH - 85) / 10) * ((87 - T) / 5)

    # Convert back to Celsius
    return (HI - 32) * 5 / 9


def calculate_dew_point(temperature_c, humidity_pct):
    """
    Calculate dew point temperature using Magnus formula.

    Parameters:
    -----------
    temperature_c : float
        Temperature in Celsius
    humidity_pct : float
        Relative humidity (0-100)

    Returns:
    --------
    float : Dew point in Celsius
    """
    import math

    a = 17.27
    b = 237.7

    alpha = ((a * temperature_c) / (b + temperature_c)) + math.log(humidity_pct / 100.0)
    dew_point = (b * alpha) / (a - alpha)

    return round(dew_point, 2)


def format_timestamp(dt=None, fmt="%Y-%m-%d %H:%M:%S IST"):
    """Format datetime object as Indian Standard Time string."""
    if dt is None:
        dt = datetime.now()
    return dt.strftime(fmt)


def safe_divide(numerator, denominator, default=0):
    """Safe division that returns default instead of raising ZeroDivisionError."""
    try:
        return numerator / denominator if denominator != 0 else default
    except (TypeError, ZeroDivisionError):
        return default


def log_message(message, level="INFO"):
    """Simple logging utility."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] [{level}] {message}")
