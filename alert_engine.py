"""
WeatherGuard AI - Personalized Alert Engine
=============================================
Generates location-based, threshold-aware weather alerts using
both rule-based logic and ML model predictions.

Alert Levels (following IMD color-coding):
- GREEN  : No significant weather expected
- YELLOW : Watch - weather may change
- ORANGE : Alert - be prepared for adverse weather
- RED    : Warning - take action immediately

Author: Tirth & Rahul
"""

import os
import sys
import json
import sqlite3
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ALERT_THRESHOLDS, CITIES, WMO_WEATHER_CODES


class AlertEngine:
    """
    Generates personalized weather alerts based on:
    1. Rule-based thresholds (IMD standards)
    2. ML model predictions (from trained models)
    3. User preferences (city, custom thresholds)

    How it works:
    - Checks current/predicted weather against IMD thresholds
    - Assigns color-coded severity (Green/Yellow/Orange/Red)
    - Generates human-readable alert messages with recommendations
    - Personalizes based on user's selected city and preferences
    """

    SEVERITY_COLORS = {
        'green': {'level': 0, 'label': 'No Warning', 'emoji': '🟢'},
        'yellow': {'level': 1, 'label': 'Watch', 'emoji': '🟡'},
        'orange': {'level': 2, 'label': 'Alert', 'emoji': '🟠'},
        'red': {'level': 3, 'label': 'Warning', 'emoji': '🔴'},
    }

    # Pre-defined alert message templates (real IMD-style alerts)
    ALERT_TEMPLATES = {
        'heavy_rain': {
            'yellow': "Moderate rainfall ({value:.1f} mm) expected in {city}. Carry an umbrella.",
            'orange': "Heavy rainfall ({value:.1f} mm) expected in {city} within 24 hours. Avoid waterlogged areas.",
            'red': "EXTREMELY HEAVY RAINFALL ({value:.1f} mm) predicted in {city}. Risk of flooding. Stay indoors and follow official advisories.",
        },
        'temperature_high': {
            'yellow': "High temperature ({value:.1f}°C) expected in {city}. Stay hydrated.",
            'orange': "Severe heatwave ({value:.1f}°C) expected in {city}. Avoid outdoor activities during afternoon hours.",
            'red': "EXTREME HEATWAVE ({value:.1f}°C) in {city}. Dangerous conditions. Stay indoors, drink water frequently.",
        },
        'temperature_low': {
            'yellow': "Cold wave ({value:.1f}°C) expected in {city}. Wear warm clothing.",
            'orange': "Severe cold wave ({value:.1f}°C) in {city}. Risk of hypothermia for vulnerable populations.",
            'red': "EXTREME COLD ({value:.1f}°C) in {city}. Frost/ice risk. Protect crops and stay warm.",
        },
        'wind_speed': {
            'yellow': "Strong winds ({value:.1f} km/h) expected in {city}. Secure loose objects.",
            'orange': "Storm warning ({value:.1f} km/h winds) in {city}. Avoid travel if possible.",
            'red': "CYCLONE WARNING ({value:.1f} km/h winds) in {city}. Evacuate if advised. Follow NDMA guidelines.",
        },
        'visibility': {
            'yellow': "Moderate fog (visibility: {value:.0f}m) in {city}. Drive with fog lights.",
            'orange': "Dense fog (visibility: {value:.0f}m) in {city}. Avoid highway travel.",
            'red': "VERY DENSE FOG (visibility: {value:.0f}m) in {city}. All travel highly dangerous.",
        },
    }

    def __init__(self, custom_thresholds=None):
        """
        Initialize the alert engine.

        Parameters:
        -----------
        custom_thresholds : dict, optional
            Override default IMD thresholds with user-defined values
        """
        self.thresholds = custom_thresholds or ALERT_THRESHOLDS

    def check_alert(self, category, value, city="Unknown"):
        """
        Check a single weather parameter against thresholds.

        Parameters:
        -----------
        category : str
            Alert category (e.g., 'heavy_rain', 'temperature_high')
        value : float
            The current or predicted weather value
        city : str
            City name for personalized message

        Returns:
        --------
        dict : Alert details or None if no alert triggered
        """
        if category not in self.thresholds:
            return None

        thresholds = self.thresholds[category]

        # Determine severity level
        # For low thresholds (cold, visibility), lower values = worse
        invert = category in ['temperature_low', 'visibility']

        severity = 'green'
        if invert:
            if value <= thresholds.get('red', float('-inf')):
                severity = 'red'
            elif value <= thresholds.get('orange', float('-inf')):
                severity = 'orange'
            elif value <= thresholds.get('yellow', float('-inf')):
                severity = 'yellow'
        else:
            if value >= thresholds.get('red', float('inf')):
                severity = 'red'
            elif value >= thresholds.get('orange', float('inf')):
                severity = 'orange'
            elif value >= thresholds.get('yellow', float('inf')):
                severity = 'yellow'

        if severity == 'green':
            return None  # No alert needed

        # Generate alert message
        templates = self.ALERT_TEMPLATES.get(category, {})
        message = templates.get(severity, f"{category} alert: {value} in {city}")
        message = message.format(value=value, city=city)

        alert = {
            'category': category,
            'severity': severity,
            'severity_level': self.SEVERITY_COLORS[severity]['level'],
            'severity_label': self.SEVERITY_COLORS[severity]['label'],
            'emoji': self.SEVERITY_COLORS[severity]['emoji'],
            'message': message,
            'value': value,
            'threshold': thresholds[severity],
            'city': city,
            'timestamp': datetime.now().isoformat(),
            'valid_until': (datetime.now() + timedelta(hours=24)).isoformat(),
        }

        return alert

    def generate_alerts(self, weather_data, city="Unknown"):
        """
        Generate all applicable alerts for given weather conditions.

        Parameters:
        -----------
        weather_data : dict
            Dictionary containing weather parameters:
            {
                'temperature_max': 44.5,
                'temperature_min': 28.0,
                'precipitation': 120.0,
                'wind_speed': 75.0,
                'visibility': 300,
            }
        city : str
            City name

        Returns:
        --------
        list : List of alert dictionaries, sorted by severity (highest first)
        """
        alerts = []

        # Check each weather parameter
        param_mapping = {
            'temperature_max': 'temperature_high',
            'temperature_min': 'temperature_low',
            'precipitation': 'heavy_rain',
            'wind_speed': 'wind_speed',
            'visibility': 'visibility',
        }

        for param, category in param_mapping.items():
            if param in weather_data and weather_data[param] is not None:
                alert = self.check_alert(category, weather_data[param], city)
                if alert:
                    alerts.append(alert)

        # Also check ML prediction if provided
        if 'predicted_severity' in weather_data:
            severity_level = weather_data['predicted_severity']
            if severity_level >= 2:  # Warning or Severe
                severity = 'red' if severity_level >= 3 else 'orange'
                alerts.append({
                    'category': 'ml_prediction',
                    'severity': severity,
                    'severity_level': self.SEVERITY_COLORS[severity]['level'],
                    'severity_label': self.SEVERITY_COLORS[severity]['label'],
                    'emoji': self.SEVERITY_COLORS[severity]['emoji'],
                    'message': f"AI model predicts {'severe' if severity_level >= 3 else 'adverse'} "
                               f"weather conditions in {city}. Take precautions.",
                    'value': severity_level,
                    'city': city,
                    'timestamp': datetime.now().isoformat(),
                    'valid_until': (datetime.now() + timedelta(hours=24)).isoformat(),
                })

        # Sort by severity (highest first)
        alerts.sort(key=lambda x: x['severity_level'], reverse=True)

        return alerts

    def generate_recommendations(self, alerts):
        """
        Generate actionable recommendations based on active alerts.

        Returns a list of human-readable safety tips specific to the
        current weather conditions.
        """
        recommendations = []

        for alert in alerts:
            category = alert['category']
            severity = alert['severity']

            if category == 'heavy_rain':
                recommendations.append("🌧️ Keep emergency supplies ready including flashlight and first-aid kit")
                if severity in ['orange', 'red']:
                    recommendations.append("🚫 Avoid crossing flooded roads or bridges")
                    recommendations.append("📱 Save emergency numbers: NDRF (011-26107953)")

            elif category == 'temperature_high':
                recommendations.append("💧 Drink at least 3-4 liters of water throughout the day")
                recommendations.append("🕐 Avoid outdoor work between 12 PM - 4 PM")
                if severity == 'red':
                    recommendations.append("🏥 Watch for heat stroke symptoms: dizziness, nausea, rapid pulse")

            elif category == 'temperature_low':
                recommendations.append("🧥 Wear multiple layers of warm clothing")
                if severity in ['orange', 'red']:
                    recommendations.append("🔥 Ensure adequate room heating, especially for elderly and children")

            elif category == 'wind_speed':
                recommendations.append("🏠 Secure outdoor furniture and loose objects")
                if severity in ['orange', 'red']:
                    recommendations.append("🚗 Avoid driving large vehicles and two-wheelers")
                    recommendations.append("🏗️ Stay away from construction sites and billboards")

            elif category == 'visibility':
                recommendations.append("🚗 Use fog lights and maintain safe following distance")
                if severity in ['orange', 'red']:
                    recommendations.append("✈️ Check flight/train status before traveling")

        # Remove duplicates while preserving order
        seen = set()
        unique_recommendations = []
        for rec in recommendations:
            if rec not in seen:
                seen.add(rec)
                unique_recommendations.append(rec)

        return unique_recommendations

    def get_overall_status(self, alerts):
        """
        Get the overall weather status based on all active alerts.

        Returns:
        --------
        dict : Overall status with color, label, and summary
        """
        if not alerts:
            return {
                'color': 'green',
                'level': 0,
                'label': 'All Clear',
                'emoji': '🟢',
                'summary': 'No weather warnings. Conditions are safe.',
            }

        # Overall status is determined by the most severe alert
        worst = alerts[0]  # Already sorted by severity
        return {
            'color': worst['severity'],
            'level': worst['severity_level'],
            'label': worst['severity_label'],
            'emoji': worst['emoji'],
            'summary': f"{len(alerts)} active alert(s). Highest: {worst['severity_label']}",
            'alert_count': len(alerts),
        }


class UserPreferenceManager:
    """
    Manages user alert preferences in SQLite database.

    Users can customize:
    - Preferred city for alerts
    - Custom alert thresholds
    - Notification preferences
    """

    def __init__(self, db_path):
        self.db_path = db_path
        self.init_db()

    def init_db(self):
        """Initialize the SQLite database with required tables."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                city TEXT NOT NULL DEFAULT 'Delhi',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS alert_preferences (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                category TEXT NOT NULL,
                yellow_threshold REAL,
                orange_threshold REAL,
                red_threshold REAL,
                enabled INTEGER DEFAULT 1,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS alert_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                city TEXT NOT NULL,
                category TEXT NOT NULL,
                severity TEXT NOT NULL,
                message TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS weather_cache (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                city TEXT NOT NULL,
                data_json TEXT NOT NULL,
                fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.commit()
        conn.close()

    def save_user(self, username, city):
        """Save or update a user's preferred city."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT OR REPLACE INTO users (username, city) VALUES (?, ?)",
            (username, city)
        )
        conn.commit()
        conn.close()

    def log_alert(self, city, category, severity, message, user_id=None):
        """Log an alert to the database for history tracking."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO alert_log (user_id, city, category, severity, message) VALUES (?, ?, ?, ?, ?)",
            (user_id, city, category, severity, message)
        )
        conn.commit()
        conn.close()

    def get_alert_history(self, city=None, limit=50):
        """Get recent alert history, optionally filtered by city."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        if city:
            cursor.execute(
                "SELECT * FROM alert_log WHERE city = ? ORDER BY created_at DESC LIMIT ?",
                (city, limit)
            )
        else:
            cursor.execute(
                "SELECT * FROM alert_log ORDER BY created_at DESC LIMIT ?",
                (limit,)
            )
        rows = cursor.fetchall()
        conn.close()
        return rows
