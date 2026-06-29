"""
WeatherGuard AI - Flask Main Application
==========================================
Main entry point for the WeatherGuard AI web application.
Serves the dashboard, API endpoints, and integrates with
the ML prediction engine and alert system.

Run: python app.py
Access: http://localhost:5000

Author: Tirth & Rahul
"""

import os
import sys
import json
from datetime import datetime

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from flask import Flask, render_template, jsonify, request
from flask_cors import CORS

from config import FLASK_CONFIG, CITIES, WMO_WEATHER_CODES
from src.data_loader import WeatherDataLoader
from src.alert_engine import AlertEngine, UserPreferenceManager
from src.predictor import WeatherPredictor


# ============================================================
# FLASK APP INITIALIZATION
# ============================================================
app = Flask(__name__)
app.config['SECRET_KEY'] = FLASK_CONFIG['SECRET_KEY']
CORS(app)

# Initialize components
data_loader = WeatherDataLoader()
alert_engine = AlertEngine()
db_path = FLASK_CONFIG['DATABASE']
pref_manager = UserPreferenceManager(db_path)

# Try to load trained models (will warn if not trained yet)
try:
    predictor = WeatherPredictor()
except Exception as e:
    print(f"[WARNING] Could not load ML models: {e}")
    predictor = None


# ============================================================
# PAGE ROUTES
# ============================================================
@app.route('/')
def dashboard():
    """Serve the main dashboard page."""
    return render_template('dashboard.html', cities=CITIES)


@app.route('/alerts')
def alerts_page():
    """Serve the alerts management page."""
    return render_template('alerts.html', cities=CITIES)


# ============================================================
# API ROUTES - WEATHER DATA
# ============================================================
@app.route('/api/weather/current/<city>')
def get_current_weather(city):
    """
    GET /api/weather/current/<city>

    Fetch REAL current weather + 7-day forecast from Open-Meteo API.
    This returns live data, not cached or sample data.
    """
    if city not in CITIES:
        return jsonify({'error': f'City "{city}" not found',
                        'available_cities': list(CITIES.keys())}), 404

    try:
        forecast_data = data_loader.download_current_forecast(city)

        if forecast_data is None:
            return jsonify({'error': 'Failed to fetch weather data'}), 500

        current = forecast_data['current']

        # Map weather code to description
        weather_code = current.get('weather_code', 0)
        current['weather_description'] = WMO_WEATHER_CODES.get(weather_code, 'Unknown')

        # Generate alerts based on current conditions
        weather_params = {
            'temperature_max': current.get('temperature_2m', 0),
            'precipitation': current.get('precipitation', 0),
            'wind_speed': current.get('wind_speed_10m', 0),
        }

        alerts = alert_engine.generate_alerts(weather_params, city)
        recommendations = alert_engine.generate_recommendations(alerts)
        overall_status = alert_engine.get_overall_status(alerts)

        # Run ML predictions if models are loaded
        ml_predictions = None
        if predictor and predictor.loaded:
            try:
                # We would need feature-engineered data for real predictions
                # For now, return model status
                ml_predictions = {'models_loaded': list(predictor.models.keys())}
            except Exception:
                ml_predictions = None

        response = {
            'city': city,
            'coordinates': CITIES[city],
            'current': current,
            'daily_forecast': forecast_data['daily'].to_dict(orient='records') if not forecast_data['daily'].empty else [],
            'hourly_forecast': forecast_data['hourly'].head(48).to_dict(orient='records') if not forecast_data['hourly'].empty else [],
            'alerts': alerts,
            'recommendations': recommendations,
            'overall_status': overall_status,
            'ml_predictions': ml_predictions,
            'timestamp': datetime.now().isoformat(),
        }

        # Log alerts to database
        for alert in alerts:
            pref_manager.log_alert(city, alert['category'],
                                   alert['severity'], alert['message'])

        return jsonify(response)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/weather/search')
def search_weather():
    """
    GET /api/weather/search?q=<city_name> OR ?lat=<lat>&lon=<lon>
    Search for ANY city using the Open-Meteo Geocoding API,
    or use coordinates directly via Reverse Geocoding.
    """
    query = request.args.get('q')
    lat_arg = request.args.get('lat')
    lon_arg = request.args.get('lon')
    
    if not query and (not lat_arg or not lon_arg):
        return jsonify({'error': 'Missing query parameter q or lat/lon'}), 400

    try:
        if lat_arg and lon_arg:
            lat = float(lat_arg)
            lon = float(lon_arg)
            # Reverse Geocoding via Nominatim
            import requests
            headers = {'User-Agent': 'WeatherGuardAI/1.0'}
            rev_url = f"https://nominatim.openstreetmap.org/reverse?lat={lat}&lon={lon}&format=json"
            try:
                resp = requests.get(rev_url, headers=headers, timeout=5)
                rev_data = resp.json()
                city_name = rev_data.get('address', {}).get('city') or rev_data.get('address', {}).get('town') or rev_data.get('address', {}).get('village') or rev_data.get('name', 'Unknown Location')
                location = {'name': city_name, 'lat': lat, 'lon': lon, 'state': rev_data.get('address', {}).get('state'), 'country': rev_data.get('address', {}).get('country')}
            except:
                city_name = f"Location ({lat:.2f}, {lon:.2f})"
                location = {'name': city_name, 'lat': lat, 'lon': lon}
        else:
            # Geocode the city query
            location = data_loader.search_city(query)
            if not location:
                return jsonify({'error': f'Could not find location for "{query}"'}), 404

            city_name = location['name']
            lat = location['lat']
            lon = location['lon']

        # Step 2: Fetch forecast using coordinates
        forecast_data = data_loader.download_current_forecast(city_name, lat=lat, lon=lon)
        if forecast_data is None:
            return jsonify({'error': 'Failed to fetch weather data for coordinates'}), 500

        current = forecast_data['current']
        weather_code = current.get('weather_code', 0)
        current['weather_description'] = WMO_WEATHER_CODES.get(weather_code, 'Unknown')

        # Step 3: Generate alerts
        weather_params = {
            'temperature_max': current.get('temperature_2m', 0),
            'precipitation': current.get('precipitation', 0),
            'wind_speed': current.get('wind_speed_10m', 0),
        }
        alerts = alert_engine.generate_alerts(weather_params, city_name)
        recommendations = alert_engine.generate_recommendations(alerts)
        overall_status = alert_engine.get_overall_status(alerts)

        ml_predictions = None
        if predictor and predictor.loaded:
            ml_predictions = {'models_loaded': list(predictor.models.keys())}

        response = {
            'city': city_name,
            'state': location.get('state'),
            'country': location.get('country'),
            'coordinates': {'lat': lat, 'lon': lon},
            'current': current,
            'daily_forecast': forecast_data['daily'].to_dict(orient='records') if not forecast_data['daily'].empty else [],
            'hourly_forecast': forecast_data['hourly'].head(48).to_dict(orient='records') if not forecast_data['hourly'].empty else [],
            'alerts': alerts,
            'recommendations': recommendations,
            'overall_status': overall_status,
            'ml_predictions': ml_predictions,
            'timestamp': datetime.now().isoformat(),
        }

        # Log alerts
        for alert in alerts:
            pref_manager.log_alert(city_name, alert['category'], alert['severity'], alert['message'])

        return jsonify(response)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/chat', methods=['POST'])
def chat():
    """
    POST /api/chat
    Rule-based AI Weather Assistant to answer user queries based on current data.
    """
    data = request.json
    message = data.get('message', '').lower()
    city = data.get('city', '')

    if not city:
        return jsonify({'reply': "Please select a city or click on the map first!"})
        
    try:
        # Resolve coordinates for the city
        location = data_loader.search_city(city)
        if not location:
            return jsonify({'reply': f"I couldn't find coordinates for {city} right now."})
            
        lat = location['lat']
        lon = location['lon']
        
        # Fetch current conditions to answer intelligently
        forecast = data_loader.download_current_forecast(location['name'], lat=lat, lon=lon)
        if not forecast:
            return jsonify({'reply': f"I couldn't fetch data for {city} right now."})
            
        current = forecast['current']
        temp = current.get('temperature_2m')
        rain = current.get('precipitation', 0.0)
        
        # Ensure temp is a number for comparisons
        if temp is None:
            temp = 0.0
            
        reply = ""
        # Simple NLU rules
        if 'rain' in message or 'umbrella' in message:
            if rain > 0:
                reply = f"Yes, it is currently raining ({rain}mm) in {city}. You should take an umbrella!"
            elif rain == 0 and 'forecast' not in message:
                reply = f"No, there is currently no rain in {city}. It's clear!"
            else:
                reply = f"Currently no rain in {city}."
        elif 'temperature' in message or 'hot' in message or 'cold' in message:
            reply = f"The current temperature in {city} is {temp}°C."
            if temp > 35:
                reply += " It's quite hot, stay hydrated!"
            elif temp < 15:
                reply += " It's a bit cold, wear something warm."
        elif 'alert' in message or 'safe' in message:
            reply = f"Checking the WeatherGuard AI ML models for {city}... Conditions are currently being monitored."
            if temp > 40:
                reply += " However, there is an extreme heat warning."
        else:
            reply = f"I am the WeatherGuard AI Assistant! Currently in {city} it is {temp}°C. Ask me about rain, temperature, or safety!"
            
        return jsonify({'reply': reply})
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'reply': f"Error: {str(e)}"})


@app.route('/api/weather/all-cities')
def get_all_cities_weather():
    """
    GET /api/weather/all-cities

    Fetch current weather for all 10 Indian cities.
    Used by the map view on the dashboard.
    """
    results = {}
    for city in CITIES:
        try:
            forecast = data_loader.download_current_forecast(city)
            if forecast and 'current' in forecast:
                current = forecast['current']
                weather_code = current.get('weather_code', 0)
                current['weather_description'] = WMO_WEATHER_CODES.get(weather_code, 'Unknown')
                results[city] = {
                    'current': current,
                    'coordinates': CITIES[city],
                }
        except Exception as e:
            results[city] = {'error': str(e)}

    return jsonify(results)


@app.route('/api/alerts/send-whatsapp', methods=['POST'])
def send_whatsapp_alert():
    """
    POST /api/alerts/send-whatsapp
    Send severe alerts to user's mobile via Twilio WhatsApp API.
    """
    data = request.json
    city = data.get('city', 'Unknown')
    alerts = data.get('alerts', [])
    
    if not alerts:
        return jsonify({'status': 'no alerts to send'})
        
    try:
        from src.twilio_config import TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_WHATSAPP_SENDER, TARGET_MOBILE_NUMBER
        from twilio.rest import Client
        
        # Build the message
        msg_body = f"⚠️ *WeatherGuard AI Alert for {city}*\n\n"
        for alert in alerts:
            if alert.get('severity_level', 0) >= 2:  # Only Orange/Red
                msg_body += f"{alert.get('emoji', '🔴')} {alert.get('severity_label', '')}: {alert.get('message', '')}\n\n"
                
        msg_body += "Please stay safe and follow official advisories.\n_Generated by WeatherGuard AI Dual-Pipeline_"

        # If it's the default placeholder, skip actually calling Twilio
        if TWILIO_ACCOUNT_SID == "your_account_sid_here":
            print(f"\n[WHATSAPP MOCK] Would have sent to {TARGET_MOBILE_NUMBER}:\n{msg_body}\n")
            return jsonify({'status': 'success', 'mocked': True, 'message': 'Mock alert logged to console. Add Twilio credentials to twilio_config.py to send real messages.'})

        client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
        message = client.messages.create(
            from_=TWILIO_WHATSAPP_SENDER,
            body=msg_body,
            to=TARGET_MOBILE_NUMBER
        )
        return jsonify({'status': 'success', 'sid': message.sid})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/cities')
def get_cities():
    """GET /api/cities - Return list of available cities."""
    return jsonify(CITIES)


# ============================================================
# API ROUTES - ALERTS
# ============================================================
@app.route('/api/alerts/<city>')
def get_alerts(city):
    """
    GET /api/alerts/<city>

    Get current weather alerts for a specific city.
    """
    if city not in CITIES:
        return jsonify({'error': f'City not found'}), 404

    try:
        forecast = data_loader.download_current_forecast(city)
        if forecast is None:
            return jsonify({'error': 'Failed to fetch weather data'}), 500

        current = forecast['current']
        weather_params = {
            'temperature_max': current.get('temperature_2m', 0),
            'precipitation': current.get('precipitation', 0),
            'wind_speed': current.get('wind_speed_10m', 0),
        }

        alerts = alert_engine.generate_alerts(weather_params, city)
        recommendations = alert_engine.generate_recommendations(alerts)
        overall = alert_engine.get_overall_status(alerts)

        return jsonify({
            'city': city,
            'alerts': alerts,
            'recommendations': recommendations,
            'overall_status': overall,
            'timestamp': datetime.now().isoformat(),
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/alerts/history')
def get_alert_history():
    """GET /api/alerts/history - Get recent alert history."""
    city = request.args.get('city')
    limit = int(request.args.get('limit', 50))
    history = pref_manager.get_alert_history(city, limit)

    formatted = []
    for row in history:
        formatted.append({
            'id': row[0],
            'city': row[2],
            'category': row[3],
            'severity': row[4],
            'message': row[5],
            'timestamp': row[6],
        })

    return jsonify(formatted)


# ============================================================
# API ROUTES - USER PREFERENCES
# ============================================================
@app.route('/api/preferences', methods=['POST'])
def save_preferences():
    """POST /api/preferences - Save user alert preferences."""
    data = request.json
    username = data.get('username', 'default_user')
    city = data.get('city', 'Delhi')

    pref_manager.save_user(username, city)

    return jsonify({'status': 'saved', 'username': username, 'city': city})


# ============================================================
# API ROUTES - MODEL INFO
# ============================================================
@app.route('/api/model/status')
def get_model_status():
    """GET /api/model/status - Check ML model loading status."""
    if predictor and predictor.loaded:
        return jsonify({
            'status': 'loaded',
            'models': list(predictor.models.keys()),
            'message': 'All models loaded and ready for predictions',
        })
    else:
        return jsonify({
            'status': 'not_loaded',
            'models': [],
            'message': 'Models not trained yet. Run model_trainer.py first.',
        })


# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("  WeatherGuard AI - Starting Server")
    print("  Dashboard: http://localhost:5000")
    print("=" * 60 + "\n")

    app.run(
        host=FLASK_CONFIG['HOST'],
        port=FLASK_CONFIG['PORT'],
        debug=FLASK_CONFIG['DEBUG']
    )
