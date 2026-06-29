"""
WeatherGuard AI - Prediction Engine
=====================================
Loads trained ML models and generates real-time weather predictions
and severity assessments for the Flask dashboard.

Author: Tirth & Rahul
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODELS_DIR, CITIES


class WeatherPredictor:
    """
    Loads trained models and generates predictions for new weather data.

    This is the production inference engine used by the Flask app.
    It loads the pre-trained models from disk and provides
    easy-to-use prediction methods.
    """

    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.loaded = False
        self._load_all_models()

    def _load_all_models(self):
        """Load all trained models and their scalers from disk."""
        model_files = {
            'temperature': ('temperature_rf_model.pkl', 'temperature_scaler.pkl'),
            'rainfall': ('rainfall_gb_model.pkl', 'rainfall_scaler.pkl'),
            'severity': ('severity_rf_classifier.pkl', 'severity_scaler.pkl'),
        }

        for model_type, (model_file, scaler_file) in model_files.items():
            model_path = os.path.join(MODELS_DIR, model_file)
            scaler_path = os.path.join(MODELS_DIR, scaler_file)

            if os.path.exists(model_path) and os.path.exists(scaler_path):
                self.models[model_type] = joblib.load(model_path)
                self.scalers[model_type] = joblib.load(scaler_path)
                print(f"[LOADED] {model_type} model")
            else:
                print(f"[WARNING] {model_type} model not found at {model_path}")

        self.loaded = len(self.models) > 0

    def predict_temperature(self, features_df):
        """
        Predict maximum temperature using the trained Random Forest model.

        Parameters:
        -----------
        features_df : pd.DataFrame
            Feature DataFrame (must match training features)

        Returns:
        --------
        float : Predicted temperature in °C
        """
        if 'temperature' not in self.models:
            return None

        model = self.models['temperature']
        scaler = self.scalers['temperature']

        # Get the features the model expects
        expected_features = model.feature_names_in_ if hasattr(model, 'feature_names_in_') else None

        if expected_features is not None:
            # Ensure we have the right features in the right order
            available = [f for f in expected_features if f in features_df.columns]
            missing = [f for f in expected_features if f not in features_df.columns]

            if missing:
                # Fill missing features with 0 (neutral value)
                for f in missing:
                    features_df[f] = 0

            features_df = features_df[expected_features]

        scaled = scaler.transform(features_df)
        prediction = model.predict(scaled)

        return float(prediction[0]) if len(prediction) > 0 else None

    def predict_rainfall(self, features_df):
        """
        Predict precipitation amount using Gradient Boosting model.

        Returns:
        --------
        float : Predicted rainfall in mm (clipped to >= 0)
        """
        if 'rainfall' not in self.models:
            return None

        model = self.models['rainfall']
        scaler = self.scalers['rainfall']

        expected_features = model.feature_names_in_ if hasattr(model, 'feature_names_in_') else None
        if expected_features is not None:
            for f in expected_features:
                if f not in features_df.columns:
                    features_df[f] = 0
            features_df = features_df[expected_features]

        scaled = scaler.transform(features_df)
        prediction = model.predict(scaled)

        return max(0, float(prediction[0]))

    def predict_severity(self, features_df):
        """
        Predict weather severity class using Random Forest Classifier.

        Returns:
        --------
        dict : {
            'class': int (0-3),
            'label': str,
            'probabilities': dict of class probabilities
        }
        """
        if 'severity' not in self.models:
            return None

        model = self.models['severity']
        scaler = self.scalers['severity']

        expected_features = model.feature_names_in_ if hasattr(model, 'feature_names_in_') else None
        if expected_features is not None:
            for f in expected_features:
                if f not in features_df.columns:
                    features_df[f] = 0
            features_df = features_df[expected_features]

        scaled = scaler.transform(features_df)
        prediction = model.predict(scaled)
        probabilities = model.predict_proba(scaled)

        labels = {0: 'Normal', 1: 'Advisory', 2: 'Warning', 3: 'Severe'}
        pred_class = int(prediction[0])

        prob_dict = {}
        for i, prob in enumerate(probabilities[0]):
            prob_dict[labels.get(i, str(i))] = round(float(prob), 4)

        return {
            'class': pred_class,
            'label': labels.get(pred_class, 'Unknown'),
            'probabilities': prob_dict,
        }

    def predict_all(self, features_df):
        """
        Run all prediction models and return combined results.

        Returns:
        --------
        dict : Combined prediction results from all models
        """
        results = {
            'temperature_prediction': self.predict_temperature(features_df.copy()),
            'rainfall_prediction': self.predict_rainfall(features_df.copy()),
            'severity_prediction': self.predict_severity(features_df.copy()),
            'models_loaded': list(self.models.keys()),
        }

        return results
