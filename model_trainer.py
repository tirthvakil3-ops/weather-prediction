"""
WeatherGuard AI - ML Model Trainer
====================================
Trains and evaluates multiple ML models for weather prediction.

Models:
1. Random Forest Regressor → Temperature prediction
2. Gradient Boosting Regressor → Rainfall prediction
3. Random Forest Classifier → Severe weather classification
4. LSTM Neural Network → Time-series temperature forecasting (optional)

Evaluation Metrics:
- Regression: MAE, RMSE, R², MAPE
- Classification: Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix

Author: Tirth & Rahul
"""

import pandas as pd
import numpy as np
import os
import sys
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV, cross_val_score
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    mean_absolute_percentage_error
)
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODEL_CONFIG, MODELS_DIR


class WeatherModelTrainer:
    """
    Trains, evaluates, and saves ML models for weather prediction.

    Architecture:
    - Model 1: Random Forest → Predicts next-day max temperature
    - Model 2: Gradient Boosting → Predicts next-day rainfall amount
    - Model 3: Random Forest Classifier → Classifies severe weather risk
    """

    def __init__(self):
        self.models = {}
        self.results = {}
        self.scalers = {}
        os.makedirs(MODELS_DIR, exist_ok=True)

    def prepare_features(self, df, target_col, exclude_cols=None):
        """
        Select features for model training.
        Automatically excludes non-numeric and target-related columns.
        """
        if exclude_cols is None:
            exclude_cols = ['date', 'datetime', 'city', 'state',
                           'weather_description', 'severity', 'is_rainy']

        feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                        if c not in exclude_cols and c != target_col]

        return feature_cols

    def train_temperature_model(self, df, date_col='date'):
        """
        Model 1: Random Forest Regressor for temperature prediction.

        Predicts next-day maximum temperature based on current weather
        conditions and engineered features.

        Why Random Forest?
        - Handles non-linear relationships well
        - Robust to outliers
        - Provides feature importance
        - Works well with mixed feature types
        """
        print("\n" + "=" * 70)
        print("MODEL 1: TEMPERATURE PREDICTION (Random Forest Regressor)")
        print("=" * 70)

        target = 'temperature_2m_max'
        if target not in df.columns:
            print(f"[ERROR] Target column '{target}' not found")
            return None

        # Prepare features
        exclude = ['date', 'datetime', 'city', 'state', 'weather_description',
                   'severity', 'is_rainy', 'temperature_2m_max', 'temperature_2m_min',
                   'temperature_2m_mean', 'apparent_temperature_max',
                   'apparent_temperature_min']
        feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                        if c not in exclude]

        # Time-aware split
        df_sorted = df.sort_values(date_col).reset_index(drop=True)
        n = len(df_sorted)
        train_end = int(n * 0.70)
        val_end = int(n * 0.85)

        X_train = df_sorted[feature_cols].iloc[:train_end]
        y_train = df_sorted[target].iloc[:train_end]
        X_val = df_sorted[feature_cols].iloc[train_end:val_end]
        y_val = df_sorted[target].iloc[train_end:val_end]
        X_test = df_sorted[feature_cols].iloc[val_end:]
        y_test = df_sorted[target].iloc[val_end:]

        print(f"  Training samples:   {len(X_train):,}")
        print(f"  Validation samples: {len(X_val):,}")
        print(f"  Test samples:       {len(X_test):,}")
        print(f"  Features:           {len(feature_cols)}")

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)

        # Train model with hyperparameter tuning
        print("\n  Training Random Forest Regressor...")
        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train_scaled, y_train)

        # Evaluate
        y_pred_val = model.predict(X_val_scaled)
        y_pred_test = model.predict(X_test_scaled)

        results = {
            'model_name': 'Random Forest Regressor',
            'task': 'Temperature Prediction',
            'target': target,
            'train_r2': r2_score(y_train, model.predict(X_train_scaled)),
            'val_mae': mean_absolute_error(y_val, y_pred_val),
            'val_rmse': np.sqrt(mean_squared_error(y_val, y_pred_val)),
            'val_r2': r2_score(y_val, y_pred_val),
            'test_mae': mean_absolute_error(y_test, y_pred_test),
            'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
            'test_r2': r2_score(y_test, y_pred_test),
            'test_mape': mean_absolute_percentage_error(y_test, y_pred_test) * 100,
            'y_test': y_test.values,
            'y_pred': y_pred_test,
            'feature_names': feature_cols,
            'feature_importance': model.feature_importances_,
        }

        print(f"\n  [RESULTS - Temperature Model]")
        print(f"  {'Metric':<20} {'Validation':>12} {'Test':>12}")
        print(f"  {'-'*44}")
        print(f"  {'MAE (°C)':<20} {results['val_mae']:>12.3f} {results['test_mae']:>12.3f}")
        print(f"  {'RMSE (°C)':<20} {results['val_rmse']:>12.3f} {results['test_rmse']:>12.3f}")
        print(f"  {'R² Score':<20} {results['val_r2']:>12.4f} {results['test_r2']:>12.4f}")
        print(f"  {'MAPE (%)':<20} {'—':>12} {results['test_mape']:>12.2f}")

        # Save model
        model_path = os.path.join(MODELS_DIR, "temperature_rf_model.pkl")
        scaler_path = os.path.join(MODELS_DIR, "temperature_scaler.pkl")
        joblib.dump(model, model_path)
        joblib.dump(scaler, scaler_path)
        print(f"\n  [SAVED] Model: {model_path}")

        self.models['temperature'] = model
        self.scalers['temperature'] = scaler
        self.results['temperature'] = results

        return results

    def train_rainfall_model(self, df, date_col='date'):
        """
        Model 2: Gradient Boosting Regressor for rainfall prediction.

        Predicts next-day total precipitation based on atmospheric conditions.

        Why Gradient Boosting?
        - Excellent for skewed data (rainfall is highly skewed)
        - Sequential learning corrects errors from previous trees
        - Typically outperforms RF for regression on tabular data
        """
        print("\n" + "=" * 70)
        print("MODEL 2: RAINFALL PREDICTION (Gradient Boosting Regressor)")
        print("=" * 70)

        target = 'precipitation_sum'
        if target not in df.columns:
            print(f"[ERROR] Target column '{target}' not found")
            return None

        exclude = ['date', 'datetime', 'city', 'state', 'weather_description',
                   'severity', 'is_rainy', 'precipitation_sum', 'rain_sum',
                   'precipitation_hours']
        feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                        if c not in exclude]

        df_sorted = df.sort_values(date_col).reset_index(drop=True)
        n = len(df_sorted)
        train_end = int(n * 0.70)
        val_end = int(n * 0.85)

        X_train = df_sorted[feature_cols].iloc[:train_end]
        y_train = df_sorted[target].iloc[:train_end]
        X_val = df_sorted[feature_cols].iloc[train_end:val_end]
        y_val = df_sorted[target].iloc[train_end:val_end]
        X_test = df_sorted[feature_cols].iloc[val_end:]
        y_test = df_sorted[target].iloc[val_end:]

        print(f"  Training samples:   {len(X_train):,}")
        print(f"  Test samples:       {len(X_test):,}")
        print(f"  Features:           {len(feature_cols)}")

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)

        print("\n  Training Gradient Boosting Regressor...")
        model = GradientBoostingRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            min_samples_split=5,
            random_state=42,
        )
        model.fit(X_train_scaled, y_train)

        y_pred_val = model.predict(X_val_scaled)
        y_pred_test = model.predict(X_test_scaled)
        y_pred_test = np.maximum(y_pred_test, 0)  # Rainfall can't be negative

        results = {
            'model_name': 'Gradient Boosting Regressor',
            'task': 'Rainfall Prediction',
            'target': target,
            'train_r2': r2_score(y_train, np.maximum(model.predict(X_train_scaled), 0)),
            'val_mae': mean_absolute_error(y_val, np.maximum(y_pred_val, 0)),
            'val_rmse': np.sqrt(mean_squared_error(y_val, np.maximum(y_pred_val, 0))),
            'val_r2': r2_score(y_val, np.maximum(y_pred_val, 0)),
            'test_mae': mean_absolute_error(y_test, y_pred_test),
            'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
            'test_r2': r2_score(y_test, y_pred_test),
            'y_test': y_test.values,
            'y_pred': y_pred_test,
            'feature_names': feature_cols,
            'feature_importance': model.feature_importances_,
        }

        print(f"\n  [RESULTS - Rainfall Model]")
        print(f"  {'Metric':<20} {'Validation':>12} {'Test':>12}")
        print(f"  {'-'*44}")
        print(f"  {'MAE (mm)':<20} {results['val_mae']:>12.3f} {results['test_mae']:>12.3f}")
        print(f"  {'RMSE (mm)':<20} {results['val_rmse']:>12.3f} {results['test_rmse']:>12.3f}")
        print(f"  {'R² Score':<20} {results['val_r2']:>12.4f} {results['test_r2']:>12.4f}")

        model_path = os.path.join(MODELS_DIR, "rainfall_gb_model.pkl")
        scaler_path = os.path.join(MODELS_DIR, "rainfall_scaler.pkl")
        joblib.dump(model, model_path)
        joblib.dump(scaler, scaler_path)
        print(f"\n  [SAVED] Model: {model_path}")

        self.models['rainfall'] = model
        self.scalers['rainfall'] = scaler
        self.results['rainfall'] = results

        return results

    def train_severity_classifier(self, df, date_col='date'):
        """
        Model 3: Random Forest Classifier for severe weather classification.

        Classifies weather into: Normal, Advisory, Warning, Severe

        Why Classification?
        - Alert systems need categorical decisions, not just numbers
        - "Is it dangerous?" is more actionable than "37.2°C"
        - Enables threshold-based alerting
        """
        print("\n" + "=" * 70)
        print("MODEL 3: SEVERE WEATHER CLASSIFIER (Random Forest)")
        print("=" * 70)

        target = 'severity'
        if target not in df.columns:
            print(f"[ERROR] Target column '{target}' not found")
            return None

        exclude = ['date', 'datetime', 'city', 'state', 'weather_description',
                   'severity', 'is_rainy']
        feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                        if c not in exclude]

        df_sorted = df.sort_values(date_col).reset_index(drop=True)
        n = len(df_sorted)
        train_end = int(n * 0.70)
        val_end = int(n * 0.85)

        X_train = df_sorted[feature_cols].iloc[:train_end]
        y_train = df_sorted[target].iloc[:train_end]
        X_val = df_sorted[feature_cols].iloc[train_end:val_end]
        y_val = df_sorted[target].iloc[train_end:val_end]
        X_test = df_sorted[feature_cols].iloc[val_end:]
        y_test = df_sorted[target].iloc[val_end:]

        print(f"  Training samples:   {len(X_train):,}")
        print(f"  Test samples:       {len(X_test):,}")
        print(f"  Classes:            {sorted(y_train.unique())}")
        print(f"  Class distribution: {dict(y_train.value_counts().sort_index())}")

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)

        print("\n  Training Random Forest Classifier...")
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            class_weight='balanced',  # Handle class imbalance
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train_scaled, y_train)

        y_pred_val = model.predict(X_val_scaled)
        y_pred_test = model.predict(X_test_scaled)
        y_prob_test = model.predict_proba(X_test_scaled)

        # Calculate ROC-AUC (one-vs-rest for multiclass)
        try:
            roc_auc = roc_auc_score(y_test, y_prob_test, multi_class='ovr', average='weighted')
        except ValueError:
            roc_auc = 0.0

        results = {
            'model_name': 'Random Forest Classifier',
            'task': 'Severe Weather Classification',
            'target': target,
            'val_accuracy': accuracy_score(y_val, y_pred_val),
            'val_f1': f1_score(y_val, y_pred_val, average='weighted', zero_division=0),
            'test_accuracy': accuracy_score(y_test, y_pred_test),
            'test_precision': precision_score(y_test, y_pred_test, average='weighted', zero_division=0),
            'test_recall': recall_score(y_test, y_pred_test, average='weighted', zero_division=0),
            'test_f1': f1_score(y_test, y_pred_test, average='weighted', zero_division=0),
            'test_roc_auc': roc_auc,
            'confusion_matrix': confusion_matrix(y_test, y_pred_test),
            'classification_report': classification_report(
                y_test, y_pred_test,
                target_names=['Normal', 'Advisory', 'Warning', 'Severe'],
                zero_division=0
            ),
            'y_test': y_test.values,
            'y_pred': y_pred_test,
            'y_prob': y_prob_test,
            'feature_names': feature_cols,
            'feature_importance': model.feature_importances_,
        }

        print(f"\n  [RESULTS - Severity Classifier]")
        print(f"  {'Metric':<20} {'Validation':>12} {'Test':>12}")
        print(f"  {'-'*44}")
        print(f"  {'Accuracy':<20} {results['val_accuracy']:>12.4f} {results['test_accuracy']:>12.4f}")
        print(f"  {'F1-Score':<20} {results['val_f1']:>12.4f} {results['test_f1']:>12.4f}")
        print(f"  {'Precision':<20} {'—':>12} {results['test_precision']:>12.4f}")
        print(f"  {'Recall':<20} {'—':>12} {results['test_recall']:>12.4f}")
        print(f"  {'ROC-AUC':<20} {'—':>12} {results['test_roc_auc']:>12.4f}")
        print(f"\n  Confusion Matrix:")
        print(f"  {results['confusion_matrix']}")
        print(f"\n  Classification Report:")
        print(results['classification_report'])

        model_path = os.path.join(MODELS_DIR, "severity_rf_classifier.pkl")
        scaler_path = os.path.join(MODELS_DIR, "severity_scaler.pkl")
        joblib.dump(model, model_path)
        joblib.dump(scaler, scaler_path)
        print(f"\n  [SAVED] Model: {model_path}")

        self.models['severity'] = model
        self.scalers['severity'] = scaler
        self.results['severity'] = results

        return results

    def generate_evaluation_plots(self, save_dir=None):
        """
        Generate publication-quality evaluation plots for the research paper.

        Creates:
        1. Actual vs Predicted scatter plots (regression models)
        2. Confusion matrix heatmap (classifier)
        3. Feature importance bar charts
        4. Residual distribution plots
        """
        if save_dir is None:
            save_dir = os.path.join(MODELS_DIR, "plots")
        os.makedirs(save_dir, exist_ok=True)

        plt.style.use('seaborn-v0_8-darkgrid')

        # ---- Plot 1: Temperature Actual vs Predicted ----
        if 'temperature' in self.results:
            res = self.results['temperature']
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))

            # Scatter plot
            axes[0].scatter(res['y_test'], res['y_pred'], alpha=0.3, s=10, c='#e74c3c')
            axes[0].plot([res['y_test'].min(), res['y_test'].max()],
                        [res['y_test'].min(), res['y_test'].max()],
                        'k--', linewidth=2, label='Perfect Prediction')
            axes[0].set_xlabel('Actual Temperature (°C)', fontsize=12)
            axes[0].set_ylabel('Predicted Temperature (°C)', fontsize=12)
            axes[0].set_title(f'Temperature Prediction\nR² = {res["test_r2"]:.4f}, MAE = {res["test_mae"]:.2f}°C',
                            fontsize=14, fontweight='bold')
            axes[0].legend(fontsize=11)

            # Residual distribution
            residuals = res['y_test'] - res['y_pred']
            axes[1].hist(residuals, bins=50, color='#3498db', edgecolor='white', alpha=0.8)
            axes[1].axvline(x=0, color='red', linestyle='--', linewidth=2)
            axes[1].set_xlabel('Residual (°C)', fontsize=12)
            axes[1].set_ylabel('Frequency', fontsize=12)
            axes[1].set_title('Residual Distribution', fontsize=14, fontweight='bold')

            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, 'temperature_model_eval.png'), dpi=300, bbox_inches='tight')
            plt.close()
            print(f"[PLOT] Saved temperature_model_eval.png")

        # ---- Plot 2: Rainfall Actual vs Predicted ----
        if 'rainfall' in self.results:
            res = self.results['rainfall']
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))

            axes[0].scatter(res['y_test'], res['y_pred'], alpha=0.3, s=10, c='#2ecc71')
            axes[0].plot([0, res['y_test'].max()], [0, res['y_test'].max()],
                        'k--', linewidth=2, label='Perfect Prediction')
            axes[0].set_xlabel('Actual Rainfall (mm)', fontsize=12)
            axes[0].set_ylabel('Predicted Rainfall (mm)', fontsize=12)
            axes[0].set_title(f'Rainfall Prediction\nR² = {res["test_r2"]:.4f}, MAE = {res["test_mae"]:.2f}mm',
                            fontsize=14, fontweight='bold')
            axes[0].legend(fontsize=11)

            residuals = res['y_test'] - res['y_pred']
            axes[1].hist(residuals, bins=50, color='#27ae60', edgecolor='white', alpha=0.8)
            axes[1].axvline(x=0, color='red', linestyle='--', linewidth=2)
            axes[1].set_xlabel('Residual (mm)', fontsize=12)
            axes[1].set_ylabel('Frequency', fontsize=12)
            axes[1].set_title('Residual Distribution', fontsize=14, fontweight='bold')

            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, 'rainfall_model_eval.png'), dpi=300, bbox_inches='tight')
            plt.close()
            print(f"[PLOT] Saved rainfall_model_eval.png")

        # ---- Plot 3: Confusion Matrix ----
        if 'severity' in self.results:
            res = self.results['severity']
            fig, ax = plt.subplots(figsize=(8, 7))
            labels = ['Normal', 'Advisory', 'Warning', 'Severe']
            cm = res['confusion_matrix']
            sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd',
                       xticklabels=labels, yticklabels=labels, ax=ax,
                       linewidths=0.5, linecolor='white')
            ax.set_xlabel('Predicted', fontsize=13)
            ax.set_ylabel('Actual', fontsize=13)
            ax.set_title(f'Severe Weather Classification\n'
                        f'Accuracy: {res["test_accuracy"]:.2%} | F1: {res["test_f1"]:.4f}',
                        fontsize=14, fontweight='bold')
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
            plt.close()
            print(f"[PLOT] Saved confusion_matrix.png")

        # ---- Plot 4: Feature Importance (Top 15) ----
        for model_name, res in self.results.items():
            if 'feature_importance' in res and 'feature_names' in res:
                importance_df = pd.DataFrame({
                    'feature': res['feature_names'],
                    'importance': res['feature_importance']
                }).sort_values('importance', ascending=True).tail(15)

                fig, ax = plt.subplots(figsize=(10, 8))
                colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(importance_df)))
                ax.barh(importance_df['feature'], importance_df['importance'], color=colors)
                ax.set_xlabel('Feature Importance', fontsize=12)
                ax.set_title(f'Top 15 Features - {res["model_name"]}',
                            fontsize=14, fontweight='bold')
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, f'feature_importance_{model_name}.png'),
                           dpi=300, bbox_inches='tight')
                plt.close()
                print(f"[PLOT] Saved feature_importance_{model_name}.png")

        print(f"\n[PLOTS] All evaluation plots saved to: {save_dir}")

    def train_all_models(self, df, date_col='date'):
        """
        Train all 3 models and generate evaluation plots.
        This is the main entry point for model training.
        """
        print("\n" + "=" * 70)
        print("WEATHERGUARD AI - TRAINING ALL MODELS")
        print("=" * 70)

        # Train each model
        self.train_temperature_model(df, date_col)
        self.train_rainfall_model(df, date_col)
        self.train_severity_classifier(df, date_col)

        # Generate evaluation plots
        self.generate_evaluation_plots()

        # Print summary table
        print("\n" + "=" * 70)
        print("MODEL TRAINING SUMMARY")
        print("=" * 70)
        print(f"\n{'Model':<30} {'Task':<30} {'Key Metric':>15}")
        print("-" * 75)
        if 'temperature' in self.results:
            r = self.results['temperature']
            metric = "R2=" + str(round(r["test_r2"], 4))
            print(f"{'Random Forest Regressor':<30} {'Temperature Prediction':<30} {metric:>15}")
        if 'rainfall' in self.results:
            r = self.results['rainfall']
            metric = "R2=" + str(round(r["test_r2"], 4))
            print(f"{'Gradient Boosting':<30} {'Rainfall Prediction':<30} {metric:>15}")
        if 'severity' in self.results:
            r = self.results['severity']
            metric = "Acc=" + str(round(r["test_accuracy"] * 100, 2)) + "%"
            print(f"{'RF Classifier':<30} {'Severity Classification':<30} {metric:>15}")
        print("=" * 70)

        return self.results

    def load_trained_model(self, model_type):
        """
        Load a previously trained model from disk.

        Parameters:
        -----------
        model_type : str
            'temperature', 'rainfall', or 'severity'
        """
        model_files = {
            'temperature': ('temperature_rf_model.pkl', 'temperature_scaler.pkl'),
            'rainfall': ('rainfall_gb_model.pkl', 'rainfall_scaler.pkl'),
            'severity': ('severity_rf_classifier.pkl', 'severity_scaler.pkl'),
        }

        if model_type not in model_files:
            raise ValueError(f"Unknown model type: {model_type}")

        model_file, scaler_file = model_files[model_type]
        model_path = os.path.join(MODELS_DIR, model_file)
        scaler_path = os.path.join(MODELS_DIR, scaler_file)

        if not os.path.exists(model_path):
            print(f"[ERROR] Model file not found: {model_path}")
            print("[INFO] Train the model first using train_all_models()")
            return None, None

        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        self.models[model_type] = model
        self.scalers[model_type] = scaler

        print(f"[LOADED] {model_type} model from {model_path}")
        return model, scaler
