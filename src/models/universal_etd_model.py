import pandas as pd
import numpy as np
from prophet import Prophet
import logging
import os
import joblib
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List, Tuple
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import PROPHET_PARAMS, MODEL_SAVE_PATH

# scikit-learn imports
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

logger = logging.getLogger(__name__)

class UniversalETDModel:
    """
    Universal ETD Model that combines Prophet with scikit-learn for ALL destinations
    Features:
    - Single model for all destinations
    - Destination-aware predictions
    - Advanced feature engineering with scikit-learn
    - Multiple model ensemble
    - Model validation and evaluation
    """

    def __init__(self):
        self.prophet_model = None
        self.sklearn_models = {}
        self.scaler = RobustScaler()
        self.feature_selector = None
        self.ensemble_weights = {}

        # Universal model paths (no destination-specific naming)
        self.base_path = os.path.join(MODEL_SAVE_PATH, "universal_etd_model")
        self.prophet_path = f"{self.base_path}_prophet.pkl"
        self.sklearn_path = f"{self.base_path}_sklearn.pkl"
        self.scaler_path = f"{self.base_path}_scaler.pkl"
        self.metrics_path = f"{self.base_path}_metrics.pkl"

        self.is_trained = False
        self.last_trained = None
        self.training_metrics = {}
        self.feature_names = []
        self.destination_encodings = {}

        # Ensure model directory exists
        os.makedirs(MODEL_SAVE_PATH, exist_ok=True)

    def preprocess_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Advanced feature engineering using scikit-learn with destination awareness"""
        if df.empty:
            return df

        df_processed = df.copy()

        # Time-based features
        if 'ds' in df_processed.columns:
            df_processed['hour'] = df_processed['ds'].dt.hour
            df_processed['day_of_week'] = df_processed['ds'].dt.dayofweek
            df_processed['month'] = df_processed['ds'].dt.month
            df_processed['is_weekend'] = df_processed['ds'].dt.weekday >= 5
            df_processed['is_rush_hour'] = df_processed['hour'].isin([7, 8, 9, 17, 18, 19])
            df_processed['time_of_day'] = pd.cut(df_processed['hour'],
                                                bins=[0, 6, 12, 18, 24],
                                                labels=['night', 'morning', 'afternoon', 'evening'])

        # Destination encoding (categorical to numerical)
        if 'destination_id' in df_processed.columns:
            unique_destinations = df_processed['destination_id'].unique()
            for i, dest in enumerate(unique_destinations):
                self.destination_encodings[dest] = i
            df_processed['destination_encoded'] = df_processed['destination_id'].map(self.destination_encodings)

        # Lag features for time series
        if 'y' in df_processed.columns:
            df_processed['y_lag_1'] = df_processed['y'].shift(1)
            df_processed['y_lag_7'] = df_processed['y'].shift(7)
            df_processed['y_rolling_mean_7'] = df_processed['y'].rolling(window=7).mean()
            df_processed['y_rolling_std_7'] = df_processed['y'].rolling(window=7).std()

        # Additional regressor features
        regressor_cols = ['seats_booked', 'queue_position', 'booking_density']
        for col in regressor_cols:
            if col in df_processed.columns:
                # Create interaction features
                df_processed[f'{col}_squared'] = df_processed[col] ** 2
                df_processed[f'{col}_log'] = np.log1p(df_processed[col])

                # Binning for categorical features
                if col == 'queue_position':
                    df_processed[f'{col}_bin'] = pd.cut(df_processed[col],
                                                      bins=[0, 1, 3, 5, np.inf],
                                                      labels=['first', 'early', 'middle', 'late'])

        # Handle categorical features
        categorical_cols = df_processed.select_dtypes(include=['object', 'category']).columns
        for col in categorical_cols:
            if col != 'destination_id':  # Already handled above
                df_processed[col] = df_processed[col].astype('category').cat.codes

        return df_processed

    def train_prophet_model(self, df: pd.DataFrame) -> bool:
        """Train Prophet model with destination as additional regressor"""
        try:
            if df.empty:
                logger.warning("Empty dataframe for Prophet training")
                return False

            # Prepare data for Prophet
            prophet_df = df[['ds', 'y']].copy()
            
            # Add destination as encoded regressor (not string)
            if 'destination_encoded' in df.columns:
                prophet_df['destination_encoded'] = df['destination_encoded']
            
            # Add other regressors if available
            regressor_cols = ['seats_booked', 'queue_position', 'booking_density']
            for col in regressor_cols:
                if col in df.columns:
                    prophet_df[col] = df[col]

            # Initialize Prophet with custom parameters
            self.prophet_model = Prophet(
                yearly_seasonality=True,
                weekly_seasonality=True,
                daily_seasonality=True,
                seasonality_mode='multiplicative',
                changepoint_prior_scale=0.05,
                seasonality_prior_scale=10.0
            )

            # Add regressors (only numeric)
            if 'destination_encoded' in prophet_df.columns:
                self.prophet_model.add_regressor('destination_encoded')
            for col in regressor_cols:
                if col in prophet_df.columns:
                    self.prophet_model.add_regressor(col)

            # Fit the model
            self.prophet_model.fit(prophet_df)
            logger.info(f"Prophet model trained successfully with {len(prophet_df)} data points")
            return True

        except Exception as e:
            logger.error(f"Error training Prophet model: {e}")
            return False

    def train_sklearn_models(self, df: pd.DataFrame) -> bool:
        """Train scikit-learn models with destination awareness"""
        try:
            if df.empty:
                logger.warning("Empty dataframe for scikit-learn training")
                return False

            # Prepare features
            feature_cols = ['hour', 'day_of_week', 'month', 'is_weekend', 'is_rush_hour',
                           'seats_booked', 'queue_position', 'booking_density', 'destination_encoded']
            
            # Add derived features
            derived_cols = [col for col in df.columns if any(suffix in col for suffix in ['_squared', '_log', '_bin', '_lag', '_rolling'])]
            feature_cols.extend(derived_cols)

            # Filter available features
            available_features = [col for col in feature_cols if col in df.columns]
            
            if len(available_features) < 3:
                logger.warning(f"Insufficient features for training: {available_features}")
                return False

            X = df[available_features].fillna(0)
            y = df['y']

            # Scale features
            X_scaled = self.scaler.fit_transform(X)
            self.feature_names = available_features

            # Train multiple models
            models = {
                'ridge': Ridge(alpha=1.0),
                'lasso': Lasso(alpha=0.1),
                'random_forest': RandomForestRegressor(n_estimators=100, random_state=42),
                'gradient_boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
            }

            for name, model in models.items():
                model.fit(X_scaled, y)
                self.sklearn_models[name] = model
                logger.info(f"Trained {name} model")

            # Calculate ensemble weights based on cross-validation
            self.train_ensemble_weights(X_scaled, y)
            
            logger.info(f"Scikit-learn models trained successfully with {len(available_features)} features")
            return True

        except Exception as e:
            logger.error(f"Error training scikit-learn models: {e}")
            return False

    def train_ensemble_weights(self, X: np.ndarray, y: np.ndarray):
        """Calculate optimal ensemble weights"""
        try:
            # Use cross-validation to get predictions from each model
            cv = TimeSeriesSplit(n_splits=3)  # Reduced splits for faster training
            predictions = {}

            for name, model in self.sklearn_models.items():
                preds = []
                for train_idx, val_idx in cv.split(X):
                    X_train, X_val = X[train_idx], X[val_idx]
                    y_train = y.iloc[train_idx]
                    y_val = y.iloc[val_idx]
                    
                    # Create a fresh model instance for each fold
                    if name == 'ridge':
                        fold_model = Ridge(alpha=1.0)
                    elif name == 'lasso':
                        fold_model = Lasso(alpha=0.1)
                    elif name == 'random_forest':
                        fold_model = RandomForestRegressor(n_estimators=50, random_state=42)  # Reduced trees
                    elif name == 'gradient_boosting':
                        fold_model = GradientBoostingRegressor(n_estimators=50, random_state=42)  # Reduced trees
                    else:
                        continue
                    
                    fold_model.fit(X_train, y_train)
                    fold_preds = fold_model.predict(X_val)
                    preds.extend(fold_preds)
                
                # Ensure predictions match the original data length
                if len(preds) == len(y):
                    predictions[name] = preds
                else:
                    # Use simple predictions if CV failed
                    predictions[name] = model.predict(X)

            # Calculate weights based on inverse MSE
            weights = {}
            for name, preds in predictions.items():
                if len(preds) == len(y):
                    mse = mean_squared_error(y, preds)
                    weights[name] = 1.0 / (mse + 1e-8)  # Add small epsilon to avoid division by zero
                else:
                    weights[name] = 1.0  # Equal weight if CV failed

            # Normalize weights
            total_weight = sum(weights.values())
            self.ensemble_weights = {name: weight / total_weight for name, weight in weights.items()}
            
            logger.info(f"Ensemble weights calculated: {self.ensemble_weights}")

        except Exception as e:
            logger.error(f"Error calculating ensemble weights: {e}")
            # Use equal weights as fallback
            self.ensemble_weights = {name: 1.0 / len(self.sklearn_models) for name in self.sklearn_models.keys()}

    def train(self, df: pd.DataFrame, force_retrain: bool = False) -> bool:
        """Train the universal model with all destinations"""
        try:
            if not force_retrain and self.is_trained:
                logger.info("Model already trained, skipping training")
                return True

            logger.info(f"Training universal ETD model with {len(df)} data points")

            # Preprocess features
            df_processed = self.preprocess_features(df)

            # Train Prophet model
            prophet_success = self.train_prophet_model(df_processed)
            
            # Train scikit-learn models
            sklearn_success = self.train_sklearn_models(df_processed)

            if prophet_success and sklearn_success:
                self.is_trained = True
                self.last_trained = datetime.now()
                
                # Save models
                self.save_models()
                
                logger.info("Universal ETD model trained and saved successfully")
                return True
            else:
                logger.error("Failed to train one or more model components")
                return False

        except Exception as e:
            logger.error(f"Error training universal model: {e}")
            return False

    def predict_etd(self, current_time: datetime, seats_needed: int, queue_data: pd.DataFrame, destination_id: str) -> Dict[str, Any]:
        """Predict ETD using universal model for any destination"""
        try:
            if not self.is_trained:
                logger.warning("Universal model not trained, using fallback")
                return self._get_fallback_etd(seats_needed, queue_data)

            # Prepare prediction data
            prediction_data = self._prepare_prediction_data(current_time, seats_needed, queue_data, destination_id)
            
            # Get Prophet prediction
            prophet_prediction = self._get_prophet_prediction(prediction_data)
            
            # Get scikit-learn prediction
            sklearn_prediction = self._get_sklearn_prediction(prediction_data)
            
            # Ensemble the predictions
            ensemble_prediction = self._ensemble_predictions(prophet_prediction, sklearn_prediction)
            
            # Apply constraints
            final_prediction = self._apply_constraints(ensemble_prediction, seats_needed, queue_data)
            
            logger.info(f"Universal model predicted ETD: {final_prediction['predicted_time']} ({final_prediction['etd_hours']:.2f} hours, confidence: {final_prediction['confidence']:.2f})")
            
            return final_prediction

        except Exception as e:
            logger.error(f"Error in universal model prediction: {e}")
            return self._get_fallback_etd(seats_needed, queue_data)

    def _prepare_prediction_data(self, current_time: datetime, seats_needed: int, queue_data: pd.DataFrame, destination_id: str) -> Dict[str, Any]:
        """Prepare data for prediction"""
        # Calculate queue metrics
        total_vehicles = len(queue_data) if not queue_data.empty else 0
        avg_available_seats = queue_data['available_seats'].mean() if not queue_data.empty else 0
        total_available_seats = queue_data['available_seats'].sum() if not queue_data.empty else 0
        suitable_vehicles = len(queue_data[queue_data['available_seats'] >= seats_needed]) if not queue_data.empty else 0
        
        # Calculate queue position
        queue_position = 1 if suitable_vehicles > 0 else (total_vehicles + 1)
        
        # Calculate booking density
        booking_density = seats_needed / max(total_available_seats, 1)
        
        return {
            'ds': current_time,
            'destination_id': destination_id,
            'destination_encoded': self.destination_encodings.get(destination_id, 0),
            'seats_booked': seats_needed,
            'queue_position': queue_position,
            'booking_density': booking_density,
            'hour': current_time.hour,
            'day_of_week': current_time.weekday(),
            'month': current_time.month,
            'is_weekend': current_time.weekday() >= 5,
            'is_rush_hour': current_time.hour in [7, 8, 9, 17, 18, 19]
        }

    def _get_prophet_prediction(self, prediction_data: Dict[str, Any]) -> float:
        """Get Prophet prediction"""
        try:
            if self.prophet_model is None:
                return 0.08  # Default 5 minutes

            # Create prediction dataframe
            future_df = pd.DataFrame({
                'ds': [prediction_data['ds']],
                'destination_encoded': [prediction_data['destination_encoded']],
                'seats_booked': [prediction_data['seats_booked']],
                'queue_position': [prediction_data['queue_position']],
                'booking_density': [prediction_data['booking_density']]
            })

            # Make prediction
            forecast = self.prophet_model.predict(future_df)
            prediction = forecast['yhat'].iloc[0]
            
            return max(0.08, prediction)  # Minimum 5 minutes

        except Exception as e:
            logger.error(f"Error in Prophet prediction: {e}")
            return 0.08

    def _get_sklearn_prediction(self, prediction_data: Dict[str, Any]) -> float:
        """Get scikit-learn ensemble prediction"""
        try:
            if not self.sklearn_models:
                return 0.08  # Default 5 minutes

            # Prepare features
            features = []
            for feature_name in self.feature_names:
                if feature_name in prediction_data:
                    features.append(prediction_data[feature_name])
                else:
                    features.append(0)  # Default value for missing features

            X = np.array(features).reshape(1, -1)
            X_scaled = self.scaler.transform(X)

            # Get predictions from all models
            predictions = {}
            for name, model in self.sklearn_models.items():
                pred = model.predict(X_scaled)[0]
                predictions[name] = max(0.08, pred)  # Minimum 5 minutes

            # Weighted ensemble
            ensemble_prediction = 0
            for name, pred in predictions.items():
                weight = self.ensemble_weights.get(name, 1.0 / len(self.sklearn_models))
                ensemble_prediction += weight * pred

            return ensemble_prediction

        except Exception as e:
            logger.error(f"Error in scikit-learn prediction: {e}")
            return 0.08

    def _ensemble_predictions(self, prophet_prediction: float, sklearn_prediction: float) -> float:
        """Combine Prophet and scikit-learn predictions"""
        # Weight Prophet more heavily for time series aspects
        prophet_weight = 0.6
        sklearn_weight = 0.4
        
        ensemble_prediction = (prophet_weight * prophet_prediction + 
                             sklearn_weight * sklearn_prediction)
        
        return max(0.08, ensemble_prediction)  # Minimum 5 minutes

    def _apply_constraints(self, prediction: float, seats_needed: int, queue_data: pd.DataFrame) -> Dict[str, Any]:
        """Apply realistic constraints to the prediction"""
        # Base constraints
        min_etd = 0.08  # 5 minutes minimum
        max_etd = 0.5   # 30 minutes maximum
        
        # Queue-based constraints
        if not queue_data.empty:
            suitable_vehicles = len(queue_data[queue_data['available_seats'] >= seats_needed])
            if suitable_vehicles == 0:
                # No suitable vehicles, need to wait
                min_etd = max(min_etd, 0.25)  # At least 15 minutes
            elif suitable_vehicles == 1:
                # Only one suitable vehicle
                min_etd = max(min_etd, 0.08)  # 5 minutes minimum
            else:
                # Multiple suitable vehicles
                min_etd = max(min_etd, 0.08)  # 5 minutes minimum

        # Apply constraints
        constrained_prediction = max(min_etd, min(max_etd, prediction))
        
        # Calculate confidence based on prediction stability
        confidence = 0.7 + (0.3 * (1 - abs(prediction - constrained_prediction) / max(prediction, 0.1)))
        confidence = min(0.95, max(0.5, confidence))

        return {
            'etd_hours': constrained_prediction,
            'estimated_etd': constrained_prediction,  # Add this for API compatibility
            'predicted_time': datetime.now() + timedelta(hours=constrained_prediction),
            'confidence': confidence,
            'model_used': 'universal_ai_prophet_sklearn',
            'queue_status': 'vehicle_available' if suitable_vehicles > 0 else 'waiting_for_vehicles'
        }

    def _get_fallback_etd(self, seats_needed: int, queue_data: pd.DataFrame) -> Dict[str, Any]:
        """Fallback ETD calculation when ML models are not available"""
        if queue_data.empty:
            return {
                'etd_hours': 0.08,
                'estimated_etd': 0.08,  # Add this for API compatibility
                'predicted_time': datetime.now() + timedelta(hours=0.08),
                'confidence': 0.5,
                'model_used': 'fallback_queue_based',
                'queue_status': 'no_queue_data'
            }

        # Find best vehicle
        suitable_vehicles = queue_data[queue_data['available_seats'] >= seats_needed]
        
        if suitable_vehicles.empty:
            # No suitable vehicles, calculate wait time
            total_vehicles = len(queue_data)
            queue_position = total_vehicles + 1
            etd_hours = min(0.5, 0.08 + (queue_position - 1) * 0.05)  # 5 min base + 3 min per position
            
            return {
                'etd_hours': etd_hours,
                'estimated_etd': etd_hours,  # Add this for API compatibility
                'predicted_time': datetime.now() + timedelta(hours=etd_hours),
                'confidence': 0.6,
                'model_used': 'fallback_queue_based',
                'queue_status': 'waiting_for_vehicles',
                'additional_vehicles_needed': 1
            }
        else:
            # Immediate departure
            return {
                'etd_hours': 0.08,
                'estimated_etd': 0.08,  # Add this for API compatibility
                'predicted_time': datetime.now() + timedelta(hours=0.08),
                'confidence': 0.8,
                'model_used': 'fallback_queue_based',
                'queue_status': 'vehicle_available'
            }

    def save_models(self):
        """Save all trained models"""
        try:
            # Save Prophet model
            if self.prophet_model:
                with open(self.prophet_path, 'wb') as f:
                    joblib.dump(self.prophet_model, f)
                logger.info(f"Prophet model saved to {self.prophet_path}")

            # Save scikit-learn models
            if self.sklearn_models:
                with open(self.sklearn_path, 'wb') as f:
                    joblib.dump(self.sklearn_models, f)
                logger.info(f"Scikit-learn models saved to {self.sklearn_path}")

            # Save scaler
            with open(self.scaler_path, 'wb') as f:
                joblib.dump(self.scaler, f)
            logger.info(f"Scaler saved to {self.scaler_path}")

            # Save metrics and metadata
            metadata = {
                'is_trained': self.is_trained,
                'last_trained': self.last_trained,
                'training_metrics': self.training_metrics,
                'feature_names': self.feature_names,
                'ensemble_weights': self.ensemble_weights,
                'destination_encodings': self.destination_encodings
            }
            
            with open(self.metrics_path, 'wb') as f:
                joblib.dump(metadata, f)
            logger.info(f"Metadata saved to {self.metrics_path}")

        except Exception as e:
            logger.error(f"Error saving models: {e}")

    def load_model(self):
        """Load all trained models"""
        try:
            # Load Prophet model
            if os.path.exists(self.prophet_path):
                with open(self.prophet_path, 'rb') as f:
                    self.prophet_model = joblib.load(f)
                logger.info(f"Prophet model loaded from {self.prophet_path}")

            # Load scikit-learn models
            if os.path.exists(self.sklearn_path):
                with open(self.sklearn_path, 'rb') as f:
                    self.sklearn_models = joblib.load(f)
                logger.info(f"Scikit-learn models loaded from {self.sklearn_path}")

            # Load scaler
            if os.path.exists(self.scaler_path):
                with open(self.scaler_path, 'rb') as f:
                    self.scaler = joblib.load(f)
                logger.info(f"Scaler loaded from {self.scaler_path}")

            # Load metadata
            if os.path.exists(self.metrics_path):
                with open(self.metrics_path, 'rb') as f:
                    metadata = joblib.load(f)
                
                self.is_trained = metadata.get('is_trained', False)
                self.last_trained = metadata.get('last_trained')
                self.training_metrics = metadata.get('training_metrics', {})
                self.feature_names = metadata.get('feature_names', [])
                self.ensemble_weights = metadata.get('ensemble_weights', {})
                self.destination_encodings = metadata.get('destination_encodings', {})
                
                logger.info(f"Metadata loaded from {self.metrics_path}")

            if self.is_trained:
                logger.info("Universal ETD model loaded successfully")
            else:
                logger.warning("Universal ETD model not found or not trained")

        except Exception as e:
            logger.error(f"Error loading universal model: {e}")
            self.is_trained = False 