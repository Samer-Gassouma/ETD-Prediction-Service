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

class EnhancedAIModel:
    """
    Enhanced AI Model that combines Prophet with scikit-learn capabilities
    Features:
    - Advanced feature engineering with scikit-learn
    - Multiple model ensemble
    - Model validation and evaluation
    - Automated feature selection
    """

    def __init__(self, destination_id: str):
        self.destination_id = destination_id
        self.prophet_model = None
        self.sklearn_models = {}
        self.scaler = RobustScaler()
        self.feature_selector = None
        self.ensemble_weights = {}

        # Model paths
        self.base_path = os.path.join(MODEL_SAVE_PATH, f"enhanced_{destination_id}")
        self.prophet_path = f"{self.base_path}_prophet.pkl"
        self.sklearn_path = f"{self.base_path}_sklearn.pkl"
        self.scaler_path = f"{self.base_path}_scaler.pkl"
        self.metrics_path = f"{self.base_path}_metrics.pkl"

        self.is_trained = False
        self.last_trained = None
        self.training_metrics = {}
        self.feature_names = []

        # Ensure model directory exists
        os.makedirs(MODEL_SAVE_PATH, exist_ok=True)

    def preprocess_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Advanced feature engineering using scikit-learn"""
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
            df_processed[col] = df_processed[col].astype('category').cat.codes

        # Store feature names for later use
        self.feature_names = [col for col in df_processed.columns if col not in ['ds', 'y']]

        return df_processed

    def train_prophet_model(self, df: pd.DataFrame) -> bool:
        """Train the Prophet model with enhanced features"""
        try:
            # Initialize Prophet with custom parameters
            self.prophet_model = Prophet(**PROPHET_PARAMS)

            # Add regressors if available
            regressor_cols = ['seats_booked', 'queue_position', 'booking_density']
            for col in regressor_cols:
                if col in df.columns:
                    self.prophet_model.add_regressor(col, prior_scale=0.5, mode='additive')

            # Fit the model
            self.prophet_model.fit(df)

            logger.info(f"Successfully trained Prophet model for {self.destination_id}")
            return True

        except Exception as e:
            logger.error(f"Error training Prophet model: {e}")
            return False

    def train_sklearn_models(self, df: pd.DataFrame) -> bool:
        """Train additional scikit-learn models"""
        try:
            # Prepare data for sklearn
            feature_cols = [col for col in df.columns if col not in ['ds', 'y']]
            X = df[feature_cols].fillna(0)
            y = df['y']

            if len(X) < 10:  # Need minimum data for sklearn models
                logger.warning("Insufficient data for sklearn models")
                return False

            # Scale features
            X_scaled = self.scaler.fit_transform(X)

            # Feature selection
            self.feature_selector = SelectKBest(f_regression, k=min(10, X.shape[1]))
            X_selected = self.feature_selector.fit_transform(X_scaled, y)

            # Train multiple models
            models = {
                'ridge': Ridge(alpha=1.0),
                'lasso': Lasso(alpha=0.1),
                'rf': RandomForestRegressor(n_estimators=100, random_state=42),
                'gboost': GradientBoostingRegressor(n_estimators=100, random_state=42)
            }

            # Train each model and store
            for name, model in models.items():
                model.fit(X_selected, y)
                self.sklearn_models[name] = model

                # Calculate basic metrics
                y_pred = model.predict(X_selected)
                mae = mean_absolute_error(y, y_pred)
                r2 = r2_score(y, y_pred)
                logger.info(f"{name} model - MAE: {mae:.3f}, R²: {r2:.3f}")

            logger.info(f"Successfully trained {len(models)} sklearn models")
            return True

        except Exception as e:
            logger.error(f"Error training sklearn models: {e}")
            return False

    def train_ensemble_weights(self, df: pd.DataFrame):
        """Calculate optimal ensemble weights using cross-validation"""
        try:
            feature_cols = [col for col in df.columns if col not in ['ds', 'y']]
            X = df[feature_cols].fillna(0)
            y = df['y']

            if len(X) < 20:  # Need sufficient data for CV
                # Use equal weights as fallback
                self.ensemble_weights = {
                    'prophet': 0.6,
                    'ridge': 0.1,
                    'lasso': 0.1,
                    'rf': 0.1,
                    'gboost': 0.1
                }
                return

            # Time series cross-validation
            tscv = TimeSeriesSplit(n_splits=min(3, len(X)-1))

            # Evaluate each model
            model_scores = {}
            X_scaled = self.scaler.transform(X)
            X_selected = self.feature_selector.transform(X_scaled)

            for name, model in self.sklearn_models.items():
                scores = cross_val_score(model, X_selected, y, cv=tscv, scoring='neg_mean_absolute_error')
                model_scores[name] = -scores.mean()  # Convert to positive MAE

            # Calculate weights based on inverse error (better models get higher weight)
            total_score = sum(model_scores.values())
            if total_score > 0:
                for name, score in model_scores.items():
                    self.ensemble_weights[name] = (total_score - score) / total_score
            else:
                # Fallback to equal weights
                equal_weight = 1.0 / len(self.sklearn_models)
                self.ensemble_weights = {name: equal_weight for name in self.sklearn_models.keys()}

            # Add Prophet weight (typically higher due to time series expertise)
            prophet_weight = 0.6
            sklearn_total = sum(self.ensemble_weights.values())
            if sklearn_total > 0:
                for name in self.ensemble_weights:
                    self.ensemble_weights[name] *= (1 - prophet_weight) / sklearn_total

            self.ensemble_weights['prophet'] = prophet_weight

            logger.info(f"Ensemble weights: {self.ensemble_weights}")

        except Exception as e:
            logger.error(f"Error calculating ensemble weights: {e}")
            # Fallback weights
            self.ensemble_weights = {
                'prophet': 0.6,
                'ridge': 0.1,
                'lasso': 0.1,
                'rf': 0.1,
                'gboost': 0.1
            }

    def train(self, df: pd.DataFrame, force_retrain: bool = False) -> bool:
        """Train the complete enhanced AI model"""
        if df.empty:
            logger.warning(f"No data available for training destination {self.destination_id}")
            return False

        # Check if we need to retrain
        if not force_retrain and self.is_trained and self.last_trained:
            hours_since_training = (datetime.now() - self.last_trained).total_seconds() / 3600
            if hours_since_training < 6:  # Don't retrain if trained within 6 hours
                logger.info(f"Enhanced model for {self.destination_id} is recent, skipping training")
                return True

        logger.info(f"Training enhanced AI model for destination {self.destination_id} with {len(df)} records")

        try:
            # Preprocess features
            df_processed = self.preprocess_features(df)

            # Train Prophet model
            prophet_success = self.train_prophet_model(df_processed)

            # Train sklearn models
            sklearn_success = self.train_sklearn_models(df_processed)

            if prophet_success or sklearn_success:
                # Calculate ensemble weights
                self.train_ensemble_weights(df_processed)

                # Calculate overall metrics
                self._calculate_training_metrics(df_processed)

                # Mark as trained and save
                self.is_trained = True
                self.last_trained = datetime.now()
                self.save_model()

                logger.info(f"Successfully trained enhanced AI model for {self.destination_id}")
                return True
            else:
                logger.error(f"Failed to train any models for {self.destination_id}")
                return False

        except Exception as e:
            logger.error(f"Error training enhanced model for {self.destination_id}: {e}")
            return False

    def predict_prophet(self, future_df: pd.DataFrame) -> Optional[float]:
        """Get prediction from Prophet model"""
        if self.prophet_model is None:
            return None

        try:
            forecast = self.prophet_model.predict(future_df)
            return forecast['yhat'].iloc[0] if not forecast.empty else None
        except Exception as e:
            logger.error(f"Error predicting with Prophet: {e}")
            return None

    def predict_sklearn_ensemble(self, future_df: pd.DataFrame) -> Optional[float]:
        """Get prediction from sklearn ensemble"""
        if not self.sklearn_models or self.scaler is None or self.feature_selector is None:
            return None

        try:
            # Preprocess future data
            future_processed = self.preprocess_features(future_df)

            # Prepare features
            feature_cols = [col for col in future_processed.columns if col not in ['ds', 'y']]
            X = future_processed[feature_cols].fillna(0)

            # Scale and select features
            X_scaled = self.scaler.transform(X)
            X_selected = self.feature_selector.transform(X_scaled)

            # Get predictions from each model
            predictions = {}
            for name, model in self.sklearn_models.items():
                pred = model.predict(X_selected)[0]
                predictions[name] = pred

            # Ensemble prediction
            ensemble_pred = 0.0
            for name, weight in self.ensemble_weights.items():
                if name in predictions:
                    ensemble_pred += predictions[name] * weight
                elif name == 'prophet':
                    prophet_pred = self.predict_prophet(future_df)
                    if prophet_pred is not None:
                        ensemble_pred += prophet_pred * weight

            return ensemble_pred

        except Exception as e:
            logger.error(f"Error predicting with sklearn ensemble: {e}")
            return None

    def predict(self, future_df: pd.DataFrame) -> Dict[str, Any]:
        """Make prediction using the enhanced AI model"""
        if not self.is_trained:
            return {
                'prediction': None,
                'method': 'not_trained',
                'confidence': 0.0
            }

        try:
            # Get predictions from different methods
            prophet_pred = self.predict_prophet(future_df)
            sklearn_pred = self.predict_sklearn_ensemble(future_df)

            predictions = []
            weights = []

            if prophet_pred is not None:
                predictions.append(prophet_pred)
                weights.append(self.ensemble_weights.get('prophet', 0.6))

            if sklearn_pred is not None:
                predictions.append(sklearn_pred)
                sklearn_weight = sum(self.ensemble_weights.get(name, 0)
                                   for name in self.sklearn_models.keys())
                weights.append(sklearn_weight)

            if not predictions:
                return {
                    'prediction': None,
                    'method': 'no_predictions',
                    'confidence': 0.0
                }

            # Ensemble prediction
            final_prediction = np.average(predictions, weights=weights)

            # Calculate confidence based on prediction variance
            if len(predictions) > 1:
                variance = np.var(predictions)
                confidence = max(0.1, 1.0 - variance)  # Higher variance = lower confidence
            else:
                confidence = 0.7  # Default confidence for single model

            return {
                'prediction': final_prediction,
                'method': 'enhanced_ai',
                'confidence': confidence,
                'prophet_prediction': prophet_pred,
                'sklearn_prediction': sklearn_pred,
                'ensemble_weights': self.ensemble_weights
            }

        except Exception as e:
            logger.error(f"Error making enhanced prediction: {e}")
            return {
                'prediction': None,
                'method': 'error',
                'confidence': 0.0
            }

    def _calculate_training_metrics(self, df: pd.DataFrame):
        """Calculate comprehensive training metrics"""
        try:
            # Prophet metrics
            prophet_metrics = {}
            if self.prophet_model is not None:
                forecast = self.prophet_model.predict(df)
                if not forecast.empty:
                    y_true = df['y'].values
                    y_pred = forecast['yhat'].values
                    prophet_metrics = {
                        'mae': mean_absolute_error(y_true, y_pred),
                        'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
                        'r2': r2_score(y_true, y_pred)
                    }

            # Sklearn metrics
            sklearn_metrics = {}
            if self.sklearn_models and self.scaler is not None and self.feature_selector is not None:
                feature_cols = [col for col in df.columns if col not in ['ds', 'y']]
                X = df[feature_cols].fillna(0)
                y = df['y']

                X_scaled = self.scaler.transform(X)
                X_selected = self.feature_selector.transform(X_scaled)

                for name, model in self.sklearn_models.items():
                    y_pred = model.predict(X_selected)
                    sklearn_metrics[name] = {
                        'mae': mean_absolute_error(y, y_pred),
                        'rmse': np.sqrt(mean_squared_error(y, y_pred)),
                        'r2': r2_score(y, y_pred)
                    }

            self.training_metrics = {
                'prophet': prophet_metrics,
                'sklearn': sklearn_metrics,
                'ensemble_weights': self.ensemble_weights,
                'training_samples': len(df),
                'feature_count': len(self.feature_names),
                'feature_names': self.feature_names,
                'last_trained': datetime.now()
            }

            logger.info(f"Enhanced model metrics calculated for {self.destination_id}")

        except Exception as e:
            logger.error(f"Error calculating training metrics: {e}")

    def load_model(self) -> bool:
        """Load trained enhanced model from disk"""
        try:
            if os.path.exists(self.prophet_path):
                self.prophet_model = joblib.load(self.prophet_path)

            if os.path.exists(self.sklearn_path):
                sklearn_data = joblib.load(self.sklearn_path)
                self.sklearn_models = sklearn_data.get('models', {})
                self.ensemble_weights = sklearn_data.get('weights', {})

            if os.path.exists(self.scaler_path):
                self.scaler = joblib.load(self.scaler_path)

            if os.path.exists(self.metrics_path):
                self.training_metrics = joblib.load(self.metrics_path)

            self.is_trained = True
            self.last_trained = datetime.now()
            logger.info(f"Loaded enhanced model for destination {self.destination_id}")
            return True

        except Exception as e:
            logger.error(f"Error loading enhanced model: {e}")
            return False

    def save_model(self):
        """Save trained enhanced model to disk"""
        try:
            # Save Prophet model
            if self.prophet_model is not None:
                joblib.dump(self.prophet_model, self.prophet_path)

            # Save sklearn models and weights
            sklearn_data = {
                'models': self.sklearn_models,
                'weights': self.ensemble_weights
            }
            joblib.dump(sklearn_data, self.sklearn_path)

            # Save scaler
            joblib.dump(self.scaler, self.scaler_path)

            # Save metrics
            joblib.dump(self.training_metrics, self.metrics_path)

            logger.info(f"Saved enhanced model for destination {self.destination_id}")

        except Exception as e:
            logger.error(f"Error saving enhanced model: {e}")

    def predict_etd(self, current_time: datetime, seats_needed: int,
                   current_queue_data: pd.DataFrame) -> Dict[str, Any]:
        """Predict ETD based on current conditions using ML models"""
        if not self.is_trained:
            return self._get_fallback_etd(current_queue_data, seats_needed)

        try:
            # Create future dataframe for prediction
            future_df = self._create_prediction_dataframe(
                current_time, seats_needed, current_queue_data
            )

            if future_df.empty:
                return self._get_fallback_etd(current_queue_data, seats_needed)

            # Make prediction using enhanced AI
            ai_result = self.predict(future_df)

            if ai_result['prediction'] is None:
                return self._get_fallback_etd(current_queue_data, seats_needed)

            # Convert prediction to ETD format
            etd_estimate = ai_result['prediction']
            confidence = ai_result['confidence']

            # Apply realistic constraints based on queue data
            if not current_queue_data.empty:
                suitable_vehicles = current_queue_data[current_queue_data['available_seats'] >= seats_needed]
                
                if not suitable_vehicles.empty:
                    best_vehicle = suitable_vehicles.sort_values('queue_position').iloc[0]
                    queue_position = best_vehicle['queue_position']
                    
                    # Apply realistic constraints based on queue position
                    if queue_position == 1:
                        # Immediate departure - minimum 5 minutes, cap at 15 minutes
                        etd_estimate = max(0.08, min(etd_estimate, 0.25))  # 5-15 minutes
                    elif queue_position <= 3:
                        # Short wait - minimum 8 minutes, cap at 30 minutes
                        etd_estimate = max(0.13, min(etd_estimate, 0.5))  # 8-30 minutes
                    else:
                        # Longer wait - minimum 15 minutes, cap at 30 minutes
                        etd_estimate = max(0.25, min(etd_estimate, 0.5))  # 15-30 minutes
                else:
                    # No suitable vehicles - minimum 10 minutes, cap at 30 minutes
                    etd_estimate = max(0.17, min(etd_estimate, 0.5))  # 10-30 minutes
            else:
                # No queue data - minimum 5 minutes, cap at 15 minutes
                etd_estimate = max(0.08, min(etd_estimate, 0.25))  # 5-15 minutes

            # Calculate confidence intervals
            confidence_range = 0.2  # 20% range for more precise predictions
            etd_lower = etd_estimate * (1 - confidence_range * (1 - confidence))
            etd_upper = etd_estimate * (1 + confidence_range * (1 - confidence))

            # Convert to datetime
            predicted_etd = current_time + timedelta(hours=etd_estimate)

            result = {
                'estimated_etd': predicted_etd,
                'etd_hours': etd_estimate,
                'confidence_lower_hours': etd_lower,
                'confidence_upper_hours': etd_upper,
                'confidence_level': confidence,
                'model_used': 'enhanced_ai_prophet_sklearn',
                'destination_id': self.destination_id,
                'seats_requested': seats_needed,
                'prediction_time': current_time,
                'ai_details': {
                    'method': ai_result['method'],
                    'prophet_prediction': ai_result.get('prophet_prediction'),
                    'sklearn_prediction': ai_result.get('sklearn_prediction'),
                    'ensemble_weights': ai_result.get('ensemble_weights', {}),
                    'training_metrics': self.training_metrics
                }
            }

            logger.info(f"Enhanced AI predicted ETD: {predicted_etd} ({etd_estimate:.2f} hours, confidence: {confidence:.2f})")
            return result

        except Exception as e:
            logger.error(f"Error predicting ETD with enhanced AI: {e}")
            return self._get_fallback_etd(current_queue_data, seats_needed)

    def _create_prediction_dataframe(self, current_time: datetime, seats_needed: int,
                                   queue_data: pd.DataFrame) -> pd.DataFrame:
        """Create dataframe for prediction"""
        try:
            # Calculate queue position and available seats
            if not queue_data.empty:
                # Find the best vehicle for the requested seats
                suitable_vehicles = queue_data[
                    queue_data['available_seats'] >= seats_needed
                ].sort_values('queue_position')

                if not suitable_vehicles.empty:
                    vehicle = suitable_vehicles.iloc[0]
                    queue_position = vehicle['queue_position']
                    available_seats = vehicle['available_seats']
                    booking_density = (vehicle['total_seats'] - vehicle['available_seats']) / vehicle['total_seats']
                else:
                    # No suitable vehicle, estimate based on average
                    queue_position = queue_data['queue_position'].max() + 1
                    available_seats = queue_data['available_seats'].mean()
                    booking_density = 0.8  # Assume high density
            else:
                # No queue data available
                queue_position = 1
                available_seats = 50  # Default
                booking_density = 0.5

            # Create single row prediction dataframe
            future_df = pd.DataFrame({
                'ds': [current_time],
                'seats_booked': [seats_needed],
                'queue_position': [queue_position],
                'booking_density': [booking_density]
            })

            return future_df

        except Exception as e:
            logger.error(f"Error creating prediction dataframe: {e}")
            return pd.DataFrame()

    def _get_fallback_etd(self, queue_data: pd.DataFrame, seats_needed: int = 1) -> Dict[str, Any]:
        """Provide fallback ETD when AI model is not available"""
        current_time = datetime.now()

        if not queue_data.empty:
            # Find suitable vehicles for the requested seats
            suitable_vehicles = queue_data[queue_data['available_seats'] >= seats_needed]
            
            if not suitable_vehicles.empty:
                # Use the best available vehicle (lowest queue position)
                best_vehicle = suitable_vehicles.sort_values('queue_position').iloc[0]
                queue_position = best_vehicle['queue_position']
                
                # More realistic ETD calculation based on queue position
                if queue_position == 1:
                    estimated_hours = 0.08  # 5 minutes for immediate departure
                elif queue_position <= 3:
                    estimated_hours = 0.15 + (queue_position - 1) * 0.08  # 9-21 minutes for positions 2-3
                else:
                    estimated_hours = 0.35 + (queue_position - 3) * 0.05  # 21-30 minutes for higher positions
                
                # Cap at maximum 30 minutes (0.5 hours)
                estimated_hours = min(estimated_hours, 0.5)
            else:
                # No suitable vehicles, estimate based on queue length
                avg_queue_length = len(queue_data)
                estimated_vehicles_needed = max(1, seats_needed / queue_data['total_seats'].mean())
                # More realistic: max 30 minutes wait + time for additional vehicles
                estimated_hours = min(0.5, (avg_queue_length + estimated_vehicles_needed) * 0.15)  # 9 min per vehicle, max 30 min
        else:
            estimated_hours = 0.08  # Default 5 minutes for immediate departure

        # Add minimal buffer time
        estimated_hours = max(estimated_hours, 0.08)  # At least 5 minutes

        estimated_etd = current_time + timedelta(hours=estimated_hours)

        return {
            'estimated_etd': estimated_etd,
            'etd_hours': estimated_hours,
            'confidence_lower_hours': estimated_hours * 0.8,
            'confidence_upper_hours': estimated_hours * 1.2,
            'confidence_level': 0.7,
            'model_used': 'fallback_queue_based',
            'destination_id': self.destination_id,
            'seats_requested': seats_needed,
            'prediction_time': current_time
        }

    def get_model_info(self) -> Dict[str, Any]:
        """Get comprehensive model information"""
        return {
            'destination_id': self.destination_id,
            'is_trained': self.is_trained,
            'last_trained': self.last_trained,
            'training_metrics': self.training_metrics,
            'ensemble_weights': self.ensemble_weights,
            'feature_count': len(self.feature_names),
            'prophet_available': self.prophet_model is not None,
            'sklearn_models_count': len(self.sklearn_models),
            'model_paths': {
                'prophet': self.prophet_path,
                'sklearn': self.sklearn_path,
                'scaler': self.scaler_path,
                'metrics': self.metrics_path
            }
        }