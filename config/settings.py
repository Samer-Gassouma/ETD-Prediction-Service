import os
from dotenv import load_dotenv

load_dotenv()

# Database Configuration
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://ivan:Lost2409@localhost:5432/louaj_node")

# Model Configuration
MODEL_SAVE_PATH = os.path.join(os.path.dirname(__file__), "../src/models/saved_models")
DATA_CACHE_PATH = os.path.join(os.path.dirname(__file__), "../src/data/cache")

# Prophet Model Parameters
PROPHET_PARAMS = {
    'changepoint_prior_scale': 0.05,
    'seasonality_prior_scale': 10.0,
    'holidays_prior_scale': 10.0,
    'seasonality_mode': 'additive',
    'changepoint_range': 0.8,
    'yearly_seasonality': True,
    'weekly_seasonality': True,
    'daily_seasonality': True
}

# ETA Calculation Parameters
ETA_PARAMS = {
    'min_prediction_hours': 1,
    'max_prediction_hours': 24,
    'confidence_interval': 0.95,
    'min_data_points': 50,
    'retrain_interval_hours': 6
}

# Station and Route Configuration
STATION_TIME_ZONES = {
    'default': 'Africa/Tunis'
}

# Logging Configuration
LOG_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'file': 'eta_prediction.log'
}