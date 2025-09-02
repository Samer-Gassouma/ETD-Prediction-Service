#!/usr/bin/env python3
"""
Train Universal ETD Model
Trains a single Prophet + scikit-learn model for all destinations
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import sys
import os

# Add the project root to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.models.universal_etd_model import UniversalETDModel

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_training_data():
    """Create comprehensive training data for all destinations"""
    logger.info("Creating training data for universal model...")
    
    # Generate synthetic data for multiple destinations
    destinations = ['tunis-main-station', 'gafsa-main-station', 'sfax-main-station']
    
    all_data = []
    
    for destination in destinations:
        logger.info(f"Generating data for {destination}")
        
        # Generate 1 month of hourly data (instead of 6 months)
        start_date = datetime(2024, 1, 1)
        end_date = datetime(2024, 2, 1)
        date_range = pd.date_range(start=start_date, end=end_date, freq='H')
        
        for date in date_range:
            # Base ETD varies by destination and time
            hour = date.hour
            day_of_week = date.weekday()
            month = date.month
            
            # Base ETD calculation
            base_etd = 0.08  # 5 minutes minimum
            
            # Add time-based variations
            if hour in [7, 8, 9, 17, 18, 19]:  # Rush hours
                base_etd += 0.05  # +3 minutes
            elif hour in [0, 1, 2, 3, 4, 5]:  # Night hours
                base_etd += 0.1   # +6 minutes
            
            # Add day-of-week variations
            if day_of_week >= 5:  # Weekend
                base_etd += 0.03  # +2 minutes
            
            # Add seasonal variations
            if month in [6, 7, 8]:  # Summer
                base_etd += 0.02  # +1 minute
            
            # Add destination-specific variations
            if destination == 'tunis-main-station':
                base_etd += 0.02  # +1 minute (busier)
            elif destination == 'gafsa-main-station':
                base_etd += 0.01  # +0.5 minutes
            elif destination == 'sfax-main-station':
                base_etd += 0.04  # +2 minutes (longer routes)
            
            # Add some randomness
            noise = np.random.normal(0, 0.02)
            base_etd += noise
            
            # Ensure minimum and maximum bounds
            base_etd = max(0.08, min(0.5, base_etd))  # 5-30 minutes
            
            # Generate multiple records with different seat requirements (reduced set)
            for seats_needed in [1, 2, 4, 8, 12]:
                # Adjust ETD based on seat requirements
                seat_adjustment = (seats_needed - 1) * 0.01  # +1 minute per additional seat
                adjusted_etd = base_etd + seat_adjustment
                adjusted_etd = max(0.08, min(0.5, adjusted_etd))
                
                # Generate queue position (1-10)
                queue_position = np.random.randint(1, 11)
                
                # Calculate booking density
                total_seats = np.random.randint(10, 25)
                booking_density = seats_needed / max(total_seats, 1)
                
                record = {
                    'ds': date,
                    'y': adjusted_etd,
                    'destination_id': destination,
                    'seats_booked': seats_needed,
                    'queue_position': queue_position,
                    'booking_density': booking_density
                }
                
                all_data.append(record)
    
    # Create DataFrame
    df = pd.DataFrame(all_data)
    logger.info(f"Created training data with {len(df)} records for {len(destinations)} destinations")
    
    return df

def train_universal_model():
    """Train the universal ETD model"""
    try:
        logger.info("Starting universal ETD model training...")
        
        # Create training data
        training_data = create_training_data()
        
        # Initialize universal model
        universal_model = UniversalETDModel()
        
        # Train the model
        success = universal_model.train(training_data, force_retrain=True)
        
        if success:
            logger.info("✅ Universal ETD model trained successfully!")
            logger.info(f"Model saved to: {universal_model.base_path}")
            
            # Test the model with a few predictions
            logger.info("Testing universal model predictions...")
            
            test_destinations = ['tunis-main-station', 'gafsa-main-station', 'sfax-main-station']
            current_time = datetime.now()
            
            for dest in test_destinations:
                # Create dummy queue data
                queue_data = pd.DataFrame({
                    'available_seats': [10, 8, 12],
                    'total_seats': [15, 12, 18]
                })
                
                result = universal_model.predict_etd(current_time, 2, queue_data, dest)
                logger.info(f"{dest}: {result['etd_hours']:.2f} hours ({result['etd_hours']*60:.1f} minutes) - {result['model_used']}")
            
            return True
        else:
            logger.error("❌ Failed to train universal ETD model")
            return False
            
    except Exception as e:
        logger.error(f"Error training universal model: {e}")
        return False

if __name__ == "__main__":
    logger.info("🚀 Starting Universal ETD Model Training")
    logger.info("=" * 50)
    
    success = train_universal_model()
    
    if success:
        logger.info("🎉 Universal ETD model training completed successfully!")
        logger.info("The model is now ready to use for all destinations.")
    else:
        logger.error("💥 Universal ETD model training failed!")
        sys.exit(1) 