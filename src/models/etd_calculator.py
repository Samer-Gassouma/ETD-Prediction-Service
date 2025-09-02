import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from typing import Dict, Any, Optional, List
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from .universal_etd_model import UniversalETDModel
from utils.database import DatabaseConnector
# Removed unused imports - DataProcessor and OvernightQueueUtils are no longer needed
from config.settings import ETA_PARAMS
from src.models.overnight_etd_calculator import OvernightETDCalculator

logger = logging.getLogger(__name__)

class ETDCalculator:
    """Calculate Estimated Time of Departure (ETD) for vehicles"""
    
    def __init__(self):
        self.db = DatabaseConnector()
        self.universal_model = UniversalETDModel()  # Single universal model for all destinations
        self.overnight_calculator = OvernightETDCalculator()
        # Removed OvernightQueueUtils - functionality moved to OvernightETDCalculator
        
        # Load the universal model
        self.universal_model.load_model()
        
    def get_etd_prediction(self, destination_id: str, seats_needed: int = 1) -> Dict[str, Any]:
        """Get ETD prediction for a destination"""
        logger.info(f"Calculating ETD for destination {destination_id}, seats: {seats_needed}")
        
        current_time = datetime.now()
        
        # Get current queue data
        queue_data = self._get_current_queue_data(destination_id)
        
        # Get station configuration
        station_config = self._get_station_config(destination_id)
        
        # Check if this is an overnight queue scenario
        if self._is_overnight_scenario(queue_data, current_time):
            logger.info(f"Overnight scenario detected for {destination_id}")
            return self.overnight_calculator.calculate_overnight_etd(
                destination_id, seats_needed, current_time
            )
        
        # Regular ETD calculation
        if queue_data.empty:
            # No queue data available, use fallback
            return self._calculate_fallback_etd(destination_id, seats_needed, queue_data, current_time)
        
        # Use universal AI model for prediction
        try:
            etd_result = self.universal_model.predict_etd(current_time, seats_needed, queue_data, destination_id)
            
        except Exception as e:
            logger.error(f"Error using universal AI model for {destination_id}: {e}")
            # Fallback to queue-based calculation
            etd_result = self._calculate_fallback_etd(destination_id, seats_needed, queue_data, current_time)
        
        # Enhance with queue data
        etd_result = self._enhance_etd_with_queue_data(etd_result, queue_data, seats_needed)
        
        # Overnight info enhancement is now handled by OvernightETDCalculator
        logger.info(f"ETD calculation completed for {destination_id}")
        
        return etd_result
    
    def get_regular_queue_etd(self, destination_id: str, seats_needed: int = 1) -> Dict[str, Any]:
        """Get ETD prediction for regular queue only (ignoring overnight scenarios)"""
        logger.info(f"Calculating regular queue ETD for destination {destination_id}, seats: {seats_needed}")
        
        current_time = datetime.now()
        
        # Get current queue data (only regular queue)
        queue_data = self._get_regular_queue_data(destination_id)
        
        # Regular ETD calculation (no overnight logic)
        if queue_data.empty:
            # No queue data available, use fallback
            return self._calculate_fallback_etd(destination_id, seats_needed, queue_data, current_time)
        
        # Use universal AI model for prediction
        try:
            etd_result = self.universal_model.predict_etd(current_time, seats_needed, queue_data, destination_id)
            
        except Exception as e:
            logger.error(f"Error using universal AI model for {destination_id}: {e}")
            # Fallback to queue-based calculation
            etd_result = self._calculate_fallback_etd(destination_id, seats_needed, queue_data, current_time)
        
        # Enhance with queue data
        etd_result = self._enhance_etd_with_queue_data(etd_result, queue_data, seats_needed)
        
        return etd_result

    def get_overnight_queue_etd(self, destination_id: str, seats_needed: int = 1) -> Dict[str, Any]:
        """Get ETD prediction for overnight queue only (starts from station opening time)"""
        logger.info(f"Calculating overnight queue ETD for destination {destination_id}, seats: {seats_needed}")
        
        current_time = datetime.now()
        
        # Use the overnight calculator directly
        return self.overnight_calculator.calculate_overnight_etd(
            destination_id, seats_needed, current_time
        )

    def _is_overnight_scenario(self, queue_data: pd.DataFrame, current_time: datetime) -> bool:
        """Check if this is an overnight queue scenario"""
        # Check if current time is between 22:00 and 06:00 (overnight hours)
        current_hour = current_time.hour
        is_overnight_hours = current_hour >= 22 or current_hour < 6
        
        # Check if there are overnight queue entries
        has_overnight_queues = False
        if not queue_data.empty:
            has_overnight_queues = any(queue_data['queueType'] == 'OVERNIGHT')
        
        return is_overnight_hours or has_overnight_queues

    def _get_current_queue_data(self, destination_id: str) -> pd.DataFrame:
        """Fetch current queue status for a destination"""
        return self.db.fetch_current_queue_status(destination_id)

    def _get_station_config(self, destination_id: str) -> pd.DataFrame:
        """Fetch station configuration for a destination"""
        return self.db.get_station_config(destination_id)

    def _get_regular_queue_data(self, destination_id: str) -> pd.DataFrame:
        """Fetch current regular queue status for a destination (exclude overnight)"""
        all_queue_data = self.db.fetch_current_queue_status(destination_id)
        
        # Filter out overnight queue entries
        if not all_queue_data.empty:
            regular_queue_data = all_queue_data[all_queue_data['queueType'] != 'OVERNIGHT']
            return regular_queue_data
        else:
            return all_queue_data

    def _calculate_fallback_etd(self, destination_id: str, seats_needed: int,
                               queue_data: pd.DataFrame, current_time: datetime) -> Dict[str, Any]:
        """Calculate fallback ETD when model is not available"""
        logger.info(f"Using fallback ETD calculation for destination {destination_id}")

        if queue_data.empty:
            # No queue data available - assume immediate departure
            estimated_hours = 0.08  # 5 minutes for immediate departure
        else:
            # Calculate based on queue position and vehicle availability
            suitable_vehicles = queue_data[queue_data['available_seats'] >= seats_needed]

            if suitable_vehicles.empty:
                # No suitable vehicles, estimate based on all vehicles
                avg_queue_length = len(queue_data)
                estimated_vehicles_needed = max(1, seats_needed / queue_data['total_seats'].mean())
                # More realistic: max 30 minutes wait + time for additional vehicles
                estimated_hours = min(0.5, (avg_queue_length + estimated_vehicles_needed) * 0.15)  # 9 min per vehicle, max 30 min
            else:
                # Use the best available vehicle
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
            'destination_id': destination_id,
            'seats_requested': seats_needed,
            'prediction_time': current_time,
            'queue_info': {
                'total_vehicles': len(queue_data),
                'suitable_vehicles': len(queue_data[queue_data['available_seats'] >= seats_needed]) if not queue_data.empty else 0
            }
        }

    def _enhance_etd_with_queue_data(self, etd_result: Dict[str, Any],
                                   queue_data: pd.DataFrame, seats_needed: int) -> Dict[str, Any]:
        """Enhance ETD prediction with real-time queue information"""
        if queue_data.empty:
            return etd_result

        try:
            # Find suitable vehicles
            suitable_vehicles = queue_data[queue_data['available_seats'] >= seats_needed]

            if suitable_vehicles.empty:
                # Calculate how many more vehicles are needed
                total_available_seats = queue_data['available_seats'].sum()
                vehicles_needed = max(1, np.ceil((seats_needed - total_available_seats) / queue_data['total_seats'].mean()))

                etd_result['additional_vehicles_needed'] = int(vehicles_needed)
                etd_result['queue_status'] = 'waiting_for_vehicles'
            else:
                # Get the best option
                best_vehicle = suitable_vehicles.sort_values('queue_position').iloc[0]
                etd_result['best_vehicle_position'] = int(best_vehicle['queue_position'])
                etd_result['best_vehicle_available_seats'] = int(best_vehicle['available_seats'])
                etd_result['queue_status'] = 'vehicle_available'

            # Add queue statistics
            etd_result['queue_info'] = {
                'total_vehicles': len(queue_data),
                'avg_available_seats': float(queue_data['available_seats'].mean()),
                'total_available_seats': int(queue_data['available_seats'].sum()),
                'suitable_vehicles': len(suitable_vehicles)
            }

        except Exception as e:
            logger.error(f"Error enhancing ETD with queue data: {e}")

        return etd_result

    def get_multiple_etd_predictions(self, destination_ids: List[str],
                                   seats_needed: int) -> Dict[str, Dict[str, Any]]:
        """Get ETD predictions for multiple destinations"""
        results = {}

        for destination_id in destination_ids:
            try:
                etd_result = self.get_etd_prediction(destination_id, seats_needed)
                results[destination_id] = etd_result
            except Exception as e:
                logger.error(f"Error getting ETD for destination {destination_id}: {e}")
                results[destination_id] = {
                    'error': str(e),
                    'destination_id': destination_id,
                    'seats_requested': seats_needed
                }

        return results

    def get_model_performance(self, destination_id: str) -> Dict[str, Any]:
        """Get performance metrics for a destination's model"""
        model = self._get_or_create_model(destination_id)

        if model is None:
            return {
                'destination_id': destination_id,
                'model_status': 'not_available',
                'error': 'No model available for this destination'
            }

        model_info = model.get_model_info()

        return {
            'destination_id': destination_id,
            'model_status': 'available' if model.is_trained else 'not_trained',
            'training_metrics': model_info.get('training_metrics', {}),
            'last_trained': model_info.get('last_trained'),
            'data_points': model_info.get('training_metrics', {}).get('training_samples', 0)
        }

    def retrain_all_models(self):
        """Retrain all cached models"""
        logger.info("Retraining all models")

        for destination_id in list(self.models.keys()):
            try:
                model = self.models[destination_id]
                self._retrain_model(model, destination_id)
            except Exception as e:
                logger.error(f"Error retraining model for {destination_id}: {e}")

    def cleanup_old_models(self, max_age_hours: int = 24):
        """Clean up old model cache entries"""
        current_time = datetime.now()
        to_remove = []

        for destination_id, last_update in self.last_model_update.items():
            age_hours = (current_time - last_update).total_seconds() / 3600
            if age_hours > max_age_hours:
                to_remove.append(destination_id)

        for destination_id in to_remove:
            if destination_id in self.models:
                del self.models[destination_id]
            if destination_id in self.last_model_update:
                del self.last_model_update[destination_id]
            logger.info(f"Cleaned up model cache for destination {destination_id}")

        if to_remove:
            logger.info(f"Cleaned up {len(to_remove)} old model cache entries")