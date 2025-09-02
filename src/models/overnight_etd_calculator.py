import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, List
import logging
from src.utils.database import DatabaseConnector
from src.models.enhanced_ai_model import EnhancedAIModel
import re
from sqlalchemy import text

logger = logging.getLogger(__name__)

class OvernightETDCalculator:
    """Calculate ETD for overnight queues based on station opening hours and queue data"""
    
    def __init__(self):
        self.db = DatabaseConnector()
        self.enhanced_models = {}  # Cache for enhanced AI models
        
    def get_station_opening_time(self, station_id: str) -> Optional[datetime]:
        """Get station opening time from database"""
        try:
            query = text("""
            SELECT opening_time FROM station_config 
            WHERE station_id = :station_id AND is_operational = true
            """)
            with self.db.engine.connect() as conn:
                result = conn.execute(query, {'station_id': station_id}).fetchone()
                
            if result and result[0]:
                # Parse opening time (e.g., "06:00")
                opening_time_str = result[0]
                # Get today's date and combine with opening time
                today = datetime.now().date()
                opening_time = datetime.strptime(opening_time_str, "%H:%M").time()
                return datetime.combine(today, opening_time)
            
            return None
            
        except Exception as e:
            logger.error(f"Error getting station opening time for {station_id}: {e}")
            return None
    
    def get_overnight_queue_data(self, destination_id: str) -> pd.DataFrame:
        """Get overnight queue data for a destination"""
        try:
            query = text("""
            SELECT 
                vq.id, vq.vehicle_id, vq.destination_id, vq.destination_name,
                vq."queueType", vq.queue_position, vq.status, vq.entered_at,
                vq.available_seats, vq.total_seats, vq.base_price,
                vq.estimated_departure, vq.actual_departure,
                v.license_plate, v.capacity
            FROM vehicle_queue vq
            JOIN vehicles v ON vq.vehicle_id = v.id
            WHERE vq.destination_id = :destination_id 
            AND vq."queueType" = 'OVERNIGHT'
            AND vq.status = 'WAITING'
            ORDER BY vq.queue_position ASC
            """)
            
            with self.db.engine.connect() as conn:
                df = pd.read_sql_query(query, conn, params={'destination_id': destination_id})
            
            return df
            
        except Exception as e:
            logger.error(f"Error getting overnight queue data for {destination_id}: {e}")
            return pd.DataFrame()
    
    def calculate_overnight_etd(self, destination_id: str, seats_needed: int, 
                               current_time: datetime) -> Dict[str, Any]:
        """Calculate ETD for overnight queue based on station opening and queue position"""
        
        # Get station opening time
        station_id = destination_id.replace('-main-station', '')  # Extract station ID
        opening_time = self.get_station_opening_time(station_id)
        
        if not opening_time:
            logger.warning(f"No station config found for {station_id}, using default 06:00")
            opening_time = datetime.now().replace(hour=6, minute=0, second=0, microsecond=0)
        
        # Get overnight queue data
        queue_data = self.get_overnight_queue_data(destination_id)
        
        if queue_data.empty:
            # No overnight queue, return opening time + minimal wait
            estimated_etd = opening_time + timedelta(minutes=5)
            return {
                'estimated_etd': estimated_etd,
                'etd_hours': (estimated_etd - current_time).total_seconds() / 3600,
                'confidence_lower_hours': 0.08,  # 5 minutes
                'confidence_upper_hours': 0.17,  # 10 minutes
                'confidence_level': 0.8,
                'model_used': 'overnight_opening_time',
                'destination_id': destination_id,
                'seats_requested': seats_needed,
                'prediction_time': current_time,
                'overnight_info': {
                    'is_overnight': True,
                    'station_opening_time': opening_time,
                    'queue_length': 0,
                    'queue_position': None,
                    'estimated_departure_after_opening': '5 minutes'
                }
            }
        
        # Find suitable vehicle for the requested seats
        suitable_vehicles = queue_data[queue_data['available_seats'] >= seats_needed]
        
        if suitable_vehicles.empty:
            # No suitable vehicles, estimate based on queue length
            avg_queue_length = len(queue_data)
            estimated_vehicles_needed = max(1, seats_needed / queue_data['total_seats'].mean())
            # Estimate time after opening
            estimated_minutes_after_opening = (avg_queue_length + estimated_vehicles_needed) * 10  # 10 min per vehicle
            estimated_etd = opening_time + timedelta(minutes=estimated_minutes_after_opening)
            
            return {
                'estimated_etd': estimated_etd,
                'etd_hours': (estimated_etd - current_time).total_seconds() / 3600,
                'confidence_lower_hours': 0.5,  # 30 minutes
                'confidence_upper_hours': 2.0,  # 2 hours
                'confidence_level': 0.6,
                'model_used': 'overnight_queue_estimate',
                'destination_id': destination_id,
                'seats_requested': seats_needed,
                'prediction_time': current_time,
                'overnight_info': {
                    'is_overnight': True,
                    'station_opening_time': opening_time,
                    'queue_length': len(queue_data),
                    'queue_position': None,
                    'estimated_departure_after_opening': f'{estimated_minutes_after_opening} minutes',
                    'no_suitable_vehicles': True
                }
            }
        
        # Use ML model for overnight prediction
        try:
            # Get or create enhanced AI model for this destination
            if destination_id not in self.enhanced_models:
                self.enhanced_models[destination_id] = EnhancedAIModel(destination_id)
            
            model = self.enhanced_models[destination_id]
            
            # Create overnight-specific prediction data
            prediction_data = self._create_overnight_prediction_data(
                opening_time, queue_data, seats_needed, current_time
            )
            
            # Make ML prediction
            ml_result = model.predict_etd(current_time, seats_needed, queue_data)
            
            # Adjust prediction based on opening time
            if ml_result['etd_hours'] < 0.1:  # If ML predicts less than 6 minutes
                # Use queue position to calculate realistic time after opening
                best_vehicle = suitable_vehicles.sort_values('queue_position').iloc[0]
                queue_position = best_vehicle['queue_position']
                
                # Calculate time after opening based on queue position
                if queue_position == 1:
                    minutes_after_opening = 5  # First vehicle leaves 5 minutes after opening
                elif queue_position <= 3:
                    minutes_after_opening = 10 + (queue_position - 1) * 8  # 10-26 minutes
                else:
                    minutes_after_opening = 30 + (queue_position - 3) * 5  # 30+ minutes
                
                estimated_etd = opening_time + timedelta(minutes=minutes_after_opening)
                etd_hours = (estimated_etd - current_time).total_seconds() / 3600
                
            else:
                # Use ML prediction but ensure it's after opening time
                ml_etd = current_time + timedelta(hours=ml_result['etd_hours'])
                if ml_etd < opening_time:
                    # ML prediction is before opening, adjust to opening + queue position
                    best_vehicle = suitable_vehicles.sort_values('queue_position').iloc[0]
                    queue_position = best_vehicle['queue_position']
                    minutes_after_opening = max(5, queue_position * 8)
                    estimated_etd = opening_time + timedelta(minutes=minutes_after_opening)
                    etd_hours = (estimated_etd - current_time).total_seconds() / 3600
                else:
                    estimated_etd = ml_etd
                    etd_hours = ml_result['etd_hours']
            
            # Get queue position for the best vehicle
            best_vehicle = suitable_vehicles.sort_values('queue_position').iloc[0]
            queue_position = best_vehicle['queue_position']
            
            return {
                'estimated_etd': estimated_etd,
                'etd_hours': etd_hours,
                'confidence_lower_hours': etd_hours * 0.8,
                'confidence_upper_hours': etd_hours * 1.2,
                'confidence_level': 0.8,
                'model_used': 'overnight_enhanced_ai_prophet_sklearn',
                'destination_id': destination_id,
                'seats_requested': seats_needed,
                'prediction_time': current_time,
                'overnight_info': {
                    'is_overnight': True,
                    'station_opening_time': opening_time,
                    'queue_length': len(queue_data),
                    'queue_position': queue_position,
                    'estimated_departure_after_opening': f'{int((estimated_etd - opening_time).total_seconds() / 60)} minutes',
                    'vehicle_license_plate': best_vehicle['license_plate'],
                    'vehicle_available_seats': best_vehicle['available_seats'],
                    'ml_prediction_used': True
                }
            }
            
        except Exception as e:
            logger.error(f"Error in ML overnight prediction for {destination_id}: {e}")
            # Fallback to queue position calculation
            return self._calculate_overnight_fallback(
                destination_id, seats_needed, current_time, opening_time, queue_data
            )
    
    def _create_overnight_prediction_data(self, opening_time: datetime, 
                                        queue_data: pd.DataFrame, seats_needed: int,
                                        current_time: datetime) -> pd.DataFrame:
        """Create prediction data for overnight ETD"""
        if queue_data.empty:
            return pd.DataFrame()
        
        # Create synthetic overnight data for ML training
        overnight_data = []
        
        for i, vehicle in queue_data.iterrows():
            # Calculate time after opening based on queue position
            queue_position = vehicle['queue_position']
            
            if queue_position == 1:
                minutes_after_opening = 5
            elif queue_position <= 3:
                minutes_after_opening = 10 + (queue_position - 1) * 8
            else:
                minutes_after_opening = 30 + (queue_position - 3) * 5
            
            # Create prediction point
            prediction_time = opening_time + timedelta(minutes=minutes_after_opening)
            etd_hours = (prediction_time - current_time).total_seconds() / 3600
            
            overnight_data.append({
                'ds': current_time,
                'y': etd_hours,
                'queue_position': queue_position,
                'available_seats': vehicle['available_seats'],
                'total_seats': vehicle['total_seats'],
                'seats_needed': seats_needed,
                'minutes_after_opening': minutes_after_opening,
                'is_overnight': 1,
                'hour_of_day': opening_time.hour,
                'day_of_week': opening_time.weekday(),
                'month': opening_time.month
            })
        
        return pd.DataFrame(overnight_data)
    
    def _calculate_overnight_fallback(self, destination_id: str, seats_needed: int,
                                     current_time: datetime, opening_time: datetime,
                                     queue_data: pd.DataFrame) -> Dict[str, Any]:
        """Fallback calculation for overnight ETD"""
        
        if queue_data.empty:
            estimated_etd = opening_time + timedelta(minutes=5)
        else:
            suitable_vehicles = queue_data[queue_data['available_seats'] >= seats_needed]
            
            if suitable_vehicles.empty:
                # No suitable vehicles
                estimated_minutes_after_opening = len(queue_data) * 10
                estimated_etd = opening_time + timedelta(minutes=estimated_minutes_after_opening)
            else:
                # Use queue position
                best_vehicle = suitable_vehicles.sort_values('queue_position').iloc[0]
                queue_position = best_vehicle['queue_position']
                
                if queue_position == 1:
                    minutes_after_opening = 5
                elif queue_position <= 3:
                    minutes_after_opening = 10 + (queue_position - 1) * 8
                else:
                    minutes_after_opening = 30 + (queue_position - 3) * 5
                
                estimated_etd = opening_time + timedelta(minutes=minutes_after_opening)
        
        etd_hours = (estimated_etd - current_time).total_seconds() / 3600
        
        return {
            'estimated_etd': estimated_etd,
            'etd_hours': etd_hours,
            'confidence_lower_hours': etd_hours * 0.8,
            'confidence_upper_hours': etd_hours * 1.2,
            'confidence_level': 0.7,
            'model_used': 'overnight_fallback',
            'destination_id': destination_id,
            'seats_requested': seats_needed,
            'prediction_time': current_time,
            'overnight_info': {
                'is_overnight': True,
                'station_opening_time': opening_time,
                'queue_length': len(queue_data),
                'queue_position': queue_data.iloc[0]['queue_position'] if not queue_data.empty else None,
                'estimated_departure_after_opening': f'{int((estimated_etd - opening_time).total_seconds() / 60)} minutes',
                'fallback_used': True
            }
        } 