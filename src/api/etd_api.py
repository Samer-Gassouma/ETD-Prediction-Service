from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from datetime import datetime
from typing import List, Optional, Dict, Any
import logging
import pandas as pd
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.etd_calculator import ETDCalculator

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Louage ETD Prediction API",
    description="API for predicting estimated time of departure for louage bookings",
    version="1.0.0"
)

# Initialize ETD calculator
etd_calculator = ETDCalculator()

# Pydantic models
class ETDPredictionRequest(BaseModel):
    destination_id: str = Field(..., description="ID of the destination station")
    seats_needed: int = Field(..., gt=0, le=50, description="Number of seats needed")
    current_time: Optional[datetime] = Field(None, description="Current time for prediction (defaults to now)")

class MultipleETDPredictionRequest(BaseModel):
    destination_ids: List[str] = Field(..., description="List of destination station IDs")
    seats_needed: int = Field(..., gt=0, le=50, description="Number of seats needed")
    current_time: Optional[datetime] = Field(None, description="Current time for prediction (defaults to now)")

class ETDPredictionResponse(BaseModel):
    estimated_etd: datetime
    etd_hours: float
    confidence_lower_hours: float
    confidence_upper_hours: float
    confidence_level: float
    model_used: str
    destination_id: str
    seats_requested: int
    prediction_time: datetime
    queue_info: Optional[Dict[str, Any]] = None
    best_vehicle_position: Optional[int] = None
    best_vehicle_available_seats: Optional[int] = None
    queue_status: Optional[str] = None
    additional_vehicles_needed: Optional[int] = None

class MultipleETDPredictionResponse(BaseModel):
    predictions: Dict[str, ETDPredictionResponse]
    request_time: datetime
    total_destinations: int

class ModelPerformanceResponse(BaseModel):
    destination_id: str
    model_status: str
    training_metrics: Dict[str, Any]
    last_trained: Optional[datetime]
    data_points: int
    error: Optional[str] = None

class HealthResponse(BaseModel):
    status: str
    timestamp: datetime
    version: str
    models_cached: int
    database_connected: bool

# API endpoints
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    try:
        # Test database connection
        db_connected = etd_calculator.db.test_connection()
    except Exception as e:
        logger.error(f"Database health check failed: {e}")
        db_connected = False

    return HealthResponse(
        status="healthy" if db_connected else "unhealthy",
        timestamp=datetime.now(),
        version="1.0.0",
        models_cached=len(getattr(etd_calculator, 'enhanced_models', {})),
        database_connected=db_connected
    )

@app.post("/api/v1/etd/predict", response_model=ETDPredictionResponse)
async def predict_etd(request: ETDPredictionRequest):
    """Predict ETD for regular queue (ignoring overnight scenarios)"""
    try:
        logger.info(f"ETD prediction request: destination={request.destination_id}, seats={request.seats_needed}")
        
        # Force regular queue calculation (ignore overnight detection)
        result = etd_calculator.get_regular_queue_etd(request.destination_id, request.seats_needed)
        
        return ETDPredictionResponse(
            estimated_etd=result['estimated_etd'],
            etd_hours=result['etd_hours'],
            confidence_lower_hours=result.get('confidence_lower_hours', 0.0),
            confidence_upper_hours=result.get('confidence_upper_hours', 0.0),
            confidence_level=result.get('confidence_level', 0.0),
            model_used=result['model_used'],
            destination_id=request.destination_id,
            seats_requested=request.seats_needed,
            prediction_time=datetime.now(),
            queue_info=result.get('queue_info', {}),
            best_vehicle_position=result.get('best_vehicle_position'),
            best_vehicle_available_seats=result.get('best_vehicle_available_seats'),
            queue_status=result.get('queue_status'),
            additional_vehicles_needed=result.get('additional_vehicles_needed')
        )
    except Exception as e:
        logger.error(f"Error predicting ETD: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/etd/predict-overnight", response_model=ETDPredictionResponse)
async def predict_overnight_etd(request: ETDPredictionRequest):
    """Predict ETD for overnight queue (starts from station opening time)"""
    try:
        logger.info(f"Overnight ETD prediction request: destination={request.destination_id}, seats={request.seats_needed}")
        
        # Force overnight queue calculation
        result = etd_calculator.get_overnight_queue_etd(request.destination_id, request.seats_needed)
        
        return ETDPredictionResponse(
            estimated_etd=result['estimated_etd'],
            etd_hours=result['etd_hours'],
            confidence_lower_hours=result.get('confidence_lower_hours', 0.0),
            confidence_upper_hours=result.get('confidence_upper_hours', 0.0),
            confidence_level=result.get('confidence_level', 0.0),
            model_used=result['model_used'],
            destination_id=request.destination_id,
            seats_requested=request.seats_needed,
            prediction_time=datetime.now(),
            queue_info=result.get('queue_info', {}),
            best_vehicle_position=result.get('best_vehicle_position'),
            best_vehicle_available_seats=result.get('best_vehicle_available_seats'),
            queue_status=result.get('queue_status'),
            additional_vehicles_needed=result.get('additional_vehicles_needed')
        )
    except Exception as e:
        logger.error(f"Error predicting overnight ETD: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/etd/predict-multiple", response_model=MultipleETDPredictionResponse)
async def predict_multiple_etd(request: MultipleETDPredictionRequest):
    """Predict ETD for multiple destinations"""
    try:
        logger.info(f"Multiple ETD prediction request: destinations={request.destination_ids}, seats={request.seats_needed}")

        results = etd_calculator.get_multiple_etd_predictions(
            destination_ids=request.destination_ids,
            seats_needed=request.seats_needed
        )

        # Convert results to proper format
        formatted_results = {}
        for dest_id, result in results.items():
            if 'error' in result:
                # Handle error case
                formatted_results[dest_id] = ETDPredictionResponse(
                    estimated_etd=datetime.now(),
                    etd_hours=0.0,
                    confidence_lower_hours=0.0,
                    confidence_upper_hours=0.0,
                    confidence_level=0.0,
                    model_used="error",
                    destination_id=dest_id,
                    seats_requested=request.seats_needed,
                    prediction_time=datetime.now()
                )
            else:
                formatted_results[dest_id] = ETDPredictionResponse(**result)

        return MultipleETDPredictionResponse(
            predictions=formatted_results,
            request_time=datetime.now(),
            total_destinations=len(request.destination_ids)
        )

    except Exception as e:
        logger.error(f"Error predicting multiple ETDs: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.get("/api/v1/models/performance/{destination_id}", response_model=ModelPerformanceResponse)
async def get_model_performance(destination_id: str):
    """Get performance metrics for a destination's model"""
    try:
        performance = etd_calculator.get_model_performance(destination_id)
        return ModelPerformanceResponse(**performance)

    except Exception as e:
        logger.error(f"Error getting model performance: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/api/v1/models/retrain/{destination_id}")
async def retrain_model(destination_id: str):
    """Retrain the model for a specific destination"""
    try:
        logger.info(f"Retraining model for destination: {destination_id}")

        model = etd_calculator._get_or_create_model(destination_id)
        if model is None:
            raise HTTPException(status_code=404, detail="Could not create model for destination")

        success = etd_calculator._train_new_model(model, destination_id, force_retrain=True)

        if not success:
            raise HTTPException(status_code=500, detail="Model retraining failed")

        return {
            "message": f"Model retrained successfully for destination {destination_id}",
            "destination_id": destination_id,
            "retrained_at": datetime.now()
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retraining model: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/api/v1/models/retrain-all")
async def retrain_all_models():
    """Retrain all cached models"""
    try:
        logger.info("Retraining all models")

        etd_calculator.retrain_all_models()

        return {
            "message": "All models retrained successfully",
            "retrained_at": datetime.now(),
            "models_retrained": len(etd_calculator.models)
        }

    except Exception as e:
        logger.error(f"Error retraining all models: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.delete("/api/v1/models/cache")
async def clear_model_cache():
    """Clear the model cache"""
    try:
        models_cleared = len(etd_calculator.models)
        etd_calculator.models.clear()
        etd_calculator.last_model_update.clear()

        logger.info(f"Cleared {models_cleared} models from cache")

        return {
            "message": f"Cleared {models_cleared} models from cache",
            "cleared_at": datetime.now()
        }

    except Exception as e:
        logger.error(f"Error clearing model cache: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.get("/api/v1/queue/status/{destination_id}")
async def get_queue_status(destination_id: str):
    """Get current queue status for a destination"""
    try:
        queue_data = etd_calculator.db.fetch_current_queue_status(destination_id)

        if queue_data.empty:
            return {
                "destination_id": destination_id,
                "queue_status": "empty",
                "total_vehicles": 0,
                "total_available_seats": 0,
                "vehicles": []
            }

        vehicles = []
        for _, vehicle in queue_data.iterrows():
            vehicles.append({
                "vehicle_id": vehicle["vehicle_id"],
                "license_plate": vehicle["license_plate"],
                "queue_position": int(vehicle["queue_position"]),
                "available_seats": int(vehicle["available_seats"]),
                "total_seats": int(vehicle["total_seats"]),
                "status": vehicle["status"]
            })

        return {
            "destination_id": destination_id,
            "queue_status": "active",
            "total_vehicles": len(queue_data),
            "total_available_seats": int(queue_data["available_seats"].sum()),
            "vehicles": vehicles
        }

    except Exception as e:
        logger.error(f"Error getting queue status: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize the service on startup"""
    logger.info("Starting Louage ETD Prediction API")
    logger.info(f"Models cache directory: {getattr(etd_calculator, 'models', 'Not available')}")

    # Test database connection
    if etd_calculator.db.test_connection():
        logger.info("Database connection successful")
    else:
        logger.error("Database connection failed")

# Shutdown event
@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down Louage ETD Prediction API")
    # Any cleanup operations can be added here

# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
            return {
            "error": "Not Found",
            "message": "The requested resource was not found",
            "path": str(request.url)
        }

@app.get("/api/v1/station/status/{station_id}")
async def get_station_status(station_id: str):
    """Get station operating status and hours"""
    try:
        logger.info(f"Getting station status for {station_id}")

        # Get station configuration
        station_config = etd_calculator.db.get_station_config(station_id)

        if station_config.empty:
            raise HTTPException(status_code=404, detail=f"Station configuration not found for {station_id}")

        # Get current time and status
        current_time = datetime.now()
        station = station_config.iloc[0]

        # Use overnight utils to get status message
        status_message = etd_calculator.overnight_utils.get_station_status_message(
            current_time, station_config
        )

        return {
            "station_id": station_id,
            "station_name": station.get("station_name", "Unknown"),
            "governorate": station.get("governorate", "Unknown"),
            "opening_time": station["opening_time"],
            "closing_time": station["closing_time"],
            "is_operational": station["is_operational"],
            "is_online": station.get("is_online", False),
            "status_message": status_message,
            "current_time": current_time.isoformat(),
            "server_version": station.get("server_version", "Unknown")
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting station status: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.get("/api/v1/overnight/queue/{destination_id}")
async def get_overnight_queue_status(destination_id: str):
    """Get overnight queue status for a destination"""
    try:
        logger.info(f"Getting overnight queue status for {destination_id}")

        # Get overnight queue data
        overnight_data = etd_calculator.db.get_overnight_queue_status(destination_id)

        if overnight_data.empty:
            return {
                "destination_id": destination_id,
                "queue_status": "empty",
                "total_vehicles": 0,
                "message": "No overnight queue data available"
            }

        # Get station configuration
        station_config = etd_calculator.db.get_station_config(destination_id)

        # Calculate overnight impact
        current_time = datetime.now()
        overnight_impact = etd_calculator.overnight_utils.calculate_queue_overnight_impact(
            current_time, overnight_data, station_config
        )

        vehicles = []
        for _, vehicle in overnight_data.iterrows():
            vehicles.append({
                "vehicle_id": vehicle["vehicle_id"],
                "license_plate": vehicle["license_plate"],
                "queue_position": int(vehicle["queue_position"]),
                "available_seats": int(vehicle["available_seats"]),
                "total_seats": int(vehicle["total_seats"]),
                "status": vehicle["status"],
                "entered_at": vehicle.get("entered_at"),
                "estimated_departure": vehicle.get("estimated_departure")
            })

        return {
            "destination_id": destination_id,
            "queue_status": "active",
            "total_vehicles": len(overnight_data),
            "total_available_seats": int(overnight_data["available_seats"].sum()),
            "overnight_impact_hours": overnight_impact["overnight_impact"],
            "next_processing_time": overnight_impact["next_processing_time"].isoformat() if overnight_impact["next_processing_time"] else None,
            "station_open": overnight_impact["station_open"],
            "vehicles": vehicles
        }

    except Exception as e:
        logger.error(f"Error getting overnight queue status: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/api/v1/overnight/optimal-booking")
async def calculate_optimal_booking_time(
    desired_departure: datetime = Query(..., description="Desired departure time"),
    station_id: str = Query(..., description="Station ID")
):
    """Calculate optimal booking time for a desired departure"""
    try:
        logger.info(f"Calculating optimal booking time for station {station_id}")

        # Get station configuration
        station_config = etd_calculator.db.get_station_config(station_id)

        if station_config.empty:
            raise HTTPException(status_code=404, detail=f"Station configuration not found for {station_id}")

        # Calculate optimal booking time
        optimal_result = etd_calculator.overnight_utils.calculate_optimal_booking_time(
            desired_departure, station_config
        )

        return {
            "station_id": station_id,
            "desired_departure": desired_departure.isoformat(),
            "optimal_booking_time": optimal_result["optimal_booking_time"].isoformat(),
            "reason": optimal_result["reason"],
            "next_available_departure": optimal_result.get("next_available_departure").isoformat() if optimal_result.get("next_available_departure") else None
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error calculating optimal booking time: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.get("/api/v1/overnight/status")
async def get_overnight_system_status():
    """Get comprehensive overnight queue system status"""
    try:
        logger.info("Getting overnight system status")

        # Get all station configurations
        all_stations = etd_calculator.db.get_station_config()

        # Get all overnight queue data
        all_overnight_queues = etd_calculator.db.get_overnight_queue_status()

        current_time = datetime.now()

        stations_status = []
        for _, station in all_stations.iterrows():
            station_status = {
                "station_id": station["station_id"],
                "station_name": station.get("station_name", "Unknown"),
                "opening_time": station["opening_time"],
                "closing_time": station["closing_time"],
                "is_operational": station["is_operational"],
                "is_online": station.get("is_online", False)
            }

            # Add status message
            station_df = pd.DataFrame([station.to_dict()])
            station_df['opening_time_dt'] = pd.to_datetime(station_df['opening_time'], format='%H:%M').dt.time
            station_df['closing_time_dt'] = pd.to_datetime(station_df['closing_time'], format='%H:%M').dt.time

            status_message = etd_calculator.overnight_utils.get_station_status_message(
                current_time, station_df
            )
            station_status["status_message"] = status_message
            stations_status.append(station_status)

        # Calculate overnight queue summary
        overnight_summary = {}
        if not all_overnight_queues.empty:
            overnight_by_destination = all_overnight_queues.groupby('destination_id').agg({
                'vehicle_id': 'count',
                'available_seats': 'sum'
            }).reset_index()

            for _, row in overnight_by_destination.iterrows():
                overnight_summary[row['destination_id']] = {
                    "total_vehicles": int(row['vehicle_id']),
                    "total_available_seats": int(row['available_seats'])
                }

        return {
            "system_status": "operational",
            "current_time": current_time.isoformat(),
            "total_stations": len(all_stations),
            "total_overnight_vehicles": len(all_overnight_queues),
            "stations": stations_status,
            "overnight_summary": overnight_summary,
            "features_enabled": [
                "overnight_queue_processing",
                "station_operating_hours",
                "optimal_booking_times",
                "real_time_queue_status"
            ]
        }

    except Exception as e:
        logger.error(f"Error getting overnight system status: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    return {
        "error": "Internal Server Error",
        "message": "An unexpected error occurred",
        "path": str(request.url)
    }