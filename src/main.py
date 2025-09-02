import argparse
import logging
from datetime import datetime
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from api.etd_api import app
import uvicorn
from models.etd_calculator import ETDCalculator
from utils.database import DatabaseConnector

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def run_api_server(host: str = "0.0.0.0", port: int = 8000):
    """Run the FastAPI server"""
    logger.info(f"Starting ETD Prediction API server on {host}:{port}")
    uvicorn.run(app, host=host, port=port)

def test_prediction(destination_id: str, seats_needed: int):
    """Test ETD prediction for a specific destination"""
    logger.info(f"Testing ETD prediction for destination {destination_id} with {seats_needed} seats")

    calculator = ETDCalculator()

    try:
        result = calculator.get_etd_prediction(destination_id, seats_needed)

        print("\n=== ETD Prediction Result ===")
        print(f"Destination ID: {result['destination_id']}")
        print(f"Seats Requested: {result['seats_requested']}")
        print(f"Estimated ETD: {result['estimated_etd']}")
        print(f"ETD Hours: {result['etd_hours']:.2f}")
        print(f"Confidence Lower: {result['confidence_lower_hours']:.2f}")
        print(f"Confidence Upper: {result['confidence_upper_hours']:.2f}")
        print(f"Confidence Level: {result['confidence_level']}")
        print(f"Model Used: {result['model_used']}")
        print(f"Prediction Time: {result['prediction_time']}")

        if 'queue_info' in result and result['queue_info']:
            queue_info = result['queue_info']
            print("=== Queue Information ===")
            print(f"Total Vehicles in Queue: {queue_info['total_vehicles']}")
            print(f"Average Available Seats: {queue_info['avg_available_seats']:.1f}")
            print(f"Total Available Seats: {queue_info['total_available_seats']}")
            print(f"Suitable Vehicles: {queue_info['suitable_vehicles']}")

        if 'best_vehicle_position' in result and result['best_vehicle_position']:
            print("=== Best Vehicle ===")
            print(f"Queue Position: {result['best_vehicle_position']}")
            print(f"Available Seats: {result['best_vehicle_available_seats']}")

        if 'additional_vehicles_needed' in result and result['additional_vehicles_needed']:
            print(f"Additional Vehicles Needed: {result['additional_vehicles_needed']}")

    except Exception as e:
        logger.error(f"Error testing prediction: {e}")
        print(f"Error: {e}")

def test_database_connection():
    """Test database connection"""
    logger.info("Testing database connection")

    db = DatabaseConnector()

    if db.test_connection():
        print("✅ Database connection successful")

        # Test fetching some data
        trip_data = db.fetch_trip_data(limit=5)
        if not trip_data.empty:
            print(f"✅ Found {len(trip_data)} trip records")
            print(f"   Columns: {list(trip_data.columns)}")
        else:
            print("⚠️  No trip data found")

        queue_data = db.fetch_current_queue_status()
        if not queue_data.empty:
            print(f"✅ Found {len(queue_data)} queue entries")
        else:
            print("⚠️  No current queue data found")

    else:
        print("❌ Database connection failed")

def get_available_destinations():
    """Get list of available destinations from database"""
    logger.info("Fetching available destinations")

    db = DatabaseConnector()

    try:
        # Query to get unique destinations
        query = """
        SELECT DISTINCT
            vq.destination_id,
            vq.destination_name,
            COUNT(*) as queue_count
        FROM vehicle_queue vq
        WHERE vq.status IN ('WAITING', 'LOADING', 'READY')
        GROUP BY vq.destination_id, vq.destination_name
        ORDER BY queue_count DESC
        """

        import pandas as pd
        df = pd.read_sql_query(query, db.engine)

        if not df.empty:
            print("\n=== Available Destinations ===")
            for _, row in df.iterrows():
                print(f"ID: {row['destination_id']}, Name: {row['destination_name']}, Active Vehicles: {int(row['queue_count'])}")
        else:
            print("No active destinations found")

    except Exception as e:
        logger.error(f"Error fetching destinations: {e}")
        print(f"Error: {e}")

def main():
    parser = argparse.ArgumentParser(description='Louage ETD Prediction Service')
    parser.add_argument('--mode', choices=['api', 'test', 'db-test', 'destinations'],
                       default='api', help='Mode to run the service')
    parser.add_argument('--host', default='0.0.0.0', help='Host for API server')
    parser.add_argument('--port', type=int, default=8000, help='Port for API server')
    parser.add_argument('--destination', help='Destination ID for testing')
    parser.add_argument('--seats', type=int, default=1, help='Number of seats for testing')

    args = parser.parse_args()

    if args.mode == 'api':
        run_api_server(args.host, args.port)
    elif args.mode == 'test':
        if not args.destination:
            print("Error: --destination is required for test mode")
            return
        test_prediction(args.destination, args.seats)
    elif args.mode == 'db-test':
        test_database_connection()
    elif args.mode == 'destinations':
        get_available_destinations()

if __name__ == "__main__":
    main()