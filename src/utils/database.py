import pandas as pd
from sqlalchemy import create_engine, text
import logging
from config.settings import DATABASE_URL

logger = logging.getLogger(__name__)

class DatabaseConnector:
    def __init__(self, database_url: str = DATABASE_URL):
        self.engine = create_engine(database_url)

    def test_connection(self):
        """Test database connection"""
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text("SELECT 1"))
                logger.info("Database connection successful")
                return True
        except Exception as e:
            logger.error(f"Database connection failed: {e}")
            return False

    def fetch_trip_data(self, destination_id: str = None, limit: int = 10000):
        """Fetch historical trip data for training the model"""
        query = """
        SELECT
            t.id,
            t.vehicle_id,
            t.destination_id,
            t.destination_name,
            t.queue_id,
            t.seats_booked,
            t.start_time,
            t.created_at,
            vq.queue_position,
            vq.available_seats,
            vq.total_seats,
            v.capacity as vehicle_capacity,
            v.license_plate,
            vq.estimated_departure,
            vq.actual_departure,
            CASE
                WHEN vq.actual_departure IS NOT NULL THEN
                    EXTRACT(EPOCH FROM (vq.actual_departure - vq.estimated_departure))/3600
                ELSE NULL
            END as departure_delay_hours
        FROM trips t
        JOIN vehicle_queue vq ON t.queue_id = vq.id
        JOIN vehicles v ON t.vehicle_id = v.id
        WHERE t.start_time IS NOT NULL
        """

        if destination_id:
            query += f" AND t.destination_id = '{destination_id}'"

        query += " ORDER BY t.start_time DESC LIMIT :limit"

        try:
            with self.engine.connect() as conn:
                df = pd.read_sql_query(text(query), conn, params={'limit': limit})
                logger.info(f"Fetched {len(df)} trip records")
                return df
        except Exception as e:
            logger.error(f"Error fetching trip data: {e}")
            return pd.DataFrame()

    def fetch_booking_data(self, destination_id: str = None, limit: int = 10000):
        """Fetch booking data for analysis"""
        query = """
        SELECT
            b.id,
            b.queue_id,
            b.seats_booked,
            b.total_amount,
            b.created_at,
            b.created_offline,
            vq.destination_id,
            vq.destination_name,
            vq.queue_position,
            vq.available_seats,
            vq.total_seats,
            vq.estimated_departure,
            vq.actual_departure,
            v.capacity as vehicle_capacity,
            v.license_plate,
            CASE
                WHEN vq.actual_departure IS NOT NULL THEN
                    EXTRACT(EPOCH FROM (vq.actual_departure - vq.estimated_departure))/3600
                ELSE NULL
            END as departure_delay_hours
        FROM bookings b
        JOIN vehicle_queue vq ON b.queue_id = vq.id
        JOIN vehicles v ON vq.vehicle_id = v.id
        WHERE b.created_at IS NOT NULL
        """

        if destination_id:
            query += f" AND vq.destination_id = '{destination_id}'"

        query += " ORDER BY b.created_at DESC LIMIT :limit"

        try:
            with self.engine.connect() as conn:
                df = pd.read_sql_query(text(query), conn, params={'limit': limit})
                logger.info(f"Fetched {len(df)} booking records")
                return df
        except Exception as e:
            logger.error(f"Error fetching booking data: {e}")
            return pd.DataFrame()

    def fetch_current_queue_status(self, destination_id: str = None):
        """Fetch current queue status for real-time ETA calculation"""
        query = """
        SELECT
            vq.id,
            vq.vehicle_id,
            vq.destination_id,
            vq.destination_name,
            vq."queueType",
            vq.queue_position,
            vq.status,
            vq.available_seats,
            vq.total_seats,
            vq.estimated_departure,
            v.capacity as vehicle_capacity,
            v.license_plate,
            COUNT(b.id) as booked_seats,
            vq.entered_at as created_at
        FROM vehicle_queue vq
        JOIN vehicles v ON vq.vehicle_id = v.id
        LEFT JOIN bookings b ON vq.id = b.queue_id
        WHERE vq.status IN ('WAITING', 'LOADING', 'READY')
        """

        if destination_id:
            query += f" AND vq.destination_id = '{destination_id}'"

        query += """
        GROUP BY vq.id, vq.vehicle_id, vq.destination_id, vq.destination_name,
                 vq."queueType", vq.queue_position, vq.status, vq.available_seats, vq.total_seats,
                 vq.estimated_departure, v.capacity, v.license_plate, vq.entered_at
        ORDER BY vq.queue_position
        """

        try:
            with self.engine.connect() as conn:
                df = pd.read_sql_query(text(query), conn)
                logger.info(f"Fetched {len(df)} current queue entries")
                return df
        except Exception as e:
            logger.error(f"Error fetching queue status: {e}")
            return pd.DataFrame()

    def get_vehicle_history(self, vehicle_id: str, limit: int = 100):
        """Get historical performance of a specific vehicle"""
        query = """
        SELECT
            t.id,
            t.start_time,
            t.seats_booked,
            vq.destination_id,
            vq.destination_name,
            vq.queue_position,
            vq.estimated_departure,
            vq.actual_departure,
            CASE
                WHEN vq.actual_departure IS NOT NULL THEN
                    EXTRACT(EPOCH FROM (vq.actual_departure - vq.estimated_departure))/3600
                ELSE NULL
            END as departure_delay_hours
        FROM trips t
        JOIN vehicle_queue vq ON t.queue_id = vq.id
        WHERE t.vehicle_id = :vehicle_id
        ORDER BY t.start_time DESC
        LIMIT :limit
        """

        try:
            with self.engine.connect() as conn:
                df = pd.read_sql_query(text(query), conn, params={'vehicle_id': vehicle_id, 'limit': limit})
                return df
        except Exception as e:
            logger.error(f"Error fetching vehicle history: {e}")
            return pd.DataFrame()

    def get_station_config(self, station_id: str = None):
        """Get station configuration including operating hours"""
        query = """
        SELECT
            id,
            station_id,
            station_name,
            governorate,
            delegation,
            opening_time,
            closing_time,
            is_operational,
            server_version,
            last_sync,
            is_online,
            created_at,
            updated_at
        FROM station_config
        """

        if station_id:
            query += " WHERE station_id = :station_id"

        query += " ORDER BY updated_at DESC"

        try:
            with self.engine.connect() as conn:
                if station_id:
                    df = pd.read_sql_query(text(query), conn, params={'station_id': station_id})
                else:
                    df = pd.read_sql_query(text(query), conn)

                if not df.empty:
                    # Convert time strings to datetime.time objects for easier handling
                    df['opening_time_dt'] = pd.to_datetime(df['opening_time'], format='%H:%M').dt.time
                    df['closing_time_dt'] = pd.to_datetime(df['closing_time'], format='%H:%M').dt.time

                logger.info(f"Fetched {len(df)} station configuration records")
                return df
        except Exception as e:
            logger.error(f"Error fetching station config: {e}")
            return pd.DataFrame()

    def get_overnight_queue_status(self, destination_id: str = None):
        """Get overnight queue status for destinations"""
        query = """
        SELECT
            vq.id,
            vq.vehicle_id,
            vq.destination_id,
            vq.destination_name,
            vq.queue_position,
            vq.status,
            vq.available_seats,
            vq.total_seats,
            vq.estimated_departure,
            vq.entered_at,
            v.capacity as vehicle_capacity,
            v.license_plate,
            COUNT(b.id) as booked_seats,
            sc.opening_time,
            sc.closing_time,
            sc.is_operational
        FROM vehicle_queue vq
        JOIN vehicles v ON vq.vehicle_id = v.id
        LEFT JOIN bookings b ON vq.id = b.queue_id
        LEFT JOIN station_config sc ON sc.station_id = vq.destination_id
        WHERE vq.status IN ('WAITING', 'READY')
        """

        if destination_id:
            query += " AND vq.destination_id = :destination_id"

        query += """
        GROUP BY vq.id, vq.vehicle_id, vq.destination_id, vq.destination_name,
                 vq.queue_position, vq.status, vq.available_seats, vq.total_seats,
                 vq.estimated_departure, vq.entered_at, v.capacity, v.license_plate,
                 sc.opening_time, sc.closing_time, sc.is_operational
        ORDER BY vq.queue_position
        """

        try:
            with self.engine.connect() as conn:
                if destination_id:
                    df = pd.read_sql_query(text(query), conn, params={'destination_id': destination_id})
                else:
                    df = pd.read_sql_query(text(query), conn)

                if not df.empty:
                    # Add time-based calculations
                    df['opening_time_dt'] = pd.to_datetime(df['opening_time'], format='%H:%M').dt.time
                    df['closing_time_dt'] = pd.to_datetime(df['closing_time'], format='%H:%M').dt.time

                logger.info(f"Fetched {len(df)} overnight queue entries")
                return df
        except Exception as e:
            logger.error(f"Error fetching overnight queue status: {e}")
            return pd.DataFrame()