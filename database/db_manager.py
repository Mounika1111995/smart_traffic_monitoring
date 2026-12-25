"""
Database Manager for Traffic Monitoring
Supports SQLite natively and provides seamless migration to MySQL.
"""
import sqlite3
import os
from typing import List, Dict, Any, Optional
from datetime import datetime
from config.settings import SQLITE_DB_PATH
from database.models import VehicleDetectionRecord

class DatabaseManager:
    def __init__(self, db_path: str = str(SQLITE_DB_PATH)):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self.init_db()

    def get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def close(self):
        """Close any active connections."""
        pass

    def init_db(self):
        """Initialize database tables with schema indexes."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS vehicle_detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    vehicle_id INTEGER NOT NULL,
                    category TEXT NOT NULL,
                    plate_number TEXT,
                    plate_confidence REAL DEFAULT 0.0,
                    timestamp TEXT NOT NULL,
                    speed_kmh REAL DEFAULT 0.0,
                    direction TEXT DEFAULT 'UNKNOWN',
                    vehicle_image_path TEXT,
                    plate_image_path TEXT,
                    video_source TEXT,
                    is_violation INTEGER DEFAULT 0,
                    speed_limit REAL DEFAULT 50.0
                )
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_timestamp ON vehicle_detections(timestamp)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_category ON vehicle_detections(category)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_vehicle_id ON vehicle_detections(vehicle_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_violation ON vehicle_detections(is_violation)")
            conn.commit()

    def record_detection(self, record: VehicleDetectionRecord) -> int:
        """Insert or update a vehicle detection record."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            # Check if this vehicle_id already exists in this video_source session within recent frames
            cursor.execute(
                "SELECT id FROM vehicle_detections WHERE vehicle_id = ? AND video_source = ? ORDER BY id DESC LIMIT 1",
                (record.vehicle_id, record.video_source)
            )
            row = cursor.fetchone()
            if row:
                # Update existing record with latest/best speed & plate if better
                record_id = row["id"]
                cursor.execute("""
                    UPDATE vehicle_detections
                    SET speed_kmh = CASE WHEN ? > speed_kmh THEN ? ELSE speed_kmh END,
                        plate_number = CASE WHEN (? != 'UNCLEAR' AND ? != '') THEN ? ELSE plate_number END,
                        plate_confidence = CASE WHEN ? > plate_confidence THEN ? ELSE plate_confidence END,
                        plate_image_path = CASE WHEN ? != '' THEN ? ELSE plate_image_path END,
                        is_violation = CASE WHEN ? = 1 OR is_violation = 1 THEN 1 ELSE 0 END,
                        direction = CASE WHEN ? != 'UNKNOWN' THEN ? ELSE direction END
                    WHERE id = ?
                """, (
                    record.speed_kmh, record.speed_kmh,
                    record.plate_number, record.plate_number, record.plate_number,
                    record.plate_confidence, record.plate_confidence,
                    record.plate_image_path, record.plate_image_path,
                    1 if record.is_violation else 0,
                    record.direction, record.direction,
                    record_id
                ))
                conn.commit()
                return record_id
            else:
                cursor.execute("""
                    INSERT INTO vehicle_detections (
                        vehicle_id, category, plate_number, plate_confidence,
                        timestamp, speed_kmh, direction, vehicle_image_path,
                        plate_image_path, video_source, is_violation, speed_limit
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    record.vehicle_id, record.category, record.plate_number,
                    record.plate_confidence, record.timestamp, record.speed_kmh,
                    record.direction, record.vehicle_image_path, record.plate_image_path,
                    record.video_source, 1 if record.is_violation else 0, record.speed_limit
                ))
                conn.commit()
                return cursor.lastrowid

    def get_summary_metrics(self, video_source: Optional[str] = None) -> Dict[str, Any]:
        """Compute real-time summary statistics for dashboard metrics, optionally filtered by video source."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # Check if source filter has records
            has_source = False
            if video_source:
                cursor.execute("SELECT 1 FROM vehicle_detections WHERE video_source = ? LIMIT 1", (video_source,))
                has_source = cursor.fetchone() is not None

            where_clause = " WHERE video_source = ?" if has_source else ""
            params = (video_source,) if has_source else ()

            # Total vehicles
            cursor.execute(f"SELECT COUNT(*) AS total FROM vehicle_detections{where_clause}", params)
            total_vehicles = cursor.fetchone()["total"]

            # Vehicles by category
            cursor.execute(f"""
                SELECT category, COUNT(*) as count 
                FROM vehicle_detections 
                {where_clause}
                GROUP BY category
            """, params)
            category_counts = {row["category"]: row["count"] for row in cursor.fetchall()}

            # Plates recognized
            plate_filter = f"{where_clause} AND " if where_clause else " WHERE "
            cursor.execute(f"""
                SELECT COUNT(*) as count 
                FROM vehicle_detections 
                {plate_filter} plate_number IS NOT NULL AND plate_number != '' AND plate_number != 'UNCLEAR'
            """, params)
            plates_recognized = cursor.fetchone()["count"]

            # Speeds
            speed_filter = f"{where_clause} AND " if where_clause else " WHERE "
            cursor.execute(f"""
                SELECT AVG(speed_kmh) as avg_speed, MAX(speed_kmh) as max_speed 
                FROM vehicle_detections 
                {speed_filter} speed_kmh > 0
            """, params)
            speed_stats = cursor.fetchone()
            avg_speed = round(speed_stats["avg_speed"] or 0.0, 1)
            max_speed = round(speed_stats["max_speed"] or 0.0, 1)

            # Violations
            viol_filter = f"{where_clause} AND " if where_clause else " WHERE "
            cursor.execute(f"SELECT COUNT(*) as violations FROM vehicle_detections {viol_filter} is_violation = 1", params)
            violations = cursor.fetchone()["violations"]

            # Direction breakdown
            cursor.execute(f"""
                SELECT direction, COUNT(*) as count 
                FROM vehicle_detections 
                {where_clause}
                GROUP BY direction
            """, params)
            direction_counts = {row["direction"]: row["count"] for row in cursor.fetchall()}

            return {
                "total_vehicles": total_vehicles,
                "category_counts": category_counts,
                "plates_recognized": plates_recognized,
                "average_speed": avg_speed,
                "max_speed": max_speed,
                "violations": violations,
                "direction_counts": direction_counts
            }

    def get_hourly_traffic(self, video_source: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get traffic count grouped by hour, optionally filtered by video source."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            has_source = False
            if video_source:
                cursor.execute("SELECT 1 FROM vehicle_detections WHERE video_source = ? LIMIT 1", (video_source,))
                has_source = cursor.fetchone() is not None

            source_filter = " AND video_source = ?" if has_source else ""
            params = (video_source,) if has_source else ()

            cursor.execute(f"""
                SELECT substr(timestamp, 12, 2) || ':00' AS hour_str,
                       COUNT(*) as count,
                       AVG(speed_kmh) as avg_speed,
                       SUM(is_violation) as violations
                FROM vehicle_detections
                WHERE timestamp IS NOT NULL AND length(timestamp) >= 13{source_filter}
                GROUP BY hour_str
                ORDER BY hour_str ASC
            """, params)
            return [dict(row) for row in cursor.fetchall()]

    def get_daily_traffic(self, video_source: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get traffic count grouped by day, optionally filtered by video source."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            has_source = False
            if video_source:
                cursor.execute("SELECT 1 FROM vehicle_detections WHERE video_source = ? LIMIT 1", (video_source,))
                has_source = cursor.fetchone() is not None

            source_filter = " WHERE video_source = ?" if has_source else ""
            params = (video_source,) if has_source else ()

            cursor.execute(f"""
                SELECT substr(timestamp, 1, 10) AS day_str,
                       COUNT(*) as count,
                       AVG(speed_kmh) as avg_speed,
                       SUM(is_violation) as violations
                FROM vehicle_detections
                {source_filter}
                GROUP BY day_str
                ORDER BY day_str ASC
            """, params)
            return [dict(row) for row in cursor.fetchall()]

    def get_recent_detections(self, limit: int = 50, video_source: Optional[str] = None) -> List[Dict[str, Any]]:
        """Retrieve recent detection logs."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            has_source = False
            if video_source:
                cursor.execute("SELECT 1 FROM vehicle_detections WHERE video_source = ? LIMIT 1", (video_source,))
                has_source = cursor.fetchone() is not None

            source_filter = " WHERE video_source = ?" if has_source else ""
            params = (video_source, limit) if has_source else (limit,)

            cursor.execute(f"""
                SELECT * FROM vehicle_detections 
                {source_filter}
                ORDER BY id DESC LIMIT ?
            """, params)
            return [dict(row) for row in cursor.fetchall()]

    def get_violations(self, limit: int = 50, video_source: Optional[str] = None) -> List[Dict[str, Any]]:
        """Retrieve speeding violation records."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            has_source = False
            if video_source:
                cursor.execute("SELECT 1 FROM vehicle_detections WHERE video_source = ? LIMIT 1", (video_source,))
                has_source = cursor.fetchone() is not None

            source_filter = " AND video_source = ?" if has_source else ""
            params = (video_source, limit) if has_source else (limit,)

            cursor.execute(f"""
                SELECT * FROM vehicle_detections 
                WHERE is_violation = 1{source_filter}
                ORDER BY id DESC LIMIT ?
            """, params)
            return [dict(row) for row in cursor.fetchall()]

    def clear_database(self):
        """Clear all records from database."""
        with self.get_connection() as conn:
            conn.cursor().execute("DELETE FROM vehicle_detections")
            conn.commit()

    def export_to_mysql_script(self, output_sql_path: str) -> str:
        """
        Generate a ready-to-run MySQL migration script (.sql)
        enabling migration from SQLite to MySQL.
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM vehicle_detections")
            rows = cursor.fetchall()

        lines = [
            "-- Traffic Monitoring System - MySQL Migration Script",
            f"-- Generated on {datetime.now().isoformat()}",
            "CREATE DATABASE IF NOT EXISTS traffic_monitoring_db;",
            "USE traffic_monitoring_db;\n",
            "CREATE TABLE IF NOT EXISTS vehicle_detections (",
            "    id INT AUTO_INCREMENT PRIMARY KEY,",
            "    vehicle_id INT NOT NULL,",
            "    category VARCHAR(50) NOT NULL,",
            "    plate_number VARCHAR(50),",
            "    plate_confidence FLOAT DEFAULT 0.0,",
            "    timestamp VARCHAR(50) NOT NULL,",
            "    speed_kmh FLOAT DEFAULT 0.0,",
            "    direction VARCHAR(20) DEFAULT 'UNKNOWN',",
            "    vehicle_image_path VARCHAR(255),",
            "    plate_image_path VARCHAR(255),",
            "    video_source VARCHAR(255),",
            "    is_violation TINYINT(1) DEFAULT 0,",
            "    speed_limit FLOAT DEFAULT 50.0,",
            "    INDEX idx_timestamp (timestamp),",
            "    INDEX idx_category (category),",
            "    INDEX idx_vehicle_id (vehicle_id),",
            "    INDEX idx_violation (is_violation)",
            ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;\n"
        ]

        if rows:
            lines.append("INSERT INTO vehicle_detections (vehicle_id, category, plate_number, plate_confidence, timestamp, speed_kmh, direction, vehicle_image_path, plate_image_path, video_source, is_violation, speed_limit) VALUES")
            val_strs = []
            for r in rows:
                p_num = f"'{r['plate_number']}'" if r['plate_number'] else "NULL"
                v_img = f"'{r['vehicle_image_path']}'" if r['vehicle_image_path'] else "NULL"
                p_img = f"'{r['plate_image_path']}'" if r['plate_image_path'] else "NULL"
                v_src = f"'{r['video_source']}'" if r['video_source'] else "NULL"
                val = f"({r['vehicle_id']}, '{r['category']}', {p_num}, {r['plate_confidence']}, '{r['timestamp']}', {r['speed_kmh']}, '{r['direction']}', {v_img}, {p_img}, {v_src}, {r['is_violation']}, {r['speed_limit']})"
                val_strs.append(val)
            lines.append(",\n".join(val_strs) + ";\n")

        content = "\n".join(lines)
        with open(output_sql_path, "w", encoding="utf-8") as f:
            f.write(content)
        return output_sql_path

