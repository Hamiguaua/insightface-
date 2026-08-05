#database.py
import os
import json
from datetime import datetime
from typing import Iterable, Optional

import numpy as np
import pymysql
from pymysql.cursors import DictCursor


DEFAULT_RESIDENT_FIELD_LABELS = {
    "resident_no": "住戶編號",
    "name": "姓名",
    "building": "棟別",
    "floor": "樓層",
    "unit_no": "戶號",
    "phone": "電話",
    "status": "狀態",
    "note": "備註",
    "face_id": "綁定人臉",
}


class FaceDB:
    """MySQL helper shared by the recognition script and the web app."""

    def __init__(self):
        self.host = os.getenv("DB_HOST", "localhost")
        self.user = os.getenv("DB_USER", "root")
        self.password = os.getenv("DB_PASSWORD", "3628")
        self.database = os.getenv("DB_NAME", "community_gate_db")
        self.port = int(os.getenv("DB_PORT", "3306"))

        self.conn = pymysql.connect(
            host=self.host,
            user=self.user,
            password=self.password,
            database=self.database,
            port=self.port,
            charset="utf8mb4",
            autocommit=False,
            cursorclass=DictCursor,
        )
        self.cursor = self.conn.cursor()
        self._create_tables()

    def _create_tables(self):
        self.cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS faces (
                id INT AUTO_INCREMENT PRIMARY KEY,
                name VARCHAR(80) NOT NULL,
                embedding JSON NOT NULL,
                is_active TINYINT(1) NOT NULL DEFAULT 1,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                INDEX idx_faces_name (name)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """
        )
        self.cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS residents (
                id INT AUTO_INCREMENT PRIMARY KEY,
                resident_no VARCHAR(30) UNIQUE,
                name VARCHAR(80) NOT NULL,
                building VARCHAR(30),
                floor VARCHAR(20),
                unit_no VARCHAR(20),
                phone VARCHAR(30),
                status ENUM('active', 'inactive') NOT NULL DEFAULT 'active',
                note VARCHAR(255),
                face_id INT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                CONSTRAINT fk_resident_face FOREIGN KEY (face_id) REFERENCES faces(id) ON DELETE SET NULL,
                INDEX idx_residents_name (name)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """
        )
        self.cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS access_logs (
                id BIGINT AUTO_INCREMENT PRIMARY KEY,
                resident_name VARCHAR(80) NOT NULL,
                result ENUM('granted', 'denied', 'unknown') NOT NULL,
                confidence DECIMAL(5,4) DEFAULT 0,
                trust_score DECIMAL(5,4) DEFAULT 0,
                camera_id VARCHAR(40) DEFAULT 'CAM-01',
                snapshot_path VARCHAR(255),
                log_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_logs_time (log_time),
                INDEX idx_logs_name (resident_name)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """
        )
        self.cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS devices (
                id INT AUTO_INCREMENT PRIMARY KEY,
                device_name VARCHAR(80) NOT NULL,
                location VARCHAR(120),
                status ENUM('online', 'offline', 'maintenance') NOT NULL DEFAULT 'offline',
                last_seen TIMESTAMP NULL DEFAULT NULL,
                note VARCHAR(255),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                INDEX idx_devices_name (device_name)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """
        )
        self.cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS emergency_state (
                id INT PRIMARY KEY,
                mode VARCHAR(40) NOT NULL DEFAULT 'normal',
                reason VARCHAR(120),
                note TEXT,
                operator_name VARCHAR(80),
                enabled_at TIMESTAMP NULL DEFAULT NULL,
                disabled_at TIMESTAMP NULL DEFAULT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """
        )
        self.cursor.execute(
            """
            INSERT IGNORE INTO emergency_state
                (id, mode, reason, note, operator_name, enabled_at, disabled_at)
            VALUES
                (1, 'normal', 'system_init', NULL, 'system', NULL, CURRENT_TIMESTAMP);
            """
        )
        self.cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS system_events (
                id BIGINT AUTO_INCREMENT PRIMARY KEY,
                event_type VARCHAR(40) NOT NULL,
                severity ENUM('info', 'warning', 'critical') NOT NULL DEFAULT 'info',
                source VARCHAR(80) NOT NULL DEFAULT 'system',
                message TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_events_created_at (created_at),
                INDEX idx_events_type (event_type),
                INDEX idx_events_severity (severity)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """
        )
        self.cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS field_labels (
                label_scope VARCHAR(40) NOT NULL,
                field_key VARCHAR(80) NOT NULL,
                label_text VARCHAR(120) NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                PRIMARY KEY (label_scope, field_key)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """
        )
        self.conn.commit()

    def close(self):
        try:
            self.cursor.close()
        finally:
            self.conn.close()

    # -------------------- faces --------------------
    def insert_face(self, name, embedding, is_active=1):
        emb_list = embedding.tolist() if isinstance(embedding, np.ndarray) else list(embedding)
        sql = "INSERT INTO faces (name, embedding, is_active) VALUES (%s, %s, %s)"
        self.cursor.execute(sql, (name, json.dumps(emb_list), int(is_active)))
        self.conn.commit()
        return self.cursor.lastrowid

    def update_face(self, face_id: int, name: str, embedding, is_active: int = 1):
        emb_list = embedding.tolist() if isinstance(embedding, np.ndarray) else list(embedding)
        sql = "UPDATE faces SET name=%s, embedding=%s, is_active=%s WHERE id=%s"
        self.cursor.execute(sql, (name, json.dumps(emb_list), int(is_active), face_id))
        self.conn.commit()

    def delete_face(self, name):

        sql = """
        DELETE FROM faces
        WHERE name=%s
        """

        self.cursor.execute(sql, (name,))

        self.conn.commit()

        print(f"已刪除 {name} 的所有人臉資料")

    def get_all_faces(self):

        import json
        import numpy as np

        self.cursor.execute(
            "SELECT name, embedding FROM faces"
        )

        rows = self.cursor.fetchall()

        data = []

        for row in rows:

            emb = row["embedding"]

            try:
                # JSON 格式
                embedding = np.array(
                    json.loads(emb),
                    dtype=np.float32
                )

            except Exception:

                try:
                    # BLOB 格式
                    embedding = np.frombuffer(
                        emb,
                        dtype=np.float32
                    )

                except Exception as e:

                    print("embedding 解析失敗:", e)
                    continue

            data.append(
                (row["name"], embedding)
            )

        return data

    def get_face_records(self):

        sql = """
        SELECT
            name,
            COUNT(*) AS face_count,
            MIN(id) AS id,
            MAX(created_at) AS created_at
        FROM faces
        GROUP BY name
        ORDER BY created_at DESC
        """

        self.cursor.execute(sql)

        rows = self.cursor.fetchall()

        return rows

    # -------------------- residents --------------------
    def get_residents(self):
        self.cursor.execute(
            """
            SELECT r.*, f.name AS face_name
            FROM residents r
            LEFT JOIN faces f ON r.face_id = f.id
            ORDER BY r.id DESC
            """
        )
        return self.cursor.fetchall()

    def add_resident(self, resident_no, name, building=None, floor=None, unit_no=None, phone=None, status="active", note=None, face_id=None):
        sql = """
        INSERT INTO residents (resident_no, name, building, floor, unit_no, phone, status, note, face_id)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        self.cursor.execute(sql, (resident_no, name, building, floor, unit_no, phone, status, note, face_id))
        self.conn.commit()
        return self.cursor.lastrowid

    def update_resident(self, resident_id, resident_no, name, building=None, floor=None, unit_no=None, phone=None, status="active", note=None, face_id=None):
        sql = """
        UPDATE residents
        SET resident_no=%s, name=%s, building=%s, floor=%s, unit_no=%s, phone=%s, status=%s, note=%s, face_id=%s
        WHERE id=%s
        """
        self.cursor.execute(sql, (resident_no, name, building, floor, unit_no, phone, status, note, face_id, resident_id))
        self.conn.commit()

    def delete_resident(self, resident_id):
        self.cursor.execute("DELETE FROM residents WHERE id=%s", (resident_id,))
        self.conn.commit()

    def get_resident_field_labels(self):
        labels = DEFAULT_RESIDENT_FIELD_LABELS.copy()

        self.cursor.execute(
            """
            SELECT field_key, label_text
            FROM field_labels
            WHERE label_scope=%s
            """,
            ("residents",),
        )

        for row in self.cursor.fetchall():
            field_key = row["field_key"]
            label_text = (row["label_text"] or "").strip()

            if field_key in labels and label_text:
                labels[field_key] = label_text

        return labels

    def update_resident_field_labels(self, labels):
        for field_key, default_label in DEFAULT_RESIDENT_FIELD_LABELS.items():
            label_text = (labels.get(field_key) or "").strip()

            if not label_text or label_text == default_label:
                self.cursor.execute(
                    """
                    DELETE FROM field_labels
                    WHERE label_scope=%s AND field_key=%s
                    """,
                    ("residents", field_key),
                )
                continue

            self.cursor.execute(
                """
                INSERT INTO field_labels (label_scope, field_key, label_text)
                VALUES (%s, %s, %s)
                ON DUPLICATE KEY UPDATE label_text=VALUES(label_text)
                """,
                ("residents", field_key, label_text),
            )

        self.conn.commit()
        return self.get_resident_field_labels()

    # -------------------- logs --------------------
    def add_access_log(self, resident_name, result, confidence=0, trust_score=0, camera_id="CAM-01", snapshot_path=None):
        sql = """
        INSERT INTO access_logs (resident_name, result, confidence, trust_score, camera_id, snapshot_path)
        VALUES (%s, %s, %s, %s, %s, %s)
        """
        self.cursor.execute(
            sql,
            (resident_name, result, float(confidence), float(trust_score), camera_id, snapshot_path),
        )
        self.conn.commit()
        return self.cursor.lastrowid

    def get_recent_logs(self, limit=100):
        self.cursor.execute(
            "SELECT * FROM access_logs ORDER BY log_time DESC, id DESC LIMIT %s",
            (int(limit),),
        )
        return self.cursor.fetchall()

    def get_dashboard_stats(self):
        self.cursor.execute("SELECT COUNT(*) AS total_faces FROM faces WHERE is_active=1")
        total_faces = self.cursor.fetchone()["total_faces"]
        self.cursor.execute("SELECT COUNT(*) AS total_residents FROM residents WHERE status='active'")
        total_residents = self.cursor.fetchone()["total_residents"]
        self.cursor.execute("SELECT COUNT(*) AS today_logs FROM access_logs WHERE DATE(log_time) = CURDATE()")
        today_logs = self.cursor.fetchone()["today_logs"]
        self.cursor.execute("SELECT COUNT(*) AS denied_today FROM access_logs WHERE result='denied' AND DATE(log_time)=CURDATE()")
        denied_today = self.cursor.fetchone()["denied_today"]
        self.cursor.execute("SELECT COUNT(*) AS online_devices FROM devices WHERE status='online'")
        online_devices = self.cursor.fetchone()["online_devices"]
        return {
            "total_faces": total_faces,
            "total_residents": total_residents,
            "today_logs": today_logs,
            "denied_today": denied_today,
            "online_devices": online_devices,
        }

    def get_devices(self):
        self.cursor.execute("SELECT * FROM devices ORDER BY id DESC")
        return self.cursor.fetchall()

    def add_device(self, device_name, location=None, status="offline", note=None, last_seen=None):
        sql = "INSERT INTO devices (device_name, location, status, note, last_seen) VALUES (%s, %s, %s, %s, %s)"
        self.cursor.execute(sql, (device_name, location, status, note, last_seen))
        self.conn.commit()
        return self.cursor.lastrowid

    def update_device(self, device_id, device_name, location=None, status="offline", note=None, last_seen=None):
        sql = "UPDATE devices SET device_name=%s, location=%s, status=%s, note=%s, last_seen=%s WHERE id=%s"
        self.cursor.execute(sql, (device_name, location, status, note, last_seen, device_id))
        self.conn.commit()

    def delete_device(self, device_id):
        self.cursor.execute("DELETE FROM devices WHERE id=%s", (device_id,))
        self.conn.commit()

    # -------------------- emergency --------------------
    def get_emergency_state(self):
        self.cursor.execute("SELECT * FROM emergency_state WHERE id=1")
        state = self.cursor.fetchone()

        if state is None:
            self.cursor.execute(
                """
                INSERT INTO emergency_state
                    (id, mode, reason, note, operator_name, enabled_at, disabled_at)
                VALUES
                    (1, 'normal', 'system_init', NULL, 'system', NULL, CURRENT_TIMESTAMP)
                """
            )
            self.conn.commit()
            self.cursor.execute("SELECT * FROM emergency_state WHERE id=1")
            state = self.cursor.fetchone()

        return state

    def enable_emergency_mode(self, mode, reason=None, note=None, operator_name="admin"):
        sql = """
        UPDATE emergency_state
        SET mode=%s,
            reason=%s,
            note=%s,
            operator_name=%s,
            enabled_at=CURRENT_TIMESTAMP,
            disabled_at=NULL
        WHERE id=1
        """
        self.cursor.execute(sql, (mode, reason, note, operator_name))
        self.conn.commit()
        return self.get_emergency_state()

    def disable_emergency_mode(self, note=None, operator_name="admin"):
        sql = """
        UPDATE emergency_state
        SET mode='normal',
            reason='manual_disable',
            note=%s,
            operator_name=%s,
            disabled_at=CURRENT_TIMESTAMP
        WHERE id=1
        """
        self.cursor.execute(sql, (note, operator_name))
        self.conn.commit()
        return self.get_emergency_state()

    def add_system_event(self, event_type, severity="info", source="system", message=""):
        sql = """
        INSERT INTO system_events (event_type, severity, source, message)
        VALUES (%s, %s, %s, %s)
        """
        self.cursor.execute(sql, (event_type, severity, source, message))
        self.conn.commit()
        return self.cursor.lastrowid

    def get_recent_system_events(self, limit=50):
        self.cursor.execute(
            "SELECT * FROM system_events ORDER BY created_at DESC, id DESC LIMIT %s",
            (int(limit),),
        )
        return self.cursor.fetchall()

    
