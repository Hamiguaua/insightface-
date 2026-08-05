CREATE DATABASE IF NOT EXISTS community_gate_db
  DEFAULT CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE community_gate_db;

CREATE TABLE IF NOT EXISTS faces (
  id INT AUTO_INCREMENT PRIMARY KEY,
  name VARCHAR(80) NOT NULL,
  embedding JSON NOT NULL,
  is_active TINYINT(1) NOT NULL DEFAULT 1,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  INDEX idx_faces_name (name)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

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

CREATE TABLE IF NOT EXISTS field_labels (
  label_scope VARCHAR(40) NOT NULL,
  field_key VARCHAR(80) NOT NULL,
  label_text VARCHAR(120) NOT NULL,
  updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (label_scope, field_key)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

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

INSERT INTO devices (device_name, location, status, note) VALUES
('Gate-Cam-01', '社區大門', 'online', '主門口攝影機'),
('Lobby-Panel-01', '管理室', 'maintenance', '門禁平板'),
('Side-Gate-01', '側門', 'offline', '側門攝影機')
ON DUPLICATE KEY UPDATE device_name=device_name;
