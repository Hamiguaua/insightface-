# camera_service.py

import cv2
import numpy as np
import time
import threading
from pathlib import Path

from insightface.app import FaceAnalysis
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from database import FaceDB


# ============================================================
# Config
# ============================================================

FRAME_WIDTH = None
FRAME_HEIGHT = None
FACE_LANDMARKER_MODEL = (
    Path(__file__).resolve().parent.parent /
    "models" /
    "face_landmarker.task"
)

# 偵測大小
DET_SIZE = 320

# 每幾幀辨識一次
RECOG_SKIP = 2

# 相似度門檻
SIM_THRESHOLD = 0.6

# 側臉會比正面分數低，使用較低門檻搭配連續命中判斷
SIDE_FACE_SIM_THRESHOLD = 0.50
DIAGONAL_FACE_SIM_THRESHOLD = 0.48
MIN_STABLE_HITS = 2
STABLE_WINDOW_SECONDS = 1.2

# JPEG 品質
JPEG_QUALITY = 50

# 顯示特徵點
SHOW_KPS = True

# 保留框框幀數
KEEP_FRAME = 1

# ROI 偵測區域比例
ROI_WIDTH_RATIO = 0.55
ROI_HEIGHT_RATIO = 0.75

# 自動收集最低 trust
AUTO_SAVE_MIN_TRUST = 0.45
AUTO_SAVE_MIN_FACE_SIZE = 45
AUTO_SAVE_MIN_EMB_NORM = 10
AUTO_SAVE_COOLDOWN_SECONDS = 1.5

# 每人最多 embedding 數量，多角度辨識需要更多樣本
MAX_EMBEDDINGS_PER_PERSON = 19

# 最小臉大小
MIN_FACE_SIZE = 60

# 姿態門檻
YAW_THRESHOLD = 22
UP_PITCH_THRESHOLD = 15
DOWN_PITCH_THRESHOLD = 12

MAX_AUTO_ANGLE_SAMPLES = 2

# 是否顯示姿態角度 debug 訊息
DEBUG_LOG = False


def debug_log(*args):

    if DEBUG_LOG:
        print(*args)


def normalize_embedding(embedding):

    embedding = np.asarray(
        embedding,
        dtype=np.float32
    )

    norm = np.linalg.norm(embedding)

    if norm <= 0:
        return embedding

    return embedding / norm


# ============================================================
# cosine similarity
# ============================================================

def cosine_similarity(a, b):

    a = normalize_embedding(a)
    b = normalize_embedding(b)

    return float(np.dot(a, b))


def get_similarity_threshold(angle):

    diagonal_angles = {
        "left_up",
        "left_down",
        "right_up",
        "right_down"
    }

    side_angles = {
        "left",
        "right",
        "up",
        "down"
    }

    if angle in diagonal_angles:
        return DIAGONAL_FACE_SIM_THRESHOLD

    if angle in side_angles:
        return SIDE_FACE_SIM_THRESHOLD

    return SIM_THRESHOLD


# ============================================================
# trust score
# ============================================================

def compute_trust(box, frame_shape):

    x, y, w, h = box

    fh, fw = frame_shape[:2]

    # ========================================================
    # area score
    # ========================================================

    area_score = (w * h) / (fw * fh)

    area_score = min(area_score / 0.18, 1.0)

    # ========================================================
    # center score
    # ========================================================

    face_cx = x + w / 2
    face_cy = y + h / 2

    frame_cx = fw / 2
    frame_cy = fh / 2

    dist = np.sqrt(
        (face_cx - frame_cx) ** 2 +
        (face_cy - frame_cy) ** 2
    )

    max_dist = np.sqrt(
        (fw / 2) ** 2 +
        (fh / 2) ** 2
    )

    center_score = 1 - (dist / max_dist)

    center_score = max(
        0.0,
        min(center_score, 1.0)
    )

    # ========================================================
    # final trust
    # ========================================================

    trust = (
        0.7 * area_score +
        0.3 * center_score
    )

    return float(
        max(0.0, min(trust, 1.0))
    )


# ============================================================
# CameraService
# ============================================================

class CameraService:

    def __init__(self, video_path):

        print("載入來源:", video_path)

        self.lock = threading.Lock()

        self.cap = cv2.VideoCapture(video_path)

        if not self.cap.isOpened():
            raise RuntimeError(
                f"無法開啟影像來源: {video_path}"
            )

        # webcam buffer
        self.cap.set(
            cv2.CAP_PROP_BUFFERSIZE,
            1
        )

        self.video_fps = self.cap.get(
            cv2.CAP_PROP_FPS
        )

        if self.video_fps <= 0:
            self.video_fps = 30

        print("FPS:", self.video_fps)

        # ====================================================
        # InsightFace
        # ====================================================

        self.app = FaceAnalysis(
            name='buffalo_l',
            allowed_modules=[
                'detection',
                'recognition',
                'landmark_2d_106'
            ],
            providers=['CPUExecutionProvider']
        )

        self.app.prepare(
            ctx_id=0,
            det_size=(DET_SIZE, DET_SIZE)
        )

        # ====================================================
        # MediaPipe 3D head pose
        # ====================================================

        self.face_landmarker = None

        try:

            base_options = python.BaseOptions(
                model_asset_path=str(FACE_LANDMARKER_MODEL)
            )

            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=True
            )

            self.face_landmarker = (
                vision.FaceLandmarker.create_from_options(
                    options
                )
            )

            print(
                "MediaPipe 3D head pose ready:",
                FACE_LANDMARKER_MODEL
            )

        except Exception as e:

            print(
                "MediaPipe 3D head pose disabled:",
                e
            )

        # ====================================================
        # Database
        # ====================================================

        self.db = FaceDB()

        self.known_faces = {}

        all_faces = self.db.get_all_faces()

        for name, emb in all_faces:

            if name not in self.known_faces:

                self.known_faces[name] = []

            if (
                len(self.known_faces[name]) <
                MAX_EMBEDDINGS_PER_PERSON
            ):

                self.known_faces[name].append(
                    normalize_embedding(emb)
                )

        print("已載入人臉:")

        for name, emb_list in self.known_faces.items():

            print(
                name,
                "=>",
                len(emb_list),
                "張"
            )

        # ====================================================
        # runtime cache
        # ====================================================

        self.prev_time = time.time()

        self.frame_id = 0

        self.cached_result = None

        self.keep_counter = 0

        self.last_embedding = None

        self.last_face_time = 0

        self.recent_recognitions = []

        # ====================================================
        # auto collect
        # ====================================================

        self.auto_collect = {}

        self.last_auto_save_time = 0
        self.last_auto_save_times = {}
        self.last_auto_skip_times = {}

        self.enable_auto_register = False

        # ====================================================
        # notification
        # ====================================================

        self.notification_text = ""

        self.notification_time = 0

        # ====================================================
        # frame shape
        # ====================================================

        self.current_frame_shape = (
            480,
            640
        )

    # ========================================================
    # release
    # ========================================================

    def release(self):

        if self.cap is not None:

            self.cap.release()

        if self.face_landmarker is not None:

            try:

                self.face_landmarker.close()

            except Exception:

                pass

            self.face_landmarker = None

    # ========================================================
    # estimate face angle from MediaPipe 3D head pose
    # ========================================================

    def estimate_face_angle_3d(
        self,
        frame,
        box,
        fallback_landmarks=None
    ):

        if self.face_landmarker is None:

            return self.estimate_face_angle(
                fallback_landmarks
            )

        try:

            frame_h, frame_w = frame.shape[:2]

            x1, y1, x2, y2 = box

            margin_x = int((x2 - x1) * 0.25)
            margin_y = int((y2 - y1) * 0.25)

            crop_x1 = max(0, x1 - margin_x)
            crop_y1 = max(0, y1 - margin_y)
            crop_x2 = min(frame_w, x2 + margin_x)
            crop_y2 = min(frame_h, y2 + margin_y)

            face_crop = frame[
                crop_y1:crop_y2,
                crop_x1:crop_x2
            ]

            if (
                face_crop.shape[0] < 32 or
                face_crop.shape[1] < 32
            ):

                return self.estimate_face_angle(
                    fallback_landmarks
                )

            rgb_crop = cv2.cvtColor(
                face_crop,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_crop
            )

            result = self.face_landmarker.detect(
                mp_image
            )

            matrices = (
                result.facial_transformation_matrixes
            )

            if not matrices:

                return self.estimate_face_angle(
                    fallback_landmarks
                )

            matrix = np.asarray(
                matrices[0],
                dtype=np.float32
            )

            if matrix.shape != (4, 4):

                matrix = matrix.reshape(
                    4,
                    4
                )

            rotation = matrix[:3, :3]

            yaw = np.degrees(
                np.arctan2(
                    rotation[0, 2],
                    rotation[2, 2]
                )
            )

            pitch = np.degrees(
                np.arctan2(
                    -rotation[1, 2],
                    np.sqrt(
                        rotation[1, 0] ** 2 +
                        rotation[1, 1] ** 2
                    )
                )
            )

            roll = np.degrees(
                np.arctan2(
                    rotation[1, 0],
                    rotation[1, 1]
                )
            )

            if abs(yaw) < 8:
                yaw = 0

            if abs(pitch) < 8:
                pitch = 0

            if abs(roll) < 5:
                roll = 0

            angle = self.classify_face_angle(
                yaw,
                pitch
            )

            debug_log(
                f"3d yaw={yaw:.1f}, "
                f"pitch={pitch:.1f}, "
                f"roll={roll:.1f}"
            )

            return (
                angle,
                float(yaw),
                float(pitch),
                float(roll)
            )

        except Exception as e:

            print(
                "estimate_face_angle_3d error:",
                e
            )

            return self.estimate_face_angle(
                fallback_landmarks
            )

    # ========================================================
    # classify face angle
    # ========================================================

    def classify_face_angle(self, yaw, pitch):

        angle = "front"

        if (
            yaw < -YAW_THRESHOLD and
            pitch < -UP_PITCH_THRESHOLD
        ):

            angle = "left_up"

        elif (
            yaw < -YAW_THRESHOLD and
            pitch > DOWN_PITCH_THRESHOLD
        ):

            angle = "left_down"

        elif (
            yaw > YAW_THRESHOLD and
            pitch < -UP_PITCH_THRESHOLD
        ):

            angle = "right_up"

        elif (
            yaw > YAW_THRESHOLD and
            pitch > DOWN_PITCH_THRESHOLD
        ):

            angle = "right_down"

        elif yaw < -YAW_THRESHOLD:

            angle = "left"

        elif yaw > YAW_THRESHOLD:

            angle = "right"

        elif pitch < -UP_PITCH_THRESHOLD:

            angle = "up"

        elif pitch > DOWN_PITCH_THRESHOLD:

            angle = "down"

        return angle

    # ========================================================
    # estimate face angle
    # Geometry method (stable)
    # ========================================================

    def estimate_face_angle(self, landmarks):

        try:

            # =================================================
            # landmarks
            # =================================================

            left_eye = np.mean(
                landmarks[35:41],
                axis=0
            )

            right_eye = np.mean(
                landmarks[89:95],
                axis=0
            )

            nose = landmarks[86]

            mouth_left = landmarks[52]
            mouth_right = landmarks[61]

            mouth_center = (
                mouth_left + mouth_right
            ) / 2

            eye_center = (
                left_eye + right_eye
            ) / 2

            # =================================================
            # face size normalize
            # =================================================

            face_size = np.linalg.norm(
                eye_center - mouth_center
            )

            if face_size < 1:
                return (
                    "front",
                    0,
                    0,
                    0
                )

            # =================================================
            # yaw
            # =================================================

            left_dist = np.linalg.norm(
                nose - left_eye
            )

            right_dist = np.linalg.norm(
                nose - right_eye
            )

            yaw_ratio = (
                left_dist - right_dist
            ) / face_size

            yaw = yaw_ratio * 120

            # =================================================
            # pitch
            # =================================================

            eye_nose_dist = np.linalg.norm(
                nose - eye_center
            )

            nose_mouth_dist = np.linalg.norm(
                nose - mouth_center
            )

            pitch_ratio = (
                eye_nose_dist -
                nose_mouth_dist
            ) / face_size

            # Keep the neutral face close to 0. A fixed positive
            # baseline pushes normal front-facing faces into "down".
            pitch = pitch_ratio * 120

            # =================================================
            # roll
            # =================================================

            dx = right_eye[0] - left_eye[0]
            dy = right_eye[1] - left_eye[1]

            roll = np.degrees(
                np.arctan2(dy, dx)
            )

            # =================================================
            # deadzone
            # =================================================

            if abs(yaw) < 8:
                yaw = 0

            if abs(pitch) < 8:
                pitch = 0

            if abs(roll) < 5:
                roll = 0

            # =================================================
            # direction
            # =================================================

            angle = "front"

            # =========================
            # diagonal
            # =========================

            if (
                yaw < -YAW_THRESHOLD and
                pitch < -UP_PITCH_THRESHOLD
            ):

                angle = "left_up"

            elif (
                yaw < -YAW_THRESHOLD and
                pitch > DOWN_PITCH_THRESHOLD
            ):

                angle = "left_down"

            elif (
                yaw > YAW_THRESHOLD and
                pitch < -UP_PITCH_THRESHOLD
            ):

                angle = "right_up"

            elif (
                yaw > YAW_THRESHOLD and
                pitch > DOWN_PITCH_THRESHOLD
            ):

                angle = "right_down"

            # =========================
            # single axis
            # =========================

            elif yaw < -YAW_THRESHOLD:

                angle = "left"

            elif yaw > YAW_THRESHOLD:

                angle = "right"

            elif pitch < -UP_PITCH_THRESHOLD:

                angle = "up"

            elif pitch > DOWN_PITCH_THRESHOLD:

                angle = "down"

            # =================================================
            # debug
            # =================================================

            debug_log(
                f"yaw={yaw:.1f}, "
                f"pitch={pitch:.1f}, "
                f"roll={roll:.1f}"
            )

            return (
                angle,
                yaw,
                pitch,
                roll
            )

        except Exception as e:

            print(
                "estimate_face_angle error:",
                e
            )

            return (
                "front",
                0,
                0,
                0
            )

    # ========================================================
    # quality check
    # ========================================================

    def is_good_embedding(
        self,
        embedding,
        trust,
        w,
        h
    ):

        if trust < AUTO_SAVE_MIN_TRUST:
            return False

        if w < AUTO_SAVE_MIN_FACE_SIZE:
            return False

        if h < AUTO_SAVE_MIN_FACE_SIZE:
            return False

        emb_norm = np.linalg.norm(
            embedding
        )

        if emb_norm < AUTO_SAVE_MIN_EMB_NORM:
            return False

        return True

    # ========================================================
    # auto collect skip notification
    # ========================================================

    def notify_auto_collect_skip(
        self,
        angle,
        reason,
        key
    ):

        current_time = time.time()

        last_time = self.last_auto_skip_times.get(
            key,
            0
        )

        if current_time - last_time < 1.0:
            return

        self.last_auto_skip_times[key] = current_time

        with self.lock:

            self.notification_text = (
                f"Skip {angle}: {reason}"
            )

            self.notification_time = current_time

    # ========================================================
    # auto collect embedding
    # ========================================================

    def auto_collect_embedding(
        self,
        name,
        embedding,
        angle,
        trust,
        w,
        h,
        accepted=True
    ):

        current_time = time.time()

        if not self.enable_auto_register:
            self.notify_auto_collect_skip(
                angle,
                "auto off",
                ("auto_off", angle)
            )
            return

        if (
            not accepted or
            name == "Unknown"
        ):
            self.notify_auto_collect_skip(
                angle,
                "not accepted",
                ("not_accepted", angle)
            )
            return

        if trust < AUTO_SAVE_MIN_TRUST:
            self.notify_auto_collect_skip(
                angle,
                "low trust",
                (name, angle, "low_trust")
            )
            return

        if (
            w < AUTO_SAVE_MIN_FACE_SIZE or
            h < AUTO_SAVE_MIN_FACE_SIZE
        ):
            self.notify_auto_collect_skip(
                angle,
                "face too small",
                (name, angle, "face_too_small")
            )
            return

        emb_norm = np.linalg.norm(
            embedding
        )

        if emb_norm < AUTO_SAVE_MIN_EMB_NORM:
            self.notify_auto_collect_skip(
                angle,
                "bad embedding",
                (name, angle, "bad_embedding")
            )
            return

        cooldown_key = (
            name,
            angle
        )

        last_save_time = self.last_auto_save_times.get(
            cooldown_key,
            0
        )

        if (
            current_time -
            last_save_time
            < AUTO_SAVE_COOLDOWN_SECONDS
        ):
            self.notify_auto_collect_skip(
                angle,
                "cooldown",
                (name, angle, "cooldown")
            )
            return

        if name not in self.auto_collect:

            self.auto_collect[name] = {}

        required_angles = {
            "front",

            "left",
            "right",

            "up",
            "down",

            "left_up",
            "left_down",

            "right_up",
            "right_down"
        }

        angle_count = self.auto_collect[name].get(
            angle,
            0
        )

        collected_all_angles = all(
            self.auto_collect[name].get(
                required_angle,
                0
            ) >= MAX_AUTO_ANGLE_SAMPLES
            for required_angle in required_angles
        )

        if collected_all_angles:
            self.notify_auto_collect_skip(
                angle,
                "all full",
                (name, angle, "all_full")
            )
            return

        if angle_count >= MAX_AUTO_ANGLE_SAMPLES:
            self.notify_auto_collect_skip(
                angle,
                "already full",
                (name, angle, "already_full")
            )
            return

        print(
            f"Auto Collect: {name} [{angle}]"
        )

        with self.lock:

            self.db.insert_face(
                name,
                embedding
            )

            if name not in self.known_faces:

                self.known_faces[name] = []

            if (
                len(self.known_faces[name]) >=
                MAX_EMBEDDINGS_PER_PERSON
            ):

                self.known_faces[name].pop(0)

            self.known_faces[name].append(
                normalize_embedding(embedding)
            )

            self.auto_collect[name][angle] = (
                angle_count + 1
            )

            self.last_auto_save_time = (
                current_time
            )

            self.last_auto_save_times[cooldown_key] = (
                current_time
            )

            self.notification_text = (
                f"Auto Saved: {name} [{angle}]"
            )

            self.notification_time = time.time()

    # ========================================================
    # register face
    # ========================================================

    def register_face(self, name):

        if self.last_embedding is None:

            print("沒有 embedding")

            return False

        try:

            with self.lock:

                self.db.insert_face(
                    name,
                    self.last_embedding
                )

                if name not in self.known_faces:

                    self.known_faces[name] = []

                if (
                    len(self.known_faces[name]) >=
                    MAX_EMBEDDINGS_PER_PERSON
                ):

                    self.known_faces[name].pop(0)

                self.known_faces[name].append(
                    normalize_embedding(
                        self.last_embedding
                    )
                )

                self.notification_text = (
                    f"Registered: {name}"
                )

                self.notification_time = time.time()

            print("註冊成功:", name)

            return True

        except Exception as e:

            print("註冊失敗:", e)

            return False

    # ========================================================
    # recognize face
    # ========================================================

    def recognize_face(
        self,
        embedding,
        angle="front"
    ):

        best_sim = -1

        best_name = "Unknown"

        query_embedding = normalize_embedding(
            embedding
        )

        with self.lock:

            known_faces = {
                name: list(emb_list)
                for name, emb_list in self.known_faces.items()
            }

        for known_name, emb_list in known_faces.items():

            if len(emb_list) == 0:
                continue

            max_sim = -1

            for known_emb in emb_list:

                sim = cosine_similarity(
                    query_embedding,
                    known_emb
                )

                if sim > max_sim:

                    max_sim = sim

            if max_sim > best_sim:

                best_sim = max_sim

                best_name = known_name

        threshold = get_similarity_threshold(
            angle
        )

        accepted = best_sim > threshold

        if not accepted:
            best_name = "Unknown"

        return {
            "name": best_name,
            "score": float(best_sim),
            "accepted": accepted,
            "threshold": threshold,
            "label": (
                f"{best_name} "
                f"({best_sim:.2f})"
            )
        }

    # ========================================================
    # stabilize recognition
    # ========================================================

    def stabilize_recognition(self, recog_result):

        if not recog_result["accepted"]:
            return recog_result

        current_time = time.time()
        name = recog_result["name"]

        with self.lock:

            self.recent_recognitions = [
                item
                for item in self.recent_recognitions
                if (
                    current_time - item["time"]
                    <= STABLE_WINDOW_SECONDS
                )
            ]

            self.recent_recognitions.append({
                "time": current_time,
                "name": name
            })

            stable_hits = sum(
                1
                for item in self.recent_recognitions
                if item["name"] == name
            )

        strong_match = (
            recog_result["score"] >= SIM_THRESHOLD
        )

        if (
            stable_hits >= MIN_STABLE_HITS or
            strong_match
        ):
            return recog_result

        pending_result = dict(recog_result)
        pending_result["accepted"] = False
        pending_result["label"] = (
            f"Checking {name} "
            f"({recog_result['score']:.2f})"
        )

        return pending_result

    # ========================================================
    # process frame
    # ========================================================

    def process_frame(self):

        ret, frame = self.cap.read()

        if not ret:

            self.cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                0
            )

            ret, frame = self.cap.read()

            if not ret:
                return None

        # ====================================================
        # resize
        # ====================================================

        if (
            FRAME_WIDTH is not None and
            FRAME_HEIGHT is not None
        ):

            frame = cv2.resize(
                frame,
                (
                    FRAME_WIDTH,
                    FRAME_HEIGHT
                )
            )

        frame_h, frame_w = frame.shape[:2]

        self.current_frame_shape = (
            frame_h,
            frame_w
        )

        # ====================================================
        # ROI
        # ====================================================

        roi_w = int(
            frame_w *
            ROI_WIDTH_RATIO
        )

        roi_h = int(
            frame_h *
            ROI_HEIGHT_RATIO
        )

        roi_x1 = (
            frame_w - roi_w
        ) // 2

        roi_y1 = (
            frame_h - roi_h
        ) // 2

        roi_x2 = roi_x1 + roi_w
        roi_y2 = roi_y1 + roi_h

        roi_frame = frame[
            roi_y1:roi_y2,
            roi_x1:roi_x2
        ]

        # ====================================================
        # recognition
        # ====================================================

        if self.frame_id % RECOG_SKIP == 0:

            faces = self.app.get(
                roi_frame
            )

            best_face = None

            best_score = -999999

            center_x = frame_w / 2
            center_y = frame_h / 2

            for face in faces:

                box = face.bbox.astype(int)

                x1 = box[0] + roi_x1
                y1 = box[1] + roi_y1
                x2 = box[2] + roi_x1
                y2 = box[3] + roi_y1

                w = x2 - x1
                h = y2 - y1

                if (
                    w < MIN_FACE_SIZE or
                    h < MIN_FACE_SIZE
                ):
                    continue

                area = w * h

                face_cx = x1 + w / 2
                face_cy = y1 + h / 2

                dist = np.sqrt(
                    (face_cx - center_x) ** 2 +
                    (face_cy - center_y) ** 2
                )

                score = area - (dist * 300)

                if score > best_score:

                    best_score = score

                    best_face = face

            # =================================================
            # detect success
            # =================================================

            if best_face is not None:

                face = best_face

                box = face.bbox.astype(int)

                x1 = box[0] + roi_x1
                y1 = box[1] + roi_y1
                x2 = box[2] + roi_x1
                y2 = box[3] + roi_y1

                w = x2 - x1
                h = y2 - y1

                # =================================================
                # 106 landmarks
                # =================================================

                landmarks = face.landmark_2d_106.copy()

                landmarks[:, 0] += roi_x1
                landmarks[:, 1] += roi_y1

                trust = compute_trust(
                    (x1, y1, w, h),
                    frame.shape
                )

                (
                    angle,
                    yaw,
                    pitch,
                    roll

                ) = self.estimate_face_angle_3d(
                    frame,
                    (
                        x1,
                        y1,
                        x2,
                        y2
                    ),
                    landmarks
                )

                recog_result = self.recognize_face(
                    face.embedding,
                    angle
                )

                recog_result = self.stabilize_recognition(
                    recog_result
                )

                label = recog_result["label"]

                pure_name = recog_result["name"]

                self.auto_collect_embedding(
                    pure_name,
                    face.embedding,
                    angle,
                    trust,
                    w,
                    h,
                    recog_result["accepted"]
                )

                with self.lock:

                    self.last_embedding = (
                        face.embedding.copy()
                    )

                    self.last_face_time = time.time()

                    self.cached_result = {

                        'box': (
                            x1,
                            y1,
                            x2,
                            y2
                        ),

                        'label': label,

                        'name': pure_name,

                        'similarity': recog_result["score"],

                        'threshold': recog_result["threshold"],

                        'accepted': recog_result["accepted"],

                        'trust': trust,

                        'landmarks': landmarks,

                        'angle': angle,

                        'yaw': yaw,

                        'pitch': pitch,

                        'roll': roll
                    }

                    self.keep_counter = KEEP_FRAME

            else:

                with self.lock:

                    self.cached_result = None

                    self.keep_counter = 0

        elif self.cached_result is not None:

            with self.lock:

                if self.keep_counter > 0:
                    self.keep_counter -= 1

                else:
                    self.cached_result = None

        # ====================================================
        # draw roi
        # ====================================================

        cv2.rectangle(
            frame,
            (roi_x1, roi_y1),
            (roi_x2, roi_y2),
            (255, 200, 0),
            2
        )

        cv2.putText(
            frame,
            "Detection Area",
            (roi_x1, roi_y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 200, 0),
            2
        )

        # ====================================================
        # draw face
        # ====================================================

        with self.lock:

            cached_result = self.cached_result

        if cached_result is not None:

            x1, y1, x2, y2 = (
                cached_result['box']
            )

            name = (
                cached_result['name']
            )

            similarity = (
                cached_result['similarity']
            )

            trust = (
                cached_result['trust']
            )

            landmarks = (
                cached_result['landmarks']
            )

            angle = (
                cached_result['angle']
            )

            yaw = (
                cached_result['yaw']
            )

            pitch = (
                cached_result['pitch']
            )

            # box

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            pose_y = min(
                y2 + 22,
                frame.shape[0] - 10
            )

            cv2.putText(
                frame,
                (
                    f"Y:{yaw:.1f} "
                    f"| P:{pitch:.1f}"
                ),
                (x1, pose_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

            # label

            cv2.putText(
                frame,
                (
                    f"{name} "
                    f"| Sim:{similarity:.2f} "
                    f"| Trust:{trust:.2f} "
                    f"| {angle}"
                ),
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            # landmarks

            if SHOW_KPS:

                for pt in landmarks:

                    cv2.circle(
                        frame,
                        (
                            int(pt[0]),
                            int(pt[1])
                        ),
                        2,
                        (0, 0, 255),
                        -1
                    )

        # ====================================================
        # notification
        # ====================================================

        if (
            self.notification_text != "" and
            time.time() -
            self.notification_time < 2
        ):

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.9
            thickness = 2

            text_size, baseline = cv2.getTextSize(
                self.notification_text,
                font,
                font_scale,
                thickness
            )

            text_w, text_h = text_size

            box_x1 = 20
            box_y1 = 60
            box_x2 = min(
                frame.shape[1] - 20,
                box_x1 + text_w + 20
            )
            box_y2 = box_y1 + text_h + baseline + 18

            cv2.rectangle(
                frame,
                (box_x1, box_y1),
                (box_x2, box_y2),
                (0, 180, 0),
                -1
            )

            cv2.putText(
                frame,
                self.notification_text,
                (box_x1 + 10, box_y2 - baseline - 8),
                font,
                font_scale,
                (255, 255, 255),
                thickness
            )

        # ====================================================
        # FPS
        # ====================================================

        fps = 1 / max(
            time.time() -
            self.prev_time,
            0.0001
        )

        self.prev_time = time.time()

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 0),
            2
        )

        # ====================================================
        # encode
        # ====================================================

        ret, buffer = cv2.imencode(
            '.jpg',
            frame,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                JPEG_QUALITY
            ]
        )

        self.frame_id += 1

        if not ret:
            return None

        return buffer.tobytes()
