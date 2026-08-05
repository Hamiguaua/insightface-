# app.py

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    jsonify,
    Response
)

from datetime import datetime
import os
import time

from database import FaceDB
from camera_service import CameraService, FACE_LANDMARKER_MODEL


# ============================================================
# Flask
# ============================================================

app = Flask(__name__)

app.secret_key = "community-gate-secret-key"


# ============================================================
# CameraService
# ============================================================

# 0 = 預設 webcam
# 1 = 第二台攝影機

camera_service = None
camera_error = None


def _replace_camera_service(video_path):

    global camera_service
    global camera_error

    try:
        next_service = CameraService(video_path)
    except Exception as e:
        camera_error = str(e)
        return False

    if camera_service is not None:
        try:
            camera_service.release()
        except Exception:
            pass

    camera_service = next_service
    camera_error = None
    return True

#切換來源
_replace_camera_service(1)


# ============================================================
# helper
# ============================================================

def _to_float(value, default=0.0):

    try:
        return float(value)

    except (TypeError, ValueError):
        return default


EMERGENCY_MODES = {
    "normal": {
        "label": "正常",
        "severity": "info",
        "strategy": "平常模式：維持一般門禁辨識與設備監控。",
    },
    "power_outage": {
        "label": "停電",
        "severity": "critical",
        "strategy": "停電模式：逃生優先，保留紀錄並提示管理員人工接管。",
    },
    "fire": {
        "label": "火災",
        "severity": "critical",
        "strategy": "火災模式：停止自動註冊，通行狀況改由現場人員確認。",
    },
    "earthquake": {
        "label": "地震",
        "severity": "warning",
        "strategy": "地震模式：維持監控與紀錄，優先協助人員疏散。",
    },
    "manual_emergency": {
        "label": "人工緊急",
        "severity": "critical",
        "strategy": "人工緊急模式：由管理員接管判斷，系統提供狀態與紀錄。",
    },
    "maintenance": {
        "label": "維護",
        "severity": "warning",
        "strategy": "維護模式：設備可能暫時不可用，通行需人工確認。",
    },
}


ACCESS_RESULT_LABELS = {
    "granted": "允許",
    "denied": "拒絕",
    "unknown": "未知",
}

DEVICE_STATUS_LABELS = {
    "online": "在線",
    "offline": "離線",
    "maintenance": "維護中",
}

SEVERITY_LABELS = {
    "info": "資訊",
    "warning": "警告",
    "critical": "嚴重",
}

EVENT_TYPE_LABELS = {
    "emergency_enabled": "啟用緊急模式",
    "emergency_disabled": "解除緊急模式",
}

SOURCE_LABELS = {
    "web": "網頁",
    "system": "系統",
}


def _label_from(mapping, value):

    return mapping.get(value, value)


@app.template_filter("access_result_label")
def access_result_label(value):

    return _label_from(ACCESS_RESULT_LABELS, value)


@app.template_filter("device_status_label")
def device_status_label(value):

    return _label_from(DEVICE_STATUS_LABELS, value)


@app.template_filter("severity_label")
def severity_label(value):

    return _label_from(SEVERITY_LABELS, value)


@app.template_filter("event_type_label")
def event_type_label(value):

    return _label_from(EVENT_TYPE_LABELS, value)


@app.template_filter("source_label")
def source_label(value):

    return _label_from(SOURCE_LABELS, value)


@app.template_filter("operator_label")
def operator_label(value):

    return "管理員" if value == "admin" else value


@app.template_filter("emergency_mode_label")
def emergency_mode_label(value):

    return EMERGENCY_MODES.get(
        value,
        {}
    ).get(
        "label",
        value
    )


@app.template_filter("event_message_label")
def event_message_label(value):

    if not value:
        return value

    text = str(value).replace(
        "admin",
        "管理員"
    )

    if " disabled emergency mode" in text:
        return text.replace(
            " disabled emergency mode",
            " 解除緊急模式"
        )

    if " enabled " in text:
        operator_name, event_detail = text.split(
            " enabled ",
            1
        )
        mode, separator, reason = event_detail.partition(":")
        message = f"{operator_name} 啟用 {emergency_mode_label(mode.strip())} 模式"

        if separator:
            message = f"{message}：{reason.strip()}"

        return message

    return text


def _emergency_view_model(state):

    mode = (
        state or {}
    ).get(
        "mode",
        "normal"
    )

    meta = EMERGENCY_MODES.get(
        mode,
        EMERGENCY_MODES["normal"]
    )

    return {
        "mode": mode,
        "label": meta["label"],
        "severity": meta["severity"],
        "strategy": meta["strategy"],
        "is_active": mode != "normal",
        "raw": state or {},
    }


def _collect_health():

    checks = {}

    cap = getattr(
        camera_service,
        "cap",
        None
    )

    camera_ok = False

    try:
        camera_ok = bool(
            cap is not None and cap.isOpened()
        )
    except Exception:
        camera_ok = False

    checks["camera"] = {
        "ok": camera_ok,
        "label": "正常" if camera_ok else "異常",
        "message": "攝影機可讀取" if camera_ok else (camera_error or "攝影機未連線或無法開啟"),
    }

    database_ok = False

    try:
        db = FaceDB()
        db.close()
        database_ok = True
    except Exception as e:
        checks["database"] = {
            "ok": False,
            "label": "異常",
            "message": str(e),
        }

    if database_ok:
        checks["database"] = {
            "ok": True,
            "label": "正常",
            "message": "MySQL 可連線",
        }

    model_file_ok = FACE_LANDMARKER_MODEL.exists()

    insightface_ok = getattr(
        camera_service,
        "app",
        None
    ) is not None

    mediapipe_ok = getattr(
        camera_service,
        "face_landmarker",
        None
    ) is not None

    checks["model"] = {
        "ok": bool(model_file_ok and insightface_ok),
        "label": "已載入" if model_file_ok and insightface_ok else "異常",
        "message": (
            "InsightFace 已初始化，MediaPipe 已載入"
            if mediapipe_ok
            else "InsightFace 已初始化，MediaPipe landmark 模型未載入"
        ) if model_file_ok and insightface_ok else "模型檔不存在或辨識模型未初始化",
        "model_path": str(FACE_LANDMARKER_MODEL),
        "mediapipe_loaded": mediapipe_ok,
    }

    service_ok = camera_ok and database_ok and checks["model"]["ok"]

    checks["service"] = {
        "ok": service_ok,
        "label": "正常" if service_ok else "需確認",
        "message": "核心服務正常" if service_ok else "至少一個核心項目異常",
    }

    return {
        "ok": service_ok,
        "checked_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "checks": checks,
    }


# ============================================================
# upload folder
# ============================================================

UPLOAD_FOLDER = "uploads"

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)


# ============================================================
# upload video
# ============================================================

@app.route(
    '/upload_video',
    methods=['POST']
)
def upload_video():

    global camera_service

    if 'video' not in request.files:

        return "沒有影片"

    file = request.files['video']

    if file.filename == '':

        return "沒有選擇影片"

    # 儲存影片

    save_path = os.path.join(
        UPLOAD_FOLDER,
        file.filename
    )

    file.save(save_path)

    if not _replace_camera_service(save_path):
        return "影片來源無法開啟，已保留原本攝影機來源", 503

    return f"已切換影片: {file.filename}"


# ============================================================
# switch webcam
# ============================================================

@app.route('/use_camera')
def use_camera():

    cam_id = request.args.get(
        "id",
        default=0,
        type=int
    )

    if not _replace_camera_service(cam_id):
        return f"攝影機無法開啟: {cam_id}", 503

    return f"已切換攝影機: {cam_id}"


# ============================================================
# reload source
# ============================================================

@app.route('/reload_video')
def reload_video():

    path = request.args.get("path")

    if not path:

        return "請提供影片路徑"

    if not _replace_camera_service(path):
        return f"影片來源無法開啟: {path}", 503

    return f"已切換影片: {path}"


# ============================================================
# video feed
# ============================================================

@app.route('/video_feed')
def video_feed():

    def generate():

        while True:

            if camera_service is None:
                break

            frame = camera_service.process_frame()

            if frame is None:
                break

            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' +
                frame +
                b'\r\n'
            )

    return Response(
        generate(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


# ============================================================
# auto register
# ============================================================

@app.route(
    '/toggle_auto_register',
    methods=['POST']
)
def toggle_auto_register():

    data = request.get_json()

    enabled = data.get(
        "enabled",
        False
    )

    if camera_service is None:
        return jsonify({
            "success": False,
            "error": "攝影機不可用"
        }), 503

    camera_service.enable_auto_register = enabled

    return jsonify({

        "success": True,

        "enabled": enabled
    })


# ============================================================
# register face
# ============================================================

@app.route(
    '/register_face',
    methods=['POST']
)
def register_face():

    name = request.form.get(
        'name',
        ''
    ).strip()

    if not name:

        flash(
            '請輸入姓名',
            'error'
        )

        return redirect(
            url_for('faces_page')
        )

    if camera_service is None:
        flash(
            '攝影機目前不可用，無法註冊人臉',
            'error'
        )

        return redirect(
            url_for('faces_page')
        )

    success = camera_service.register_face(
        name
    )

    if success:

        flash(
            f'已成功註冊 {name}',
            'success'
        )

    else:

        flash(
            '目前沒有可註冊的人臉，請對準鏡頭',
            'error'
        )

    return redirect(
        url_for('faces_page')
    )


# ============================================================
# inject current time
# ============================================================

@app.context_processor
def inject_now():

    return {
        "now": datetime.now()
    }


# ============================================================
# dashboard
# ============================================================

@app.route("/")
def dashboard():

    db = FaceDB()

    try:

        stats = db.get_dashboard_stats()

        logs = db.get_recent_logs(10)

        devices = db.get_devices()

        faces = db.get_face_records()

        residents = db.get_residents()

        emergency_state = _emergency_view_model(
            db.get_emergency_state()
        )

        return render_template(

            "dashboard.html",

            stats=stats,

            logs=logs,

            devices=devices,

            faces=faces,

            residents=residents,

            emergency_state=emergency_state
        )

    finally:

        db.close()


# ============================================================
# faces
# ============================================================

@app.route("/faces")
def faces_page():

    db = FaceDB()

    try:

        faces = db.get_face_records()

        return render_template(
            "faces.html",
            faces=faces
        )

    finally:

        db.close()


# ============================================================
# delete face
# ============================================================

@app.route(
    "/faces/delete/<name>",
    methods=["POST"]
)
def delete_face(name):

    global camera_service

    db = FaceDB()

    try:

        # ====================================================
        # 刪除資料庫
        # ====================================================

        db.delete_face(name)

        # ====================================================
        # 清除 runtime faces cache
        # ====================================================

        if name in camera_service.known_faces:

            del camera_service.known_faces[name]

        # ====================================================
        # 如果目前畫面還顯示這個人
        # 立即清掉畫面 cache
        # ====================================================

        if camera_service.cached_result is not None:

            label = (
                camera_service.cached_result['label']
            )

            current_name = (
                label.split(" ")[0]
            )

            if current_name == name:

                camera_service.cached_result = None

                camera_service.last_embedding = None

                camera_service.keep_counter = 0

        # ====================================================
        # notification
        # ====================================================

        camera_service.notification_text = (
            f"已刪除：{name}"
        )

        camera_service.notification_time = time.time()

        flash(
            f"{name} 的所有人臉資料已刪除",
            "success"
        )

    finally:

        db.close()

    return redirect(
        url_for("faces_page")
    )

# ============================================================
# residents
# ============================================================

@app.route(
    "/residents",
    methods=["GET", "POST"]
)
def residents_page():

    db = FaceDB()

    try:

        if request.method == "POST":

            resident_no = request.form.get(
                "resident_no",
                ""
            ).strip() or None

            name = request.form.get(
                "name",
                ""
            ).strip()

            building = request.form.get(
                "building",
                ""
            ).strip() or None

            floor = request.form.get(
                "floor",
                ""
            ).strip() or None

            unit_no = request.form.get(
                "unit_no",
                ""
            ).strip() or None

            phone = request.form.get(
                "phone",
                ""
            ).strip() or None

            status = request.form.get(
                "status",
                "active"
            )

            note = request.form.get(
                "note",
                ""
            ).strip() or None

            face_id = request.form.get(
                "face_id",
                ""
            ).strip() or None

            face_id = int(face_id) if face_id else None

            if not name:

                flash(
                    "住戶姓名不能為空",
                    "error"
                )

                return redirect(
                    url_for("residents_page")
                )

            db.add_resident(

                resident_no,

                name,

                building,

                floor,

                unit_no,

                phone,

                status,

                note,

                face_id
            )

            flash(
                f"已新增住戶：{name}",
                "success"
            )

            return redirect(
                url_for("residents_page")
            )

        residents = db.get_residents()

        faces = db.get_face_records()

        resident_labels = db.get_resident_field_labels()

        return render_template(

            "residents.html",

            residents=residents,

            faces=faces,

            resident_labels=resident_labels
        )

    finally:

        db.close()


@app.route(
    "/residents/field-labels",
    methods=["POST"]
)
def update_resident_field_labels():

    db = FaceDB()

    try:

        db.update_resident_field_labels(request.form)

        flash(
            "已更新住戶欄位名稱",
            "success"
        )

    finally:

        db.close()

    return redirect(
        url_for("residents_page")
    )


@app.route(
    "/residents/delete/<int:resident_id>",
    methods=["POST"]
)
def delete_resident(resident_id):

    db = FaceDB()

    try:

        db.delete_resident(resident_id)

        flash(
            "已刪除住戶資料",
            "success"
        )

    finally:

        db.close()

    return redirect(
        url_for("residents_page")
    )


# ============================================================
# logs
# ============================================================

@app.route("/logs")
def logs_page():

    db = FaceDB()

    try:

        logs = db.get_recent_logs(200)

        return render_template(
            "logs.html",
            logs=logs
        )

    finally:

        db.close()


# ============================================================
# devices
# ============================================================

@app.route(
    "/devices",
    methods=["GET", "POST"]
)
def devices_page():

    db = FaceDB()

    try:

        if request.method == "POST":

            device_name = request.form.get(
                "device_name",
                ""
            ).strip()

            location = request.form.get(
                "location",
                ""
            ).strip() or None

            status = request.form.get(
                "status",
                "offline"
            )

            note = request.form.get(
                "note",
                ""
            ).strip() or None

            if not device_name:

                flash(
                    "設備名稱不能為空",
                    "error"
                )

                return redirect(
                    url_for("devices_page")
                )

            db.add_device(

                device_name,

                location,

                status,

                note,

                None
            )

            flash(
                f"已新增設備：{device_name}",
                "success"
            )

            return redirect(
                url_for("devices_page")
            )

        devices = db.get_devices()

        return render_template(
            "devices.html",
            devices=devices
        )

    finally:

        db.close()


# ============================================================
# delete device
# ============================================================

@app.route(
    "/devices/delete/<int:device_id>",
    methods=["POST"]
)
def delete_device(device_id):

    db = FaceDB()

    try:

        db.delete_device(device_id)

        flash(
            "設備已刪除",
            "success"
        )

    finally:

        db.close()

    return redirect(
        url_for("devices_page")
    )


# ============================================================
# emergency mode
# ============================================================

@app.route("/emergency")
def emergency_page():

    db = FaceDB()

    try:

        emergency_state = _emergency_view_model(
            db.get_emergency_state()
        )

        events = db.get_recent_system_events(30)

        return render_template(
            "emergency.html",
            emergency_state=emergency_state,
            health=_collect_health(),
            events=events,
            modes=EMERGENCY_MODES
        )

    finally:

        db.close()


@app.route(
    "/emergency/enable",
    methods=["POST"]
)
def enable_emergency():

    global camera_service

    mode = request.form.get(
        "mode",
        ""
    ).strip()

    if mode not in EMERGENCY_MODES or mode == "normal":

        flash(
            "不支援的緊急模式",
            "error"
        )

        return redirect(
            url_for("emergency_page")
        )

    reason = request.form.get(
        "reason",
        mode
    ).strip() or mode

    note = request.form.get(
        "note",
        ""
    ).strip() or None

    operator_name = request.form.get(
        "operator_name",
        "管理員"
    ).strip() or "管理員"

    db = FaceDB()

    try:

        db.enable_emergency_mode(
            mode,
            reason,
            note,
            operator_name
        )

        db.add_system_event(
            "emergency_enabled",
            EMERGENCY_MODES[mode]["severity"],
            "web",
            f"{operator_name} 啟用 {EMERGENCY_MODES[mode]['label']} 模式：{reason}"
        )

        if camera_service is not None:
            camera_service.enable_auto_register = False

        flash(
            f"已啟用緊急模式：{EMERGENCY_MODES[mode]['label']}",
            "success"
        )

    finally:

        db.close()

    return redirect(
        url_for("emergency_page")
    )


@app.route(
    "/emergency/disable",
    methods=["POST"]
)
def disable_emergency():

    note = request.form.get(
        "note",
        ""
    ).strip() or None

    operator_name = request.form.get(
        "operator_name",
        "管理員"
    ).strip() or "管理員"

    db = FaceDB()

    try:

        db.disable_emergency_mode(
            note,
            operator_name
        )

        db.add_system_event(
            "emergency_disabled",
            "info",
            "web",
            f"{operator_name} 解除緊急模式"
        )

        flash(
            "已解除緊急模式",
            "success"
        )

    finally:

        db.close()

    return redirect(
        url_for("emergency_page")
    )


@app.route("/api/health")
def api_health():

    health = _collect_health()

    status_code = 200 if health["ok"] else 503

    return jsonify(health), status_code


@app.route("/api/emergency-status")
def api_emergency_status():

    db = FaceDB()

    try:

        emergency_state = _emergency_view_model(
            db.get_emergency_state()
        )

        return jsonify({
            "success": True,
            "state": emergency_state
        })

    finally:

        db.close()


# ============================================================
# API access log
# ============================================================

@app.route(
    "/api/access-log",
    methods=["POST"]
)
def api_access_log():

    payload = (
        request.get_json(
            silent=True
        ) or request.form
    )

    return jsonify({

        "success": True,

        "message": "已收到紀錄",

        "data": dict(payload)
    })


# ============================================================
# API stats
# ============================================================

@app.route("/api/stats")
def api_stats():

    db = FaceDB()

    try:

        return jsonify(
            db.get_dashboard_stats()
        )

    finally:

        db.close()


# ============================================================
# main
# ============================================================

if __name__ == "__main__":

    app.run(

        host="0.0.0.0",

        port=5000,

        debug=False,

        threaded=True
    )
