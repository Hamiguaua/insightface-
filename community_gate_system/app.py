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
from camera_service import CameraService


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

camera_service = CameraService(0)


# ============================================================
# helper
# ============================================================

def _to_float(value, default=0.0):

    try:
        return float(value)

    except (TypeError, ValueError):
        return default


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

    # 釋放舊來源

    camera_service.release()

    # 切換成影片

    camera_service = CameraService(
        save_path
    )

    return f"已切換影片: {file.filename}"


# ============================================================
# switch webcam
# ============================================================

@app.route('/use_camera')
def use_camera():

    global camera_service

    cam_id = request.args.get(
        "id",
        default=0,
        type=int
    )

    camera_service.release()

    camera_service = CameraService(
        cam_id
    )

    return f"已切換攝影機: {cam_id}"


# ============================================================
# reload source
# ============================================================

@app.route('/reload_video')
def reload_video():

    global camera_service

    path = request.args.get("path")

    if not path:

        return "請提供影片路徑"

    camera_service.release()

    camera_service = CameraService(path)

    return f"已切換影片: {path}"


# ============================================================
# video feed
# ============================================================

@app.route('/video_feed')
def video_feed():

    def generate():

        while True:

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

    global camera_service

    data = request.get_json()

    enabled = data.get(
        "enabled",
        False
    )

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

    global camera_service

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

        return render_template(

            "dashboard.html",

            stats=stats,

            logs=logs,

            devices=devices,

            faces=faces,

            residents=residents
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
            f"Deleted: {name}"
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

        return render_template(

            "residents.html",

            residents=residents,

            faces=faces
        )

    finally:

        db.close()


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

        "message": "log received",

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
