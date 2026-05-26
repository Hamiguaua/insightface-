# 社區門禁系統（Flask + MySQL）

這個專案把你現有的人臉辨識程式接到一個社區門禁網站上，並共用同一個 MySQL 資料庫。

## 功能
- 儀表板：即時統計、最近通行紀錄、設備狀態
- 住戶管理：新增 / 刪除住戶
- 人臉資料：管理 embedding
- 出入紀錄：記錄辨識結果、信任值、信心分數
- 設備管理：管理門口攝影機與門禁設備
- API：`POST /api/access-log` 可讓辨識程式寫入紀錄

## 資料庫
先執行 `sql/init_community_gate_db.sql`

預設連線設定：
- host: `localhost`
- user: `root`
- password: `3628`
- db: `community_gate_db`

也可以改成環境變數：
- `DB_HOST`
- `DB_USER`
- `DB_PASSWORD`
- `DB_NAME`
- `DB_PORT`

## 啟動
```bash
pip install flask pymysql numpy
python app.py
```

打開：`http://127.0.0.1:5000`

## 與你原本辨識程式整合
你的辨識程式已經可以直接沿用 `FaceDB`：
- `get_all_faces()` 讀取人臉
- `insert_face()` 新增人臉
- `add_access_log()` 寫入出入紀錄

你只要在辨識成功或門禁開啟時呼叫：

```python
from database import FaceDB

db = FaceDB()
db.add_access_log(
    resident_name="Nick",
    result="granted",
    confidence=0.92,
    trust_score=0.88,
    camera_id="Gate-01"
)
db.close()
```
