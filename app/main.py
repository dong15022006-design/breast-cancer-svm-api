from pathlib import Path
import json
import joblib
import numpy as np
import hashlib
import sqlite3
from datetime import datetime, timedelta
from fastapi import FastAPI, HTTPException, Depends, Response, Cookie
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from jose import JWTError, jwt
from pydantic import BaseModel, Field
from passlib.context import CryptContext
import os

# ============ CẤU HÌNH ĐƯỜNG DẪN ============
# Lấy thư mục chứa file main.py hiện tại (thư mục app/)
BASE_DIR = Path(__file__).resolve().parent

# 1. Đường dẫn tới model (lùi ra ngoài 1 cấp để vào thư mục gốc, rồi vào artifacts)
MODEL_PATH = BASE_DIR.parent / "artifacts/breast_cancer_svm.joblib"
META_PATH = BASE_DIR.parent / "artifacts/metadata.json"

# 2. Đường dẫn static: vì main.py nằm trong app/, static cũng nằm trong app/
STATIC_DIR = BASE_DIR / "static"

# 3. Đường dẫn database
DB_PATH = BASE_DIR.parent / "database.db"

# ============ CẤU HÌNH BẢO MẬT & DATABASE ============
SECRET_KEY = "doi-secret-key-nay-di-abc123xyz-2026"
ALGORITHM = "HS256"
TOKEN_EXPIRE_SECONDS = 86400
IS_PRODUCTION = os.getenv("RENDER", False) or os.getenv("ENVIRONMENT", "") == "production"

# Cấu hình mã hóa mật khẩu
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# ============ KHỞI TẠO MODEL ============
model = joblib.load(MODEL_PATH)
metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
FEATURE_NAMES = metadata["feature_names"]

app = FastAPI(
    title="Breast Cancer SVM API",
    version=metadata["model_version"],
    description="Educational demonstration only",
)

# ============ TỰ ĐỘNG TẠO DATABASE & ADMIN (Dành cho Render Free) ============
def init_db_on_startup():
    try:
        conn = sqlite3.connect(DB_PATH)
        # Tạo bảng nếu chưa có
        conn.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL
            )
        ''')
        # Kiểm tra xem có user nào chưa, nếu chưa thì tạo admin
        cursor = conn.execute('SELECT count(*) FROM users')
        count = cursor.fetchone()[0]
        if count == 0:
            hashed_pw = pwd_context.hash('dong123')
            conn.execute('INSERT INTO users (username, password_hash) VALUES (?, ?)', ('dong2006', hashed_pw))
            conn.commit()
            print("✅ Đã tự động tạo tài khoản admin (dong2006/dong123)")
        conn.close()
    except Exception as e:
        print(f"❌ Lỗi khởi tạo database: {e}")

# Gọi hàm này ngay khi app khởi động
init_db_on_startup()

# ============ AUTH HELPERS ============

def create_token(username: str) -> str:
    payload = {
        "sub": username,
        "exp": datetime.utcnow() + timedelta(seconds=TOKEN_EXPIRE_SECONDS),
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)

def verify_token(token: str):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
        return username
    except JWTError as e:
        print(f"❌ Lỗi giải mã JWTError: {e}")
        return None

def require_auth(access_token: str = Cookie(None)):
    if not access_token:
        raise HTTPException(401, "Chưa đăng nhập")
    user = verify_token(access_token)
    if not user:
        raise HTTPException(401, "Token hết hạn hoặc không hợp lệ")
    return user

# ============ MODELS ============

class LoginRequest(BaseModel):
    username: str
    password: str

class PredictionRequest(BaseModel):
    features: dict[str, float] = Field(..., description="Exactly 30 features")

class PredictionResponse(BaseModel):
    predicted_class: int
    predicted_label: str
    probability_malignant: float
    probability_benign: float
    model_version: str
    warning: str

def build_vector(payload: PredictionRequest) -> np.ndarray:
    feats = payload.features
    missing = [f for f in FEATURE_NAMES if f not in feats]
    extra = [k for k in feats if k not in FEATURE_NAMES]
    if missing or extra:
        raise HTTPException(422, detail={"missing": missing, "extra": extra})
    values = []
    for f in FEATURE_NAMES:
        v = feats[f]
        if not isinstance(v, (int, float)) or not np.isfinite(v):
            raise HTTPException(422, detail=f"Invalid value for '{f}': {v}")
        values.append(float(v))
    return np.array(values, dtype=float).reshape(1, -1)

# ============ AUTH ENDPOINTS (ĐÃ SỬA SANG SQL) ============

@app.post("/login")
def login(data: LoginRequest, response: Response):
    # 1. Kết nối Database
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row # Cho phép truy cập cột bằng tên (vd: user['password_hash'])
    
    # 2. Truy vấn SQL tìm user
    user = conn.execute('SELECT * FROM users WHERE username = ?', (data.username,)).fetchone()
    conn.close()

    # 3. Kiểm tra user có tồn tại và mật khẩu có khớp không
    if not user or not pwd_context.verify(data.password, user['password_hash']):
        raise HTTPException(401, "Sai username hoặc password")

    # 4. Tạo token JWT và set cookie
    token = create_token(data.username)
    response.set_cookie(
        key="access_token",
        value=token,
        httponly=True,
        samesite="lax",
        secure=False,
        path="/",
        domain=None,
    )
    return {
        "ok": True,
        "user": data.username,
        "expires_in_seconds": TOKEN_EXPIRE_SECONDS,
    }

@app.post("/logout")
def logout(response: Response):
    response.delete_cookie(
        key="access_token",
        path="/",
        samesite="lax",
        secure=IS_PRODUCTION,
    )
    return {"ok": True}

@app.get("/me")
def me(user: str = Depends(require_auth)):
    return {"user": user}

class RegisterRequest(BaseModel):
    username: str
    password: str

@app.post("/register")
def register(data: RegisterRequest):
    # 1. Kiểm tra độ dài mật khẩu (ví dụ tối thiểu 6 ký tự)
    if len(data.password) < 6:
        raise HTTPException(400, "Mật khẩu phải có ít nhất 6 ký tự")
    
    # 2. Kết nối DB
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    
    # 3. Kiểm tra xem username đã tồn tại chưa
    existing_user = conn.execute('SELECT * FROM users WHERE username = ?', (data.username,)).fetchone()
    if existing_user:
        conn.close()
        raise HTTPException(400, "Tên đăng nhập đã tồn tại")
    
    # 4. Mã hóa mật khẩu và lưu vào DB
    hashed_pw = pwd_context.hash(data.password)
    try:
        conn.execute('INSERT INTO users (username, password_hash) VALUES (?, ?)', (data.username, hashed_pw))
        conn.commit()
    except Exception as e:
        conn.close()
        raise HTTPException(500, f"Lỗi tạo tài khoản: {str(e)}")
    
    conn.close()
    return {"ok": True, "message": "Tạo tài khoản thành công!"}

# ============ API ENDPOINTS ============

@app.get("/api")
def api_root(user: str = Depends(require_auth)):
    return {"service": "Breast Cancer SVM API", "user": user, "warning": metadata["warning"]}

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None, "model_version": metadata["model_version"]}

@app.get("/metadata")
def get_metadata(user: str = Depends(require_auth)):
    return metadata

@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, user: str = Depends(require_auth)):
    x = build_vector(payload)
    predicted_class = int(model.predict(x)[0])
    probabilities = model.predict_proba(x)[0]
    classes = list(model.named_steps["svc"].classes_)
    p = {int(c): float(v) for c, v in zip(classes, probabilities)}
    return PredictionResponse(
        predicted_class=predicted_class,
        predicted_label=metadata["class_mapping"][str(predicted_class)],
        probability_malignant=p[0],
        probability_benign=p[1],
        model_version=metadata["model_version"],
        warning=metadata["warning"],
    )

# ============ PAGE ============

@app.get("/")
def index_page(response: Response, access_token: str = Cookie(None)):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    
    # --- THÊM 2 DÒNG DEBUG NÀY VÀO ---
    print(f"🔍 [DEBUG] Token nhận được: {access_token}")
    # ---------------------------------
    
    user = verify_token(access_token) if access_token else None
    
    # --- THÊM DÒNG DEBUG NÀY NỮA ---
    print(f"🔍 [DEBUG] User giải mã được: {user}")
    # -------------------------------
    
    if not user:
        return FileResponse(STATIC_DIR / "login.html")
    return FileResponse(STATIC_DIR / "index.html")

# ============ STATIC FILES ============

# Sửa dòng cuối cùng thành:
app.mount("/static", StaticFiles(directory=str(STATIC_DIR), html=False), name="static")
