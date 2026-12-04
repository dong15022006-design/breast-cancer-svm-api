import sqlite3
from passlib.context import CryptContext
from pathlib import Path

# Vì file init_db.py đang nằm trong app/static/
# parents[0] là static, parents[1] là app, parents[2] là thư mục gốc breast-cancer-svm-api
BASE_DIR = Path(__file__).resolve().parents[2]

# Tạo file database.db ở thư mục gốc của dự án
DB_PATH = BASE_DIR / "database.db"

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# Kết nối và tạo bảng
conn = sqlite3.connect(DB_PATH)

conn.execute('''
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL
    )
''')

# Tạo tài khoản admin (dong2006 / dong123)
hashed_pw = pwd_context.hash('dong123')
try:
    conn.execute('INSERT INTO users (username, password_hash) VALUES (?, ?)', ('dong2006', hashed_pw))
    conn.commit()
    print("✅ Đã tạo database (tại thư mục gốc) và tài khoản dong2006 thành công!")
except sqlite3.IntegrityError:
    print("⚠️ Tài khoản đã tồn tại.")
finally:
    conn.close()
