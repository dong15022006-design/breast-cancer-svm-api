import sqlite3
from passlib.context import CryptContext

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
conn = sqlite3.connect('database.db')

conn.execute('''
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL
    )
''')

hashed_pw = pwd_context.hash('123456')
try:
    conn.execute('INSERT INTO users (username, password_hash) VALUES (?, ?)', ('admin', hashed_pw))
    conn.commit()
    print("Đã tạo database và tài khoản admin (admin/123456)")
except sqlite3.IntegrityError:
    print("Database đã tồn tại.")
finally:
    conn.close()
