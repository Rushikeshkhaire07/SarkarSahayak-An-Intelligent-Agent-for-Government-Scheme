"""Local user account storage for SarkarSahayak using SQLite and scrypt password hashing.

Uses only Python's standard library (sqlite3, hashlib.scrypt, secrets, hmac).
Passwords are never stored in plaintext.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
from pathlib import Path
import re
import sqlite3
import secrets
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_AUTH_DB = PROJECT_DIR / "data" / "users.db"

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_KEY_LEN = 32


@contextmanager
def _connect(db_path: Path) -> Iterator[sqlite3.Connection]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    cols = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def init_auth_db(db_path: Path = DEFAULT_AUTH_DB) -> None:
    """Create and migrate users and chat_messages tables safely."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TEXT NOT NULL,
                theme_mode TEXT DEFAULT 'dark',
                preferred_lang TEXT DEFAULT 'auto',
                location TEXT DEFAULT '',
                last_login_at TEXT DEFAULT ''
            )
            """
        )
        _ensure_column(conn, "users", "theme_mode", "TEXT DEFAULT 'dark'")
        _ensure_column(conn, "users", "preferred_lang", "TEXT DEFAULT 'auto'")
        _ensure_column(conn, "users", "location", "TEXT DEFAULT ''")
        _ensure_column(conn, "users", "last_login_at", "TEXT DEFAULT ''")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                chat_id TEXT NOT NULL,
                msg_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                meta_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                feedback INTEGER
            )
            """
        )
        _ensure_column(conn, "chat_messages", "feedback", "INTEGER")
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_chat_messages_user_chat
            ON chat_messages (user_id, chat_id, id)
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL
            )
            """
        )


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def create_session(
    user_id: str,
    *,
    ttl_days: int = 7,
    db_path: Path = DEFAULT_AUTH_DB,
) -> str | None:
    """Create a persistent hashed session token in SQLite and return the raw token."""
    uid = _parse_numeric_user_id(user_id)
    if uid is None:
        return None
    init_auth_db(db_path)
    raw_token = secrets.token_urlsafe(32)
    token_hash = _hash_token(raw_token)
    now = datetime.now(timezone.utc)
    expires = now + timedelta(days=ttl_days)
    with _connect(db_path) as conn:
        # Clean up any expired sessions opportunistically.
        conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (now.isoformat(),))
        conn.execute(
            "INSERT INTO sessions (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
            (token_hash, uid, now.isoformat(), expires.isoformat()),
        )
    return raw_token


def get_user_by_session(
    raw_token: str,
    *,
    db_path: Path = DEFAULT_AUTH_DB,
) -> dict[str, Any] | None:
    """Return the user dict if raw_token maps to a valid, unexpired session."""
    if not raw_token or len(raw_token) < 16:
        return None
    init_auth_db(db_path)
    token_hash = _hash_token(raw_token)
    now_iso = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT u.* FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ? AND s.expires_at > ?
            """,
            (token_hash, now_iso),
        ).fetchone()
    return _row_to_user(row) if row is not None else None


def revoke_session(
    raw_token: str,
    *,
    db_path: Path = DEFAULT_AUTH_DB,
) -> None:
    """Invalidate a session token on sign out."""
    if not raw_token:
        return
    init_auth_db(db_path)
    token_hash = _hash_token(raw_token)
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))


def _row_to_user(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": f"local_{row['id']}",
        "name": str(row["name"]),
        "email": str(row["email"]),
        "provider": "local",
        "theme_mode": str(row["theme_mode"] or "dark"),
        "preferred_lang": str(row["preferred_lang"] or "auto"),
        "location": str(row["location"] or ""),
        "created_at": str(row["created_at"] or ""),
        "last_login_at": str(row["last_login_at"] or ""),
    }


def _parse_numeric_user_id(user_id: str) -> int | None:
    if user_id.startswith("local_") and user_id[6:].isdigit():
        return int(user_id[6:])
    return None


def update_user_profile(
    user_id: str,
    *,
    name: str | None = None,
    theme_mode: str | None = None,
    preferred_lang: str | None = None,
    location: str | None = None,
    db_path: Path = DEFAULT_AUTH_DB,
) -> dict[str, Any] | None:
    """Persist updated profile fields/preferences for a local user."""
    uid = _parse_numeric_user_id(user_id)
    if uid is None:
        return None
    init_auth_db(db_path)

    updates: list[str] = []
    params: list[Any] = []
    if name is not None and len(name.strip()) >= 2:
        updates.append("name = ?")
        params.append(name.strip())
    if theme_mode in ("light", "dark"):
        updates.append("theme_mode = ?")
        params.append(theme_mode)
    if preferred_lang in ("auto", "en", "hi", "mr"):
        updates.append("preferred_lang = ?")
        params.append(preferred_lang)
    if location is not None:
        updates.append("location = ?")
        params.append(location.strip()[:80])

    with _connect(db_path) as conn:
        if updates:
            params.append(uid)
            conn.execute(f"UPDATE users SET {', '.join(updates)} WHERE id = ?", params)
        row = conn.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
    return _row_to_user(row) if row is not None else None


def save_message_feedback(
    user_id: str,
    msg_id: str,
    rating: int | None,
    db_path: Path = DEFAULT_AUTH_DB,
) -> None:
    """Persist thumbs-up (1) / thumbs-down (0) feedback on an assistant reply."""
    init_auth_db(db_path)
    val = int(rating) if rating in (0, 1) else None
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE chat_messages SET feedback = ? WHERE user_id = ? AND msg_id = ?",
            (val, user_id, msg_id),
        )


def save_chat_message(
    user_id: str,
    chat_id: str,
    msg: dict[str, Any],
    db_path: Path = DEFAULT_AUTH_DB,
) -> None:
    """Persist a single user or assistant chat message for a user."""
    init_auth_db(db_path)
    msg_id = str(msg.get("id") or secrets.token_hex(12))
    role = str(msg.get("role") or "user")
    content = str(msg.get("content") or "")
    meta = {k: v for k, v in msg.items() if k not in ("id", "role", "content")}
    created_at = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO chat_messages (user_id, chat_id, msg_id, role, content, meta_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (user_id, chat_id, msg_id, role, content, json.dumps(meta, ensure_ascii=False), created_at),
        )


def load_user_chats(
    user_id: str,
    db_path: Path = DEFAULT_AUTH_DB,
) -> dict[str, list[dict[str, Any]]]:
    """Load all persisted chats for a user, ordered oldest -> most recently active."""
    init_auth_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT chat_id, msg_id, role, content, meta_json, feedback
            FROM chat_messages
            WHERE user_id = ?
            ORDER BY id ASC
            """,
            (user_id,),
        ).fetchall()

    chats: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        cid = str(row["chat_id"])
        try:
            meta = json.loads(row["meta_json"]) if row["meta_json"] else {}
        except json.JSONDecodeError:
            meta = {}
        msg: dict[str, Any] = {
            "id": str(row["msg_id"]),
            "role": str(row["role"]),
            "content": str(row["content"]),
            **meta,
        }
        if row["feedback"] in (0, 1):
            msg["feedback"] = int(row["feedback"])
        if cid in chats:
            # Move active chat to the end so sidebar lists most recent first.
            chats[cid] = chats.pop(cid)
            chats[cid].append(msg)
        else:
            chats[cid] = [msg]
    return chats


def _hash_password(password: str, salt_hex: str) -> str:
    salt = bytes.fromhex(salt_hex)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_KEY_LEN,
    )
    return derived.hex()


def register_user(
    name: str,
    email: str,
    password: str,
    confirm_password: str,
    db_path: Path = DEFAULT_AUTH_DB,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Validate and register a new user account. Returns (ok, message, user_dict)."""
    clean_name = name.strip()
    clean_email = email.strip().lower()

    if len(clean_name) < 2:
        return False, "Please enter your full name (at least 2 characters).", None
    if not _EMAIL_RE.match(clean_email):
        return False, "Please enter a valid email address.", None
    if len(password) < 8:
        return False, "Password must be at least 8 characters long.", None
    if password != confirm_password:
        return False, "Passwords do not match.", None

    init_auth_db(db_path)
    salt_hex = secrets.token_hex(16)
    pw_hash = _hash_password(password, salt_hex)
    created_at = datetime.now(timezone.utc).isoformat()

    try:
        with _connect(db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO users (name, email, password_hash, salt, created_at, theme_mode, preferred_lang, location, last_login_at)
                VALUES (?, ?, ?, ?, ?, 'dark', 'auto', '', ?)
                """,
                (clean_name, clean_email, pw_hash, salt_hex, created_at, created_at),
            )
            user_id = int(cursor.lastrowid)
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    except sqlite3.IntegrityError:
        return False, "An account with this email already exists. Please sign in instead.", None

    return (True, "Account created successfully.", _row_to_user(row))


def authenticate_user(
    email: str,
    password: str,
    db_path: Path = DEFAULT_AUTH_DB,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Verify email and password against stored scrypt hash and update last_login_at."""
    clean_email = email.strip().lower()
    if not clean_email or not password:
        return False, "Please enter both your email and password.", None

    init_auth_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE email = ?",
            (clean_email,),
        ).fetchone()

    if row is None:
        return False, "Incorrect email or password.", None

    computed = _hash_password(password, row["salt"])
    if not hmac.compare_digest(computed, row["password_hash"]):
        return False, "Incorrect email or password.", None

    previous_login = str(row["last_login_at"] or "")
    now_iso = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        conn.execute("UPDATE users SET last_login_at = ? WHERE id = ?", (now_iso, row["id"]))

    user = _row_to_user(row)
    user["previous_login_at"] = previous_login
    user["last_login_at"] = now_iso
    return (True, "Signed in successfully.", user)
