"""
NeuroBreathe AI - Database & Authentication Module
Provides SQLite persistence for user accounts, session tokens,
and clinical patient diagnostic test history.
Uses standard library sqlite3, hashlib, and secrets (zero external dependencies).
"""

import sqlite3
import hashlib
import hmac
import secrets
import json
import logging
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any
from pathlib import Path

from backend.config import BASE_DIR

logger = logging.getLogger("neurobreathe.database")
DB_PATH = BASE_DIR / "neurobreathe.db"

def get_db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn

def init_db():
    """Initializes tables and creates demo user if empty."""
    conn = get_db_connection()
    try:
        with conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT UNIQUE NOT NULL COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    full_name TEXT NOT NULL,
                    age INTEGER DEFAULT 55,
                    gender TEXT DEFAULT 'Unspecified',
                    role TEXT DEFAULT 'Clinician',
                    clinic TEXT DEFAULT 'NeuroBreathe Clinic',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS test_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    disease TEXT NOT NULL,
                    test_type TEXT NOT NULL,
                    test_title TEXT NOT NULL,
                    diagnosis TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    risk_color TEXT NOT NULL,
                    score REAL DEFAULT 0.0,
                    summary TEXT,
                    metrics_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_history_user ON test_history(user_id);
                CREATE INDEX IF NOT EXISTS idx_history_disease ON test_history(disease);
                CREATE INDEX IF NOT EXISTS idx_sessions_token ON sessions(token);
            """)

            # Safe migration for existing databases missing clinic column
            try:
                conn.execute("ALTER TABLE users ADD COLUMN clinic TEXT DEFAULT 'NeuroBreathe Clinic';")
            except Exception:
                pass

        # Check if demo account exists
        cur = conn.cursor()
        cur.execute("SELECT id FROM users WHERE email = 'demo@neurobreathe.ai'")
        demo_user = cur.fetchone()
        if not demo_user:
            demo_user_id = create_user(
                email="demo@neurobreathe.ai",
                password="demo1234",
                full_name="Dr. Alex Taylor (Clinical Demo)",
                age=64,
                gender="Male",
                role="Clinician",
                clinic="NeuroBreathe Clinic"
            )
            # Add initial authentic sample diagnostic history for demonstration
            now_iso = datetime.now().isoformat()
            earlier_iso = (datetime.now() - timedelta(days=2)).isoformat()

            add_history_record(
                user_id=demo_user_id,
                disease="parkinson",
                test_type="composite",
                test_title="Unified Multi-Modal Parkinson Assessment",
                diagnosis="Parkinsonian Vocal & Motor Biomarkers Detected",
                risk_level="Elevated Likelihood / Specialist Review",
                risk_color="red",
                score=78.5,
                summary="Sustained 'aah' phonation (65% weight) revealed marked jitter/shimmer instability (88% PD likelihood). Spiral drawing showed 5.2 Hz kinematic action tremor.",
                metrics_json={
                    "vocal_score": 88.0,
                    "spiral_score": 62.0,
                    "mpt_duration": 8.4,
                    "highest_weight_test": "Sustained 'Ahhh' Phonation Hold Test",
                    "top_weight_pct": 65.0
                },
                timestamp=earlier_iso
            )

            add_history_record(
                user_id=demo_user_id,
                disease="respiratory",
                test_type="composite",
                test_title="Unified Multi-Modal Respiratory Assessment",
                diagnosis="Obstructive Airway Pattern Detected (High Suspicion of COPD)",
                risk_level="High Suspicion of COPD / Obstruction",
                risk_color="red",
                score=82.0,
                summary="Electronic lung audio (55% weight) confirmed turbulent expiratory wheezing. Virtual spirometry showed airflow limitation (FEV1/FVC: 62.5% vs 70% cutoff).",
                metrics_json={
                    "lung_audio_score": 88.4,
                    "spirometry_score": 75.0,
                    "fev1_fvc_percent": 62.5,
                    "highest_weight_test": "Lung Audio & Stethoscope Breath Sound",
                    "top_weight_pct": 55.0
                },
                timestamp=now_iso
            )
            logger.info("Initialized default demo clinical account with sample test history.")
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
    finally:
        conn.close()

# Password Hashing Utilities
def hash_password(password: str, salt: Optional[str] = None) -> tuple[str, str]:
    if not salt:
        salt = secrets.token_hex(16)
    hashed = hashlib.pbkdf2_hmac(
        'sha256',
        password.encode('utf-8'),
        salt.encode('utf-8'),
        100000
    ).hex()
    return hashed, salt

def verify_password(password: str, salt: str, expected_hash: str) -> bool:
    candidate_hash = hashlib.pbkdf2_hmac(
        'sha256',
        password.encode('utf-8'),
        salt.encode('utf-8'),
        100000
    ).hex()
    return hmac.compare_digest(candidate_hash, expected_hash)

# User Management
def create_user(
    email: str,
    password: str,
    full_name: str,
    age: int = 50,
    gender: str = "Unspecified",
    role: str = "Clinician",
    clinic: str = "NeuroBreathe Clinic"
) -> int:
    pwd_hash, salt = hash_password(password)
    now = datetime.now().isoformat()
    conn = get_db_connection()
    try:
        with conn:
            cursor = conn.cursor()
            try:
                cursor.execute(
                    """
                    INSERT INTO users (email, password_hash, salt, full_name, age, gender, role, clinic, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (email.strip().lower(), pwd_hash, salt, full_name.strip(), age, gender, role, clinic.strip() if clinic else "NeuroBreathe Clinic", now)
                )
            except sqlite3.OperationalError:
                cursor.execute(
                    """
                    INSERT INTO users (email, password_hash, salt, full_name, age, gender, role, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (email.strip().lower(), pwd_hash, salt, full_name.strip(), age, gender, role, now)
                )
            return cursor.lastrowid
    finally:
        conn.close()

def get_user_by_email(email: str) -> Optional[Dict[str, Any]]:
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute("SELECT * FROM users WHERE email = ? COLLATE NOCASE", (email.strip().lower(),))
        row = cur.fetchone()
        if row:
            return dict(row)
        return None
    finally:
        conn.close()

def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute("SELECT * FROM users WHERE id = ?", (user_id,))
        row = cur.fetchone()
        if row:
            d = dict(row)
            return {
                "id": d["id"],
                "email": d["email"],
                "full_name": d["full_name"],
                "age": d.get("age", 50),
                "gender": d.get("gender", "Unspecified"),
                "role": d.get("role", "Clinician"),
                "clinic": d.get("clinic") or "NeuroBreathe Clinic",
                "created_at": d["created_at"]
            }
        return None
    finally:
        conn.close()

def authenticate_user(email: str, password: str) -> Optional[Dict[str, Any]]:
    user = get_user_by_email(email)
    if not user:
        return None
    if verify_password(password, user["salt"], user["password_hash"]):
        return {
            "id": user["id"],
            "email": user["email"],
            "full_name": user["full_name"],
            "age": user.get("age", 50),
            "gender": user.get("gender", "Unspecified"),
            "role": user.get("role", "Clinician"),
            "clinic": user.get("clinic") or "NeuroBreathe Clinic",
            "created_at": user["created_at"]
        }
    return None

# Session Token Management
def create_session(user_id: int, days_valid: int = 30) -> str:
    token = secrets.token_hex(32)
    now = datetime.now()
    expires = now + timedelta(days=days_valid)
    conn = get_db_connection()
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO sessions (token, user_id, created_at, expires_at)
                VALUES (?, ?, ?, ?)
                """,
                (token, user_id, now.isoformat(), expires.isoformat())
            )
        return token
    finally:
        conn.close()

def get_user_from_token(token: str) -> Optional[Dict[str, Any]]:
    if not token:
        return None
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT s.expires_at, u.*
            FROM sessions s
            JOIN users u ON s.user_id = u.id
            WHERE s.token = ?
            """,
            (token,)
        )
        row = cur.fetchone()
        if not row:
            return None

        # Verify expiry
        expires_at = datetime.fromisoformat(row["expires_at"])
        if datetime.now() > expires_at:
            with conn:
                conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
            return None

        d = dict(row)
        return {
            "id": d["id"],
            "email": d["email"],
            "full_name": d["full_name"],
            "age": d.get("age", 50),
            "gender": d.get("gender", "Unspecified"),
            "role": d.get("role", "Clinician"),
            "clinic": d.get("clinic") or "NeuroBreathe Clinic",
            "created_at": d["created_at"]
        }
    finally:
        conn.close()

def delete_session(token: str):
    conn = get_db_connection()
    try:
        with conn:
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
    finally:
        conn.close()

# Diagnostic Patient History Management
def add_history_record(
    user_id: int,
    disease: str,
    test_type: str,
    test_title: str,
    diagnosis: str,
    risk_level: str,
    risk_color: str,
    score: float,
    summary: str = "",
    metrics_json: Any = None,
    timestamp: Optional[str] = None
) -> int:
    created_at = timestamp or datetime.now().isoformat()
    if isinstance(metrics_json, (dict, list)):
        metrics_str = json.dumps(metrics_json)
    elif metrics_json is not None:
        metrics_str = str(metrics_json)
    else:
        metrics_str = "{}"

    conn = get_db_connection()
    try:
        with conn:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO test_history
                (user_id, disease, test_type, test_title, diagnosis, risk_level, risk_color, score, summary, metrics_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (user_id, disease, test_type, test_title, diagnosis, risk_level, risk_color, score, summary, metrics_str, created_at)
            )
            return cur.lastrowid
    finally:
        conn.close()

def get_user_history(
    user_id: int,
    disease_filter: Optional[str] = None,
    limit: int = 100
) -> List[Dict[str, Any]]:
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        if disease_filter:
            cur.execute(
                """
                SELECT * FROM test_history
                WHERE user_id = ? AND disease = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (user_id, disease_filter.lower(), limit)
            )
        else:
            cur.execute(
                """
                SELECT * FROM test_history
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (user_id, limit)
            )
        rows = cur.fetchall()
        results = []
        for r in rows:
            item = dict(r)
            # Parse metrics JSON
            try:
                item["metrics"] = json.loads(item["metrics_json"]) if item["metrics_json"] else {}
            except Exception:
                item["metrics"] = {}
            results.append(item)
        return results
    finally:
        conn.close()

def delete_history_record(user_id: int, history_id: int) -> bool:
    conn = get_db_connection()
    try:
        with conn:
            cur = conn.cursor()
            cur.execute(
                "DELETE FROM test_history WHERE id = ? AND user_id = ?",
                (history_id, user_id)
            )
            return cur.rowcount > 0
    finally:
        conn.close()

def clear_user_history(user_id: int) -> bool:
    conn = get_db_connection()
    try:
        with conn:
            cur = conn.cursor()
            cur.execute("DELETE FROM test_history WHERE user_id = ?", (user_id,))
            return True
    finally:
        conn.close()
