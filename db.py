"""SQLite database initialization and realistic cohort seed data."""

from __future__ import annotations

import os
import random
import sqlite3
from datetime import datetime, timedelta

import avatar_gen

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "placement.db")


def get_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    """Return a SQLite connection with row_factory enabled."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str = DB_PATH) -> None:
    """Create tables if they do not exist and seed initial records if empty."""
    conn = get_connection(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                roll_no TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                email TEXT NOT NULL,
                department TEXT NOT NULL,
                batch_year TEXT NOT NULL,
                gender TEXT NOT NULL,
                cgpa REAL NOT NULL,
                attendance REAL NOT NULL,
                aptitude_score REAL NOT NULL,
                coding_score REAL NOT NULL,
                resume_score REAL NOT NULL,
                communication_score REAL NOT NULL,
                mock_interview_score REAL NOT NULL,
                core_cs_score REAL NOT NULL,
                projects_count INTEGER NOT NULL DEFAULT 2,
                certifications_count INTEGER NOT NULL DEFAULT 1,
                avatar_url TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS assessments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                period_label TEXT NOT NULL,
                aptitude REAL NOT NULL,
                coding REAL NOT NULL,
                resume REAL NOT NULL,
                communication REAL NOT NULL,
                mock_interview REAL NOT NULL,
                attendance REAL NOT NULL,
                recorded_at TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                predicted_label TEXT NOT NULL,
                readiness_probability REAL NOT NULL,
                weak_areas_json TEXT NOT NULL,
                recommendations_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
            );
            """
        )

        # Safe schema migration if an existing placement.db predates avatar_url
        cols = {r[1] for r in conn.execute("PRAGMA table_info(students)").fetchall()}
        if "avatar_url" not in cols:
            conn.execute("ALTER TABLE students ADD COLUMN avatar_url TEXT NOT NULL DEFAULT ''")

        count = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        if count == 0:
            _seed_data(conn)
        else:
            missing = conn.execute(
                "SELECT id, roll_no, name, gender FROM students WHERE avatar_url IS NULL OR avatar_url = ''"
            ).fetchall()
            for row in missing:
                url = avatar_gen.generate_student_avatar_svg(row["roll_no"], row["name"], row["gender"])
                conn.execute("UPDATE students SET avatar_url = ? WHERE id = ?", (url, row["id"]))
        conn.commit()
    finally:
        conn.close()


def _clamp(val: float, low: float = 15.0, high: float = 98.0) -> float:
    return round(max(low, min(high, val)), 1)


def _seed_data(conn: sqlite3.Connection) -> None:
    """Seed 32 realistic students across departments with 6-period assessment history."""
    rng = random.Random(42)

    profiles = [
        # (roll, name, dept, batch, gender, cgpa, att, apt, cod, res, comm, mock, cs, proj, cert, trend)
        ("22CS001", "Aarav Sharma", "CSE", "2026", "M", 8.7, 92.0, 78.0, 85.0, 84.0, 79.0, 85.0, 82.0, 4, 3, "up"),
        ("22CS002", "Priya Nair", "CSE", "2026", "F", 9.1, 95.0, 89.0, 91.0, 88.0, 86.0, 88.0, 90.0, 5, 4, "up"),
        ("22CS003", "Rohan Verma", "CSE", "2026", "M", 7.2, 76.0, 64.0, 46.0, 68.0, 58.0, 51.0, 62.0, 2, 1, "flat"),
        ("22CS004", "Ananya Iyer", "IT", "2026", "F", 8.4, 88.0, 76.0, 74.0, 81.0, 89.0, 80.0, 75.0, 3, 2, "up"),
        ("22CS005", "Karthik Reddy", "AI & DS", "2026", "M", 8.1, 84.0, 82.0, 87.0, 71.0, 55.0, 62.0, 84.0, 4, 2, "up"),
        ("22CS006", "Sneha Kulkarni", "ECE", "2026", "F", 7.8, 91.0, 72.0, 54.0, 74.0, 82.0, 68.0, 65.0, 2, 2, "up"),
        ("22CS007", "Vikramaditya Rao", "CSE", "2026", "M", 6.6, 68.0, 48.0, 42.0, 52.0, 49.0, 44.0, 51.0, 1, 0, "down"),
        ("22CS008", "Meera Krishnan", "IT", "2026", "F", 8.9, 94.0, 85.0, 83.0, 90.0, 91.0, 87.0, 86.0, 4, 3, "up"),
        ("22CS009", "Aditya Joshi", "AI & DS", "2026", "M", 7.5, 81.0, 69.0, 78.0, 59.0, 63.0, 66.0, 74.0, 3, 1, "up"),
        ("22CS010", "Divya Menon", "CSE", "2026", "F", 8.0, 86.0, 58.0, 77.0, 79.0, 74.0, 71.0, 76.0, 3, 2, "up"),
        ("22CS011", "Siddharth Patel", "ECE", "2026", "M", 6.9, 74.0, 54.0, 39.0, 61.0, 66.0, 48.0, 55.0, 1, 1, "flat"),
        ("22CS012", "Ishita Banerjee", "IT", "2026", "F", 8.3, 89.0, 81.0, 69.0, 85.0, 84.0, 77.0, 78.0, 3, 3, "up"),
        ("22CS013", "Nikhil Choudhary", "CSBS", "2026", "M", 7.7, 83.0, 74.0, 62.0, 77.0, 79.0, 70.0, 71.0, 2, 2, "up"),
        ("22CS014", "Pooja Deshmukh", "CSE", "2026", "F", 9.3, 97.0, 92.0, 94.0, 91.0, 88.0, 92.0, 93.0, 5, 4, "up"),
        ("22CS015", "Arjun Malhotra", "AI & DS", "2026", "M", 6.4, 62.0, 44.0, 49.0, 46.0, 52.0, 41.0, 48.0, 1, 0, "down"),
        ("22CS016", "Kavya Sundaram", "CSE", "2026", "F", 8.6, 90.0, 83.0, 81.0, 86.0, 82.0, 83.0, 85.0, 4, 3, "up"),
        ("22CS017", "Rahul Sengupta", "ECE", "2026", "M", 7.4, 79.0, 67.0, 58.0, 64.0, 61.0, 57.0, 63.0, 2, 1, "flat"),
        ("22CS018", "Nandini Gupta", "IT", "2026", "F", 7.9, 85.0, 75.0, 66.0, 49.0, 78.0, 72.0, 70.0, 2, 2, "up"),
        ("22CS019", "Varun Hegde", "CSBS", "2026", "M", 8.2, 87.0, 79.0, 76.0, 82.0, 85.0, 79.0, 77.0, 3, 3, "up"),
        ("22CS020", "Tanvi Saxena", "AI & DS", "2026", "F", 7.1, 77.0, 61.0, 72.0, 63.0, 47.0, 54.0, 69.0, 2, 1, "flat"),
        ("22CS021", "Manish Tiwari", "CSE", "2026", "M", 6.8, 71.0, 52.0, 56.0, 54.0, 51.0, 46.0, 58.0, 1, 1, "down"),
        ("22CS022", "Shreya Chatterjee", "IT", "2026", "F", 8.8, 93.0, 86.0, 84.0, 87.0, 89.0, 86.0, 88.0, 4, 3, "up"),
        ("22CS023", "Deepak Yadav", "ECE", "2026", "M", 7.3, 82.0, 71.0, 48.0, 66.0, 68.0, 59.0, 60.0, 2, 1, "flat"),
        ("22CS024", "Ritika Agarwal", "CSBS", "2026", "F", 8.5, 91.0, 84.0, 73.0, 88.0, 90.0, 82.0, 80.0, 3, 3, "up"),
        ("23CS025", "Harshvardhan Singh", "CSE", "2027", "M", 7.6, 80.0, 68.0, 75.0, 69.0, 64.0, 63.0, 73.0, 2, 2, "up"),
        ("23CS026", "Aishwarya Bhat", "AI & DS", "2027", "F", 8.4, 89.0, 80.0, 82.0, 78.0, 77.0, 76.0, 81.0, 3, 2, "up"),
        ("23CS027", "Pranav Kulkarni", "IT", "2027", "M", 6.7, 69.0, 49.0, 51.0, 55.0, 59.0, 45.0, 54.0, 1, 1, "flat"),
        ("23CS028", "Lakshmi Narayanan", "ECE", "2027", "F", 7.9, 86.0, 77.0, 61.0, 75.0, 79.0, 70.0, 68.0, 2, 2, "up"),
        ("23CS029", "Yashwant Kumar", "CSBS", "2027", "M", 7.0, 73.0, 63.0, 53.0, 58.0, 62.0, 55.0, 61.0, 2, 1, "flat"),
        ("23CS030", "Swati Mishra", "CSE", "2027", "F", 8.7, 92.0, 87.0, 88.0, 83.0, 81.0, 84.0, 86.0, 4, 3, "up"),
        ("23CS031", "Gaurav Bansal", "AI & DS", "2027", "M", 7.8, 84.0, 73.0, 79.0, 72.0, 60.0, 67.0, 78.0, 3, 2, "up"),
        ("23CS032", "Bhavna Rajput", "IT", "2027", "F", 6.5, 66.0, 46.0, 43.0, 51.0, 54.0, 42.0, 49.0, 1, 0, "down"),
    ]

    base_date = datetime(2026, 10, 15)
    periods = ["Test 1", "Test 2", "Test 3", "Test 4", "Test 5", "Current"]

    for idx, p in enumerate(profiles):
        roll, name, dept, batch, gender, cgpa, att, apt, cod, res, comm, mock, cs, proj, cert, trend = p
        email = name.lower().replace(" ", ".") + "@campus.edu"
        updated_at = (base_date + timedelta(days=35 + (idx % 5))).strftime("%Y-%m-%d")
        avatar_url = avatar_gen.generate_student_avatar_svg(roll, name, gender)

        cur = conn.execute(
            """
            INSERT INTO students (
                roll_no, name, email, department, batch_year, gender, cgpa,
                attendance, aptitude_score, coding_score, resume_score,
                communication_score, mock_interview_score, core_cs_score,
                projects_count, certifications_count, avatar_url, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                roll, name, email, dept, batch, gender, cgpa,
                att, apt, cod, res, comm, mock, cs, proj, cert, avatar_url, updated_at,
            ),
        )
        student_id = cur.lastrowid

        # Generate 6 historical assessment snapshots leading up to current scores
        for step, label in enumerate(periods):
            steps_back = len(periods) - 1 - step
            if steps_back == 0:
                s_apt, s_cod, s_res, s_comm, s_mock, s_att = apt, cod, res, comm, mock, att
            else:
                if trend == "up":
                    delta = -steps_back * rng.uniform(2.2, 4.2)
                elif trend == "down":
                    delta = steps_back * rng.uniform(1.2, 2.8)
                else:
                    delta = rng.uniform(-3.5, 3.5)

                s_apt = _clamp(apt + delta + rng.uniform(-3.0, 3.0))
                s_cod = _clamp(cod + delta + rng.uniform(-4.0, 3.5))
                s_res = _clamp(res + delta * 0.7 + rng.uniform(-2.0, 2.0))
                s_comm = _clamp(comm + delta * 0.8 + rng.uniform(-2.5, 2.5))
                s_mock = _clamp(mock + delta * 0.9 + rng.uniform(-3.5, 3.0))
                s_att = _clamp(att + rng.uniform(-4.0, 3.0), 45.0, 100.0)

            rec_date = (base_date + timedelta(days=step * 7)).strftime("%Y-%m-%d")
            conn.execute(
                """
                INSERT INTO assessments (
                    student_id, period_label, aptitude, coding, resume,
                    communication, mock_interview, attendance, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (student_id, label, s_apt, s_cod, s_res, s_comm, s_mock, s_att, rec_date),
            )
