"""Flask Web Application: AI-Based Student Placement Readiness Tracking & Prediction."""

from __future__ import annotations

import io
import json
import os
from datetime import datetime

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request
from werkzeug.utils import secure_filename

import avatar_gen
import db
import ml_engine
import rule_engine

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB max upload

UPLOAD_AVATARS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "uploads", "avatars")
ALLOWED_AVATAR_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg"}

# Ensure database and trained Random Forest model exist on startup
db.init_db()
ml_engine.load_model_and_metrics()


def _get_cohort_averages(conn) -> dict[str, float]:
    """Compute cohort mean scores using Pandas from SQLite students table."""
    df = pd.read_sql_query(
        """
        SELECT aptitude_score, coding_score, resume_score,
               communication_score, mock_interview_score,
               core_cs_score, attendance
        FROM students
        """,
        conn,
    )
    if df.empty:
        return {}
    return {col: round(float(df[col].mean()), 1) for col in df.columns}


def _build_student_payload(conn, student_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM students WHERE id = ?", (student_id,)).fetchone()
    if row is None:
        return None
    student = dict(row)

    history_rows = conn.execute(
        """
        SELECT period_label, aptitude, coding, resume, communication,
               mock_interview, attendance, recorded_at
        FROM assessments
        WHERE student_id = ?
        ORDER BY id ASC
        """,
        (student_id,),
    ).fetchall()
    history = [dict(r) for r in history_rows]

    cohort_avgs = _get_cohort_averages(conn)
    ml_pred = ml_engine.predict_student_readiness(student)
    weak_analysis = rule_engine.detect_weak_areas(student, cohort_avgs)
    recommendations = rule_engine.generate_recommendations(student, weak_analysis)

    # Compute overall pillar average and deltas across assessment history
    core_five = [
        student["aptitude_score"],
        student["coding_score"],
        student["resume_score"],
        student["communication_score"],
        student["mock_interview_score"],
    ]
    overall_score = round(sum(core_five) / len(core_five), 1)

    if len(history) >= 2:
        prev = history[-2]
        curr = history[-1]
        coding_delta = round(curr["coding"] - prev["coding"], 1)
        soft_curr = (curr["communication"] + curr["resume"]) / 2.0
        soft_prev = (prev["communication"] + prev["resume"]) / 2.0
        soft_delta = round(soft_curr - soft_prev, 1)
        apt_delta = round(curr["aptitude"] - prev["aptitude"], 1)
    else:
        coding_delta = 0.0
        soft_delta = 0.0
        apt_delta = 0.0

    _, model_metrics = ml_engine.load_model_and_metrics()

    return {
        "student": student,
        "overall_score": overall_score,
        "deltas": {
            "aptitude": apt_delta,
            "coding": coding_delta,
            "soft_skills": soft_delta,
        },
        "cohort_averages": cohort_avgs,
        "history": history,
        "ml_prediction": ml_pred,
        "weak_analysis": weak_analysis,
        "recommendations": recommendations,
        "model_summary": {
            "algorithm": model_metrics["algorithm"],
            "accuracy": model_metrics["accuracy"],
            "feature_importances": model_metrics["feature_importances"][:5],
        },
    }


@app.route("/")
def student_dashboard():
    return render_template("student.html", active_page="student")


@app.route("/faculty")
def faculty_dashboard():
    return render_template("faculty.html", active_page="faculty")


@app.route("/api/students", methods=["GET"])
def list_students():
    conn = db.get_connection()
    try:
        rows = conn.execute(
            "SELECT id, roll_no, name, department, batch_year, avatar_url FROM students ORDER BY id ASC"
        ).fetchall()
        return jsonify({"students": [dict(r) for r in rows]})
    finally:
        conn.close()


@app.route("/api/student/<int:student_id>", methods=["GET"])
def get_student(student_id: int):
    conn = db.get_connection()
    try:
        payload = _build_student_payload(conn, student_id)
        if payload is None:
            return jsonify({"error": "Student not found"}), 404
        return jsonify(payload)
    finally:
        conn.close()


@app.route("/api/student/<int:student_id>/assessment", methods=["POST"])
def log_assessment(student_id: int):
    data = request.get_json(silent=True) or {}
    conn = db.get_connection()
    try:
        row = conn.execute("SELECT * FROM students WHERE id = ?", (student_id,)).fetchone()
        if row is None:
            return jsonify({"error": "Student not found"}), 404

        student = dict(row)
        fields = [
            ("aptitude_score", "aptitude", 0, 100),
            ("coding_score", "coding", 0, 100),
            ("resume_score", "resume", 0, 100),
            ("communication_score", "communication", 0, 100),
            ("mock_interview_score", "mock_interview", 0, 100),
            ("attendance", "attendance", 0, 100),
            ("core_cs_score", "core_cs_score", 0, 100),
            ("cgpa", "cgpa", 0, 10),
        ]

        updated = dict(student)
        for db_col, payload_key, lo, hi in fields:
            raw = data.get(payload_key, data.get(db_col, student[db_col]))
            val = max(float(lo), min(float(hi), float(raw)))
            updated[db_col] = round(val, 2 if db_col == "cgpa" else 1)

        if "projects_count" in data:
            updated["projects_count"] = max(0, min(15, int(data["projects_count"])))

        today = datetime.now().strftime("%Y-%m-%d")
        period_label = str(data.get("period_label") or f"Eval {datetime.now().strftime('%m/%d')}").strip()[:20]

        conn.execute(
            """
            UPDATE students
            SET aptitude_score = ?, coding_score = ?, resume_score = ?,
                communication_score = ?, mock_interview_score = ?,
                attendance = ?, core_cs_score = ?, cgpa = ?,
                projects_count = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                updated["aptitude_score"],
                updated["coding_score"],
                updated["resume_score"],
                updated["communication_score"],
                updated["mock_interview_score"],
                updated["attendance"],
                updated["core_cs_score"],
                updated["cgpa"],
                updated["projects_count"],
                today,
                student_id,
            ),
        )

        conn.execute(
            """
            INSERT INTO assessments (
                student_id, period_label, aptitude, coding, resume,
                communication, mock_interview, attendance, recorded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                student_id,
                period_label,
                updated["aptitude_score"],
                updated["coding_score"],
                updated["resume_score"],
                updated["communication_score"],
                updated["mock_interview_score"],
                updated["attendance"],
                today,
            ),
        )

        # Log fresh ML prediction + rule recommendations
        cohort_avgs = _get_cohort_averages(conn)
        ml_pred = ml_engine.predict_student_readiness(updated)
        weak = rule_engine.detect_weak_areas(updated, cohort_avgs)
        recs = rule_engine.generate_recommendations(updated, weak)

        conn.execute(
            """
            INSERT INTO prediction_logs (
                student_id, predicted_label, readiness_probability,
                weak_areas_json, recommendations_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                student_id,
                ml_pred["predicted_label"],
                ml_pred["readiness_score"],
                json.dumps([w["name"] for w in weak["weak_areas"]]),
                json.dumps([r["rule_id"] for r in recs]),
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ),
        )
        conn.commit()

        payload = _build_student_payload(conn, student_id)
        return jsonify(payload), 200
    finally:
        conn.close()


@app.route("/api/student", methods=["POST"])
def create_student():
    data = request.get_json(silent=True) or {}
    name = str(data.get("name", "")).strip()
    roll_no = str(data.get("roll_no", "")).strip()
    if not name or not roll_no:
        return jsonify({"error": "Name and Roll Number are required"}), 400

    dept = str(data.get("department", "CSE")).strip()
    batch = str(data.get("batch_year", "2026")).strip()
    gender = str(data.get("gender", "M")).strip()[:1].upper() or "M"
    email = str(data.get("email") or name.lower().replace(" ", ".") + "@campus.edu").strip()

    def _num(key: str, default: float, lo: float = 0, hi: float = 100) -> float:
        return round(max(lo, min(hi, float(data.get(key, default)))), 1)

    apt = _num("aptitude_score", 65)
    cod = _num("coding_score", 60)
    res = _num("resume_score", 65)
    comm = _num("communication_score", 65)
    mock = _num("mock_interview_score", 60)
    att = _num("attendance", 82)
    cs = _num("core_cs_score", 65)
    cgpa = round(max(4.0, min(10.0, float(data.get("cgpa", 7.5)))), 2)
    proj = max(0, min(10, int(data.get("projects_count", 2))))
    today = datetime.now().strftime("%Y-%m-%d")
    avatar_url = avatar_gen.generate_student_avatar_svg(roll_no, name, gender)

    conn = db.get_connection()
    try:
        cur = conn.execute(
            """
            INSERT INTO students (
                roll_no, name, email, department, batch_year, gender, cgpa,
                attendance, aptitude_score, coding_score, resume_score,
                communication_score, mock_interview_score, core_cs_score,
                projects_count, certifications_count, avatar_url, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
            """,
            (roll_no, name, email, dept, batch, gender, cgpa, att, apt, cod, res, comm, mock, cs, proj, avatar_url, today),
        )
        sid = cur.lastrowid
        conn.execute(
            """
            INSERT INTO assessments (
                student_id, period_label, aptitude, coding, resume,
                communication, mock_interview, attendance, recorded_at
            ) VALUES (?, 'Baseline', ?, ?, ?, ?, ?, ?, ?)
            """,
            (sid, apt, cod, res, comm, mock, att, today),
        )
        conn.commit()
        payload = _build_student_payload(conn, sid)
        return jsonify(payload), 201
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400
    finally:
        conn.close()


@app.route("/api/student/<int:student_id>/avatar", methods=["POST"])
def upload_student_avatar(student_id: int):
    if "avatar" not in request.files:
        return jsonify({"error": "No image file provided"}), 400
    file = request.files["avatar"]
    if not file or not file.filename:
        return jsonify({"error": "Empty file"}), 400

    ext = os.path.splitext(secure_filename(file.filename))[1].lower()
    if ext not in ALLOWED_AVATAR_EXTS:
        return jsonify({"error": f"Unsupported image type '{ext}'"}), 400

    conn = db.get_connection()
    try:
        row = conn.execute("SELECT id, roll_no FROM students WHERE id = ?", (student_id,)).fetchone()
        if row is None:
            return jsonify({"error": "Student not found"}), 404

        os.makedirs(UPLOAD_AVATARS_DIR, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d%H%M%S")
        safe_roll = "".join(c for c in row["roll_no"] if c.isalnum() or c in ("-", "_")) or str(student_id)
        filename = f"{safe_roll}_{stamp}{ext}"
        file.save(os.path.join(UPLOAD_AVATARS_DIR, filename))

        avatar_url = f"/static/uploads/avatars/{filename}"
        conn.execute("UPDATE students SET avatar_url = ? WHERE id = ?", (avatar_url, student_id))
        conn.commit()
        return jsonify({"avatar_url": avatar_url}), 200
    finally:
        conn.close()


def _get_enriched_faculty_df(conn) -> tuple[pd.DataFrame, dict[str, float]]:
    students_df = pd.read_sql_query("SELECT * FROM students ORDER BY id ASC", conn)
    if students_df.empty:
        return students_df, {}

    records = students_df.to_dict(orient="records")
    pred_df = ml_engine.predict_cohort_dataframe(records)
    cohort_avgs = _get_cohort_averages(conn)

    weak_primary = []
    weak_counts = []
    weak_list = []
    avg_pillar = []

    for rec in records:
        wa = rule_engine.detect_weak_areas(rec, cohort_avgs)
        weak_primary.append(wa["primary_weak_area"])
        weak_counts.append(wa["weak_count"])
        weak_list.append([w["name"] for w in wa["weak_areas"]])
        avg_val = round(
            (
                rec["aptitude_score"]
                + rec["coding_score"]
                + rec["resume_score"]
                + rec["communication_score"]
                + rec["mock_interview_score"]
            )
            / 5.0,
            1,
        )
        avg_pillar.append(avg_val)

    pred_df["primary_weak_area"] = weak_primary
    pred_df["weak_count"] = weak_counts
    pred_df["weak_areas"] = weak_list
    pred_df["avg_pillar"] = avg_pillar
    return pred_df, cohort_avgs


@app.route("/api/faculty/overview", methods=["GET"])
def faculty_overview():
    conn = db.get_connection()
    try:
        df, cohort_avgs = _get_enriched_faculty_df(conn)
        if df.empty:
            return jsonify({"students": [], "summary": {}, "charts": {}, "filters": {}})

        total = int(len(df))
        ready_count = int((df["predicted_label"] == "Placement Ready").sum())
        moderate_count = int((df["predicted_label"] == "Moderate Prep").sum())
        support_count = int((df["predicted_label"] == "Needs Support").sum())

        # Weak-area counts across all students
        weak_freq: dict[str, int] = {
            "Aptitude": 0,
            "Coding": 0,
            "Resume": 0,
            "Communication": 0,
            "Mock Interview": 0,
            "Core CS": 0,
            "Attendance": 0,
        }
        for areas in df["weak_areas"]:
            for a in areas:
                if a in weak_freq:
                    weak_freq[a] += 1

        # Department-wise readiness summary via Pandas groupby
        dept_groups = []
        for dept, grp in df.groupby("department"):
            dept_groups.append(
                {
                    "department": dept,
                    "count": int(len(grp)),
                    "avg_readiness": round(float(grp["readiness_score"].mean()), 1),
                    "ready_count": int((grp["predicted_label"] == "Placement Ready").sum()),
                    "moderate_count": int((grp["predicted_label"] == "Moderate Prep").sum()),
                    "support_count": int((grp["predicted_label"] == "Needs Support").sum()),
                }
            )
        dept_groups.sort(key=lambda x: -x["avg_readiness"])

        _, model_metrics = ml_engine.load_model_and_metrics()

        students_out = df.to_dict(orient="records")
        return jsonify(
            {
                "students": students_out,
                "summary": {
                    "total_students": total,
                    "ready_count": ready_count,
                    "moderate_count": moderate_count,
                    "support_count": support_count,
                    "ready_pct": round((ready_count / total) * 100, 1),
                    "avg_readiness": round(float(df["readiness_score"].mean()), 1),
                    "cohort_averages": cohort_avgs,
                    "model_accuracy": model_metrics["accuracy"],
                },
                "charts": {
                    "weak_area_frequency": weak_freq,
                    "department_readiness": dept_groups,
                    "feature_importances": model_metrics["feature_importances"],
                },
                "filters": {
                    "departments": sorted(df["department"].unique().tolist()),
                    "batches": sorted(df["batch_year"].unique().tolist()),
                    "genders": sorted(df["gender"].unique().tolist()),
                    "statuses": ["Placement Ready", "Moderate Prep", "Needs Support"],
                    "weak_areas": ["Aptitude", "Coding", "Resume", "Communication", "Mock Interview", "Core CS", "Attendance"],
                },
            }
        )
    finally:
        conn.close()


@app.route("/api/faculty/export", methods=["GET"])
def export_faculty_csv():
    conn = db.get_connection()
    try:
        df, _ = _get_enriched_faculty_df(conn)
        export_cols = [
            "roll_no", "name", "department", "batch_year", "gender", "cgpa",
            "attendance", "aptitude_score", "coding_score", "resume_score",
            "communication_score", "mock_interview_score", "core_cs_score",
            "readiness_score", "predicted_label", "primary_weak_area", "updated_at",
        ]
        out_df = df[export_cols]
        buf = io.StringIO()
        out_df.to_csv(buf, index=False)
        return Response(
            buf.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=placement_readiness_cohort.csv"},
        )
    finally:
        conn.close()


@app.route("/api/student/<int:student_id>/report", methods=["GET"])
def download_student_report(student_id: int):
    conn = db.get_connection()
    try:
        payload = _build_student_payload(conn, student_id)
        if payload is None:
            return jsonify({"error": "Student not found"}), 404
        s = payload["student"]
        ml_p = payload["ml_prediction"]
        weak = payload["weak_analysis"]
        recs = payload["recommendations"]

        lines = [
            "================================================================",
            "      STUDENT PLACEMENT READINESS & IMPROVEMENT REPORT          ",
            "================================================================",
            f"Student Name     : {s['name']} ({s['roll_no']})",
            f"Department/Batch : {s['department']} | Batch {s['batch_year']} | CGPA: {s['cgpa']}",
            f"Report Date      : {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            "",
            "--- ML READINESS PREDICTION (Random Forest Classifier) ---",
            f"Predicted Status : {ml_p['predicted_label']}",
            f"Readiness Index  : {ml_p['readiness_score']}% (Confidence: {ml_p['confidence']}%)",
            "",
            "--- PERFORMANCE PILLARS ---",
        ]
        for p in weak["pillars"]:
            lines.append(
                f"  - {p['name']:<16}: {p['score']:>5.1f}%  (Benchmark: {p['benchmark']:.0f}%, Status: {p['status']})"
            )
        lines.append("")
        lines.append("--- DETECTED WEAK AREAS ---")
        if weak["weak_areas"]:
            for w in weak["weak_areas"]:
                lines.append(f"  * {w['name']}: {w['score']}% ({w['status']}, Gap: -{w['gap']}%)")
        else:
            lines.append("  * None — all pillars meet or exceed placement readiness thresholds.")
        lines.append("")
        lines.append("--- PERSONALIZED RECOMMENDATIONS (Rule-Based Engine) ---")
        for r in recs:
            lines.append(f"  [{r['rule_id']}] ({r['priority']}) {r['title']}")
            lines.append(f"     Trigger : {r['condition']}")
            lines.append(f"     Action  : {r['action_plan']}")
            lines.append(f"     Target  : {r['target_metric']}")
        lines.append("================================================================")

        filename = f"{s['roll_no']}_placement_report.txt"
        return Response(
            "\n".join(lines),
            mimetype="text/plain",
            headers={"Content-Disposition": f"attachment; filename={filename}"},
        )
    finally:
        conn.close()


@app.route("/api/model/info", methods=["GET"])
def get_model_info():
    _, metrics = ml_engine.load_model_and_metrics()
    return jsonify(metrics)


@app.route("/api/model/retrain", methods=["POST"])
def retrain_model():
    metrics = ml_engine.train_and_save_model()
    return jsonify({"status": "retrained", "metrics": metrics})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False)
