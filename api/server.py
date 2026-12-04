import json
import time
from datetime import timedelta, timezone
from functools import wraps
import numpy as np
from flask import Flask, jsonify, render_template, request
from sqlalchemy.exc import IntegrityError
from config.settings import BASE_DIR, CapstoneConfig
from core.biometric_engine import BiometricVerificationEngine
from core.database import (
    AttendanceRecord,
    ClassSession,
    EvaluationLog,
    SessionLocal,
    StudentEmbedding,
    User,
    execute_post_viva_biometric_purge,
    initialize_database,
    utcnow,
)
from core.security import decode_and_verify_jwt, issue_jwt_token, verify_password

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "web" / "templates"),
    static_folder=str(BASE_DIR / "web" / "static"),
)

initialize_database()
biometric_engine = BiometricVerificationEngine(threshold=CapstoneConfig.CALIBRATED_THRESHOLD_TAU)


def jwt_required(required_role: str | None = None):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            auth_header = request.headers.get("Authorization", "")
            if not auth_header.startswith("Bearer "):
                return jsonify({"status": "UNAUTHORIZED", "message": "Missing Bearer token."}), 401
            token = auth_header.split(" ", 1)[1].strip()
            try:
                claims = decode_and_verify_jwt(token)
            except ValueError as err:
                return jsonify({"status": "UNAUTHORIZED", "message": str(err)}), 401

            db = SessionLocal()
            try:
                user = db.query(User).filter(User.user_id == claims["sub"]).first()
                if not user:
                    return jsonify({"status": "UNAUTHORIZED", "message": "Account not found."}), 401
                if required_role and user.role != required_role:
                    return jsonify({"status": "FORBIDDEN", "message": f"Requires role: {required_role}"}), 403
                request.current_user = user
                return fn(*args, **kwargs)
            finally:
                db.close()

        return wrapper

    return decorator


def record_telemetry(
    db,
    test_case_id: str,
    session_id: str | None,
    claimed_user_id: str | None,
    subject_type: str,
    outcome_status: str,
    distance: float | None,
    detect_ms: int,
    embed_ms: int,
    db_ms: int,
    total_ms: int,
):
    db.add(
        EvaluationLog(
            test_case_id=test_case_id,
            session_id=session_id,
            claimed_user_id=claimed_user_id,
            actual_subject_type=subject_type,
            outcome_status=outcome_status,
            euclidean_distance=distance,
            threshold_applied=biometric_engine.threshold,
            detect_ms=detect_ms,
            embed_ms=embed_ms,
            db_ms=db_ms,
            total_latency_ms=total_ms,
        )
    )
    db.commit()


@app.route("/")
def serve_portal():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "ONLINE",
        "project": CapstoneConfig.PROJECT_CODE,
        "backbone": CapstoneConfig.MODEL_BACKBONE,
        "embedding_dim": CapstoneConfig.EMBEDDING_DIMENSION,
        "calibrated_threshold_tau": biometric_engine.threshold,
        "laplacian_min": CapstoneConfig.LAPLACIAN_SHARPNESS_MIN,
    }), 200


@app.route("/api/auth/login", methods=["POST"])
def auth_login():
    data = request.get_json(force=True)
    roll_number = data.get("roll_number", "").strip()
    password = data.get("password", "")

    db = SessionLocal()
    try:
        user = db.query(User).filter(User.roll_number == roll_number).first()
        if not user or not verify_password(password, user.password_hash):
            return jsonify({"status": "INVALID_CREDENTIALS", "message": "Invalid roll number or password."}), 401

        token = issue_jwt_token(user.user_id, user.roll_number, user.role)
        enrolled = db.query(StudentEmbedding).filter(StudentEmbedding.user_id == user.user_id).first() is not None

        return jsonify({
            "status": "AUTHENTICATED",
            "token": token,
            "user": {
                "user_id": user.user_id,
                "roll_number": user.roll_number,
                "full_name": user.full_name,
                "role": user.role,
                "cohort_group": user.cohort_group,
                "consent_signed": user.consent_signed,
                "is_enrolled": enrolled,
            },
        }), 200
    finally:
        db.close()


@app.route("/api/enrol", methods=["POST"])
@jwt_required(required_role="student")
def enrol_centroid():
    t0 = time.perf_counter()
    user = request.current_user
    if not user.consent_signed:
        return jsonify({"status": "CONSENT_REQUIRED", "message": "Signed consent required prior to enrolment."}), 403

    data = request.get_json(force=True)
    frames = data.get("frames", [])

    db = SessionLocal()
    try:
        centroid_list, mean_sharpness, verified_norm = biometric_engine.build_five_frame_centroid(frames)
        existing = db.query(StudentEmbedding).filter(StudentEmbedding.user_id == user.user_id).first()
        if existing:
            existing.centroid_vector = json.dumps(centroid_list)
            existing.mean_sharpness_score = mean_sharpness
            existing.l2_norm_verified = verified_norm
            existing.enrolled_at = utcnow()
        else:
            db.add(
                StudentEmbedding(
                    user_id=user.user_id,
                    centroid_vector=json.dumps(centroid_list),
                    frames_averaged=CapstoneConfig.ENROLMENT_FRAME_COUNT,
                    mean_sharpness_score=mean_sharpness,
                    l2_norm_verified=verified_norm,
                )
            )
        db.commit()

        total_ms = int(round((time.perf_counter() - t0) * 1000))
        record_telemetry(
            db, "TC-01", None, user.user_id, "genuine_enrolled", "ENROLLED", 0.0, 0, total_ms, 0, total_ms
        )
        return jsonify({
            "status": "ENROLLED",
            "user_id": user.user_id,
            "model_version": CapstoneConfig.MODEL_BACKBONE,
            "frames_averaged": CapstoneConfig.ENROLMENT_FRAME_COUNT,
            "embedding_dimension": CapstoneConfig.EMBEDDING_DIMENSION,
            "l2_norm": round(verified_norm, 6),
            "mean_sharpness_score": round(mean_sharpness, 2),
            "raw_images_retained": 0,
            "enrolment_latency_ms": total_ms,
        }), 201
    except ValueError as err:
        total_ms = int(round((time.perf_counter() - t0) * 1000))
        record_telemetry(
            db, "TC-01", None, user.user_id, "invalid_frame", "ENROLMENT_REJECTED", None, 0, 0, 0, total_ms
        )
        return jsonify({
            "status": "ENROLMENT_REJECTED",
            "reason": "QUALITY_GATE_FAILED",
            "details": str(err),
        }), 422
    finally:
        db.close()


@app.route("/api/sessions/start", methods=["POST"])
@jwt_required(required_role="instructor")
def start_lecture_session():
    data = request.get_json(force=True)
    course_code = data.get("course_code", "CS401").strip()
    classroom_id = data.get("classroom_id", "LAB-3").strip()
    duration_minutes = int(data.get("duration_minutes", 50))

    now = utcnow()
    end = now + timedelta(minutes=duration_minutes)

    db = SessionLocal()
    try:
        sess = ClassSession(
            instructor_id=request.current_user.user_id,
            course_code=course_code,
            classroom_id=classroom_id,
            start_time=now,
            end_time=end,
            is_active=True,
        )
        db.add(sess)
        db.commit()
        return jsonify({
            "status": "SESSION_ACTIVE",
            "session_id": sess.session_id,
            "course_code": sess.course_code,
            "classroom_id": sess.classroom_id,
            "start_time": sess.start_time.isoformat(),
            "end_time": sess.end_time.isoformat(),
        }), 201
    finally:
        db.close()


@app.route("/api/sessions/close", methods=["POST"])
@jwt_required(required_role="instructor")
def close_lecture_session():
    data = request.get_json(force=True)
    session_id = data.get("session_id", "").strip()

    db = SessionLocal()
    try:
        sess = db.query(ClassSession).filter(ClassSession.session_id == session_id).first()
        if not sess:
            return jsonify({"status": "NOT_FOUND", "message": "Session ID not found."}), 404
        sess.is_active = False
        db.commit()
        count = db.query(AttendanceRecord).filter(AttendanceRecord.session_id == session_id).count()
        return jsonify({
            "status": "SESSION_CLOSED",
            "session_id": sess.session_id,
            "closed_at": utcnow().isoformat(),
            "total_present_count": count,
        }), 200
    finally:
        db.close()


@app.route("/api/sessions/<session_id>/roster", methods=["GET"])
@jwt_required(required_role="instructor")
def get_session_roster(session_id: str):
    db = SessionLocal()
    try:
        rows = (
            db.query(AttendanceRecord, User)
            .join(User, AttendanceRecord.user_id == User.user_id)
            .filter(AttendanceRecord.session_id == session_id)
            .all()
        )
        roster = [
            {
                "record_id": rec.record_id,
                "roll_number": usr.roll_number,
                "full_name": usr.full_name,
                "euclidean_distance": round(rec.euclidean_distance, 4),
                "threshold_applied": rec.threshold_applied,
                "total_latency_ms": rec.total_latency_ms,
                "marked_at": rec.marked_at.isoformat(),
            }
            for rec, usr in rows
        ]
        return jsonify({"session_id": session_id, "present_count": len(roster), "roster": roster}), 200
    finally:
        db.close()


@app.route("/api/attendance/verify", methods=["POST"])
@jwt_required(required_role="student")
def verify_1to1_attendance():
    t0 = time.perf_counter()
    user = request.current_user
    data = request.get_json(force=True)
    session_id = data.get("session_id", "").strip()
    frame_b64 = data.get("frame", "")
    test_case_id = data.get("test_case_id", "TC-02")
    subject_type = data.get("subject_type", "genuine_enrolled")

    db = SessionLocal()
    bgr_frame = None
    try:
        # Gate 1: Instructor-controlled session window validation
        sess = db.query(ClassSession).filter(ClassSession.session_id == session_id).first()
        now = utcnow()
        if not sess or not sess.is_active or now > sess.end_time.replace(tzinfo=timezone.utc):
            total_ms = int(round((time.perf_counter() - t0) * 1000))
            record_telemetry(
                db, "TC-08", session_id, user.user_id, subject_type, "REJECTED_SESSION_CLOSED", None, 0, 0, 0, total_ms
            )
            return jsonify({
                "status": "REJECTED_SESSION_CLOSED",
                "session_id": session_id,
                "message": "Attendance window is closed or expired.",
            }), 403

        # Gate 2: Early duplicate check before running neural network inference
        existing = (
            db.query(AttendanceRecord)
            .filter(AttendanceRecord.user_id == user.user_id, AttendanceRecord.session_id == session_id)
            .first()
        )
        if existing:
            total_ms = int(round((time.perf_counter() - t0) * 1000))
            record_telemetry(
                db, "TC-05", session_id, user.user_id, subject_type, "REJECTED_DUPLICATE", None, 0, 0, 0, total_ms
            )
            return jsonify({
                "status": "REJECTED_DUPLICATE",
                "user_id": user.user_id,
                "session_id": session_id,
                "original_marked_at": existing.marked_at.isoformat(),
                "message": "Duplicate blocked: attendance is already recorded for this student in the active session.",
            }), 409

        # Gate 3: Three-stage frame quality validation
        try:
            bgr_frame = biometric_engine.decode_base64_to_bgr(frame_b64)
            aligned_160, _, detect_ms = biometric_engine.run_three_stage_quality_gate(bgr_frame)
        except ValueError as q_err:
            total_ms = int(round((time.perf_counter() - t0) * 1000))
            record_telemetry(
                db, "TC-08", session_id, user.user_id, "invalid_frame", "REJECTED_INVALID_FRAME", None, 0, 0, 0, total_ms
            )
            return jsonify({
                "status": "REJECTED_INVALID_FRAME",
                "reason": str(q_err),
                "message": "Exactly one sharp frontal face must be visible in the webcam frame.",
            }), 422

        # Gate 4: 128-D FaceNet forward pass
        probe_vec, embed_ms = biometric_engine.extract_unit_embedding_128d(aligned_160)

        # Gate 5: Strict O(1) 1:1 lookup bound exclusively to logged-in user_id
        t_db0 = time.perf_counter()
        enrolled_template = db.query(StudentEmbedding).filter(StudentEmbedding.user_id == user.user_id).first()
        if not enrolled_template:
            db_ms = int(round((time.perf_counter() - t_db0) * 1000))
            total_ms = int(round((time.perf_counter() - t0) * 1000))
            record_telemetry(
                db,
                "TC-07",
                session_id,
                user.user_id,
                "unregistered_stranger",
                "REJECTED_NOT_ENROLLED",
                None,
                detect_ms,
                embed_ms,
                db_ms,
                total_ms,
            )
            return jsonify({
                "status": "REJECTED_NOT_ENROLLED",
                "message": "Authenticated account has no enrolled biometric centroid.",
            }), 401

        centroid_vec = enrolled_template.to_numpy()
        dist = biometric_engine.compute_euclidean_distance(probe_vec, centroid_vec)
        tau = biometric_engine.threshold

        # Gate 6: Calibrated threshold comparison
        if dist > tau:
            db_ms = int(round((time.perf_counter() - t_db0) * 1000))
            total_ms = int(round((time.perf_counter() - t0) * 1000))
            record_telemetry(
                db,
                "TC-07",
                session_id,
                user.user_id,
                subject_type,
                "REJECTED_THRESHOLD",
                dist,
                detect_ms,
                embed_ms,
                db_ms,
                total_ms,
            )
            return jsonify({
                "status": "REJECTED_THRESHOLD",
                "user_id": user.user_id,
                "session_id": session_id,
                "verification": {
                    "mode": "1:1_IDENTITY_BOUND",
                    "euclidean_distance": round(dist, 4),
                    "threshold_applied": tau,
                },
                "telemetry_ms": {
                    "detect_ms": detect_ms,
                    "embed_ms": embed_ms,
                    "db_ms": db_ms,
                    "total_latency_ms": total_ms,
                },
                "message": "Verification failed: live face does not match the logged-in student account.",
            }), 401

        # Gate 7: Atomic SQL commit guarded by UNIQUE(user_id, session_id)
        try:
            db_ms = int(round((time.perf_counter() - t_db0) * 1000))
            total_ms = int(round((time.perf_counter() - t0) * 1000))
            rec = AttendanceRecord(
                user_id=user.user_id,
                session_id=session_id,
                euclidean_distance=dist,
                threshold_applied=tau,
                detect_ms=detect_ms,
                embed_ms=embed_ms,
                db_ms=db_ms,
                total_latency_ms=total_ms,
            )
            db.add(rec)
            db.commit()

            record_telemetry(
                db,
                test_case_id,
                session_id,
                user.user_id,
                subject_type,
                "ACCEPTED",
                dist,
                detect_ms,
                embed_ms,
                db_ms,
                total_ms,
            )
            return jsonify({
                "status": "ACCEPTED",
                "record_id": rec.record_id,
                "user_id": user.user_id,
                "session_id": session_id,
                "verification": {
                    "mode": "1:1_IDENTITY_BOUND",
                    "euclidean_distance": round(dist, 4),
                    "threshold_applied": tau,
                },
                "telemetry_ms": {
                    "detect_ms": detect_ms,
                    "embed_ms": embed_ms,
                    "db_ms": db_ms,
                    "total_latency_ms": total_ms,
                },
                "marked_at": rec.marked_at.isoformat(),
            }), 200
        except IntegrityError:
            db.rollback()
            total_ms = int(round((time.perf_counter() - t0) * 1000))
            record_telemetry(
                db,
                "TC-06",
                session_id,
                user.user_id,
                subject_type,
                "REJECTED_DUPLICATE",
                dist,
                detect_ms,
                embed_ms,
                0,
                total_ms,
            )
            return jsonify({
                "status": "REJECTED_DUPLICATE",
                "user_id": user.user_id,
                "session_id": session_id,
                "message": "Concurrent duplicate blocked by database composite unique lock.",
            }), 409
    finally:
        if bgr_frame is not None:
            bgr_frame.fill(0)
            del bgr_frame
        db.close()


@app.route("/api/admin/telemetry", methods=["GET"])
def get_telemetry_summary():
    db = SessionLocal()
    try:
        logs = db.query(EvaluationLog).order_by(EvaluationLog.logged_at.desc()).limit(100).all()
        return jsonify({
            "total_logged_events": db.query(EvaluationLog).count(),
            "recent_logs": [
                {
                    "log_id": l.log_id,
                    "test_case_id": l.test_case_id,
                    "subject_type": l.actual_subject_type,
                    "outcome_status": l.outcome_status,
                    "euclidean_distance": round(l.euclidean_distance, 4) if l.euclidean_distance is not None else None,
                    "threshold_applied": l.threshold_applied,
                    "total_latency_ms": l.total_latency_ms,
                    "logged_at": l.logged_at.isoformat(),
                }
                for l in logs
            ],
        }), 200
    finally:
        db.close()


@app.route("/api/admin/purge-biometrics", methods=["POST"])
@jwt_required(required_role="instructor")
def trigger_biometric_purge():
    result = execute_post_viva_biometric_purge()
    return jsonify(result), 200


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)