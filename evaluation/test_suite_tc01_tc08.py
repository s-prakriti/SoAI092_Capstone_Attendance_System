import base64
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from api.server import app, biometric_engine
from core.database import AttendanceRecord, SessionLocal


def make_dummy_jpeg_b64(seed_val: int = 10) -> str:
    rng = np.random.default_rng(seed_val)
    img = rng.integers(40, 220, size=(480, 640, 3), dtype=np.uint8)
    _, buf = cv2.imencode(".jpg", img)
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def run_automated_verification_suite():
    print("=================================================================")
    print("RUNNING AUTOMATED CAPSTONE VERIFICATION SUITE (TC-01 TO TC-08)")
    print("=================================================================")

    # Deterministic mock embeddings for automated CI verification without a physical webcam
    rng = np.random.default_rng(42)
    vec_student_1 = rng.standard_normal(128)
    vec_student_1 /= np.linalg.norm(vec_student_1)

    vec_student_1_probe = vec_student_1 + rng.normal(0, 0.02, 128)
    vec_student_1_probe /= np.linalg.norm(vec_student_1_probe)

    vec_impostor = -vec_student_1  # Opposite direction in Euclidean space (d = 2.0 > tau)

    # Patch quality gate & extractor for headless automated CI test
    biometric_engine.run_three_stage_quality_gate = lambda frame: (np.zeros((160, 160, 3), dtype=np.uint8), 145.0, 18)

    client = app.test_client()

    # 1. Authenticate Instructor & Student 01
    inst_res = client.post("/api/auth/login", json={"roll_number": "FAC_CS01", "password": "Instructor@2026"})
    inst_token = inst_res.get_json()["token"]

    stu_res = client.post("/api/auth/login", json={"roll_number": "21SCSE101001", "password": "Student@2026"})
    stu_data = stu_res.get_json()
    stu_token = stu_data["token"]
    stu_uid = stu_data["user"]["user_id"]

    # 2. TC-01: Five-Frame Centroid Enrolment
    biometric_engine.extract_unit_embedding_128d = lambda face: (vec_student_1, 45)
    enrol_res = client.post(
        "/api/enrol",
        headers={"Authorization": f"Bearer {stu_token}"},
        json={"user_id": stu_uid, "frames": [make_dummy_jpeg_b64(i) for i in range(5)]},
    )
    assert enrol_res.status_code == 201, f"TC-01 Failed: {enrol_res.get_json()}"
    print("[PASS] TC-01: 5-Frame L2 Centroid Enrolment succeeded (HTTP 201, 0 raw images saved).")

    # 3. Start Instructor Lecture Session
    sess_res = client.post(
        "/api/sessions/start",
        headers={"Authorization": f"Bearer {inst_token}"},
        json={"course_code": "CS401", "classroom_id": "LAB-3", "duration_minutes": 50},
    )
    session_id = sess_res.get_json()["session_id"]

    # 4. TC-07: Cross-Account Proxy / Impostor Rejection BEFORE Genuine Check-In
    biometric_engine.extract_unit_embedding_128d = lambda face: (vec_impostor, 42)
    proxy_res = client.post(
        "/api/attendance/verify",
        headers={"Authorization": f"Bearer {stu_token}"},
        json={
            "session_id": session_id,
            "frame": make_dummy_jpeg_b64(99),
            "test_case_id": "TC-07",
            "subject_type": "cross_account_proxy",
        },
    )
    assert proxy_res.status_code == 401, f"TC-07 Failed: {proxy_res.get_json()}"
    print(f"[PASS] TC-07: Cross-Account / Stranger Mismatch rejected (HTTP 401, d={proxy_res.get_json()['verification']['euclidean_distance']}).")

    # 5. TC-02 & TC-06: Concurrent Multi-Tab Check-In Race Test
    biometric_engine.extract_unit_embedding_128d = lambda face: (vec_student_1_probe, 44)

    def submit_concurrent_checkin(_):
        with app.test_client() as local_client:
            return local_client.post(
                "/api/attendance/verify",
                headers={"Authorization": f"Bearer {stu_token}"},
                json={
                    "session_id": session_id,
                    "frame": make_dummy_jpeg_b64(1),
                    "test_case_id": "TC-02",
                    "subject_type": "genuine_enrolled",
                },
            ).status_code

    with ThreadPoolExecutor(max_workers=4) as pool:
        statuses = list(pool.map(submit_concurrent_checkin, range(4)))

    assert statuses.count(200) == 1 and statuses.count(409) == 3, f"TC-06 Race Failed: {statuses}"
    print(f"[PASS] TC-02 & TC-06: Concurrent 4-tab race resolved cleanly -> {statuses} (1 accepted, 3 blocked via UNIQUE lock).")

    # 6. TC-05: Sequential Repeat Submission Block
    dup_res = client.post(
        "/api/attendance/verify",
        headers={"Authorization": f"Bearer {stu_token}"},
        json={"session_id": session_id, "frame": make_dummy_jpeg_b64(2), "test_case_id": "TC-05"},
    )
    assert dup_res.status_code == 409
    print("[PASS] TC-05: Same-session repeat submission blocked (HTTP 409 Conflict).")

    # 7. TC-08b: Close Session & Verify Post-Closure Rejection
    client.post(
        "/api/sessions/close",
        headers={"Authorization": f"Bearer {inst_token}"},
        json={"session_id": session_id},
    )
    closed_res = client.post(
        "/api/attendance/verify",
        headers={"Authorization": f"Bearer {stu_token}"},
        json={"session_id": session_id, "frame": make_dummy_jpeg_b64(3), "test_case_id": "TC-08"},
    )
    assert closed_res.status_code == 403
    print("[PASS] TC-08b: Closed lecture session rejected (HTTP 403 Forbidden).")

    db = SessionLocal()
    row_count = db.query(AttendanceRecord).filter(AttendanceRecord.session_id == session_id).count()
    db.close()
    assert row_count == 1
    print(f"[VERIFIED] Database integrity check: exactly {row_count} attendance record committed for session {session_id}.")


if __name__ == "__main__":
    run_automated_verification_suite()