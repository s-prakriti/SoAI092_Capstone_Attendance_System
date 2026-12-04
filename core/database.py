import json
import uuid
from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    event,
)
from sqlalchemy.orm import declarative_base, relationship, scoped_session, sessionmaker
from config.settings import CapstoneConfig
from core.security import hash_password

engine = create_engine(
    CapstoneConfig.DATABASE_URI,
    connect_args={"check_same_thread": False, "timeout": 15},
    echo=False,
)


@event.listens_for(engine, "connect")
def set_sqlite_pragmas(dbapi_connection, connection_record):
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON;")
    cursor.execute("PRAGMA journal_mode=WAL;")
    cursor.close()


SessionLocal = scoped_session(sessionmaker(autocommit=False, autoflush=False, bind=engine))
Base = declarative_base()


def utcnow():
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    user_id = Column(String(36), primary_key=True, default=lambda: f"u-{uuid.uuid4().hex[:12]}")
    roll_number = Column(String(32), unique=True, nullable=False, index=True)
    full_name = Column(String(120), nullable=False)
    role = Column(String(16), nullable=False)
    cohort_group = Column(String(24), nullable=False, default="GROUP_A_ENROLLED")
    password_hash = Column(String(255), nullable=False)
    consent_signed = Column(Boolean, nullable=False, default=False)
    consent_timestamp = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)

    __table_args__ = (
        CheckConstraint("role IN ('student', 'instructor', 'admin')", name="chk_users_role"),
        CheckConstraint(
            "cohort_group IN ('INSTRUCTOR', 'GROUP_A_ENROLLED', 'GROUP_B_UNKNOWN')",
            name="chk_users_cohort",
        ),
    )

    embedding = relationship(
        "StudentEmbedding", back_populates="user", uselist=False, cascade="all, delete-orphan"
    )


class StudentEmbedding(Base):
    __tablename__ = "student_embeddings"

    embedding_id = Column(String(36), primary_key=True, default=lambda: f"emb-{uuid.uuid4().hex[:12]}")
    user_id = Column(
        String(36), ForeignKey("users.user_id", ondelete="CASCADE"), unique=True, nullable=False, index=True
    )
    centroid_vector = Column(Text, nullable=False)
    frames_averaged = Column(Integer, nullable=False, default=5)
    mean_sharpness_score = Column(Float, nullable=False)
    l2_norm_verified = Column(Float, nullable=False, default=1.0)
    model_version = Column(String(64), nullable=False, default=CapstoneConfig.MODEL_BACKBONE)
    enrolled_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)

    __table_args__ = (CheckConstraint("frames_averaged = 5", name="chk_enrolment_5_frames"),)

    user = relationship("User", back_populates="embedding")

    def to_numpy(self):
        import numpy as np
        return np.array(json.loads(self.centroid_vector), dtype=np.float64)


class ClassSession(Base):
    __tablename__ = "class_sessions"

    session_id = Column(String(36), primary_key=True, default=lambda: f"sess-{uuid.uuid4().hex[:12]}")
    instructor_id = Column(String(36), ForeignKey("users.user_id"), nullable=False)
    course_code = Column(String(32), nullable=False)
    classroom_id = Column(String(32), nullable=False)
    start_time = Column(DateTime(timezone=True), nullable=False, default=utcnow)
    end_time = Column(DateTime(timezone=True), nullable=False)
    is_active = Column(Boolean, nullable=False, default=True)


class AttendanceRecord(Base):
    __tablename__ = "attendance_records"

    record_id = Column(String(36), primary_key=True, default=lambda: f"rec-{uuid.uuid4().hex[:12]}")
    user_id = Column(String(36), ForeignKey("users.user_id"), nullable=False)
    session_id = Column(String(36), ForeignKey("class_sessions.session_id"), nullable=False, index=True)
    euclidean_distance = Column(Float, nullable=False)
    threshold_applied = Column(Float, nullable=False)
    detect_ms = Column(Integer, nullable=False)
    embed_ms = Column(Integer, nullable=False)
    db_ms = Column(Integer, nullable=False)
    total_latency_ms = Column(Integer, nullable=False)
    marked_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)

    __table_args__ = (UniqueConstraint("user_id", "session_id", name="uq_student_session"),)


class EvaluationLog(Base):
    __tablename__ = "evaluation_logs"

    log_id = Column(String(36), primary_key=True, default=lambda: f"log-{uuid.uuid4().hex[:12]}")
    test_case_id = Column(String(16), nullable=False, index=True)
    session_id = Column(String(36), nullable=True)
    claimed_user_id = Column(String(36), nullable=True)
    actual_subject_type = Column(String(32), nullable=False)
    outcome_status = Column(String(32), nullable=False)
    euclidean_distance = Column(Float, nullable=True)
    threshold_applied = Column(Float, nullable=False)
    detect_ms = Column(Integer, nullable=False, default=0)
    embed_ms = Column(Integer, nullable=False, default=0)
    db_ms = Column(Integer, nullable=False, default=0)
    total_latency_ms = Column(Integer, nullable=False)
    logged_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


def initialize_database():
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        if db.query(User).count() == 0:
            seed_users = [
                User(
                    user_id="inst-cs401-01",
                    roll_number="FAC_CS01",
                    full_name="Dr. Faculty Supervisor",
                    role="instructor",
                    cohort_group="INSTRUCTOR",
                    password_hash=hash_password("Instructor@2026"),
                    consent_signed=True,
                    consent_timestamp=utcnow(),
                ),
                User(
                    user_id="u-stu-001",
                    roll_number="21SCSE101001",
                    full_name="Student Participant 01 (Enrolled)",
                    role="student",
                    cohort_group="GROUP_A_ENROLLED",
                    password_hash=hash_password("Student@2026"),
                    consent_signed=True,
                    consent_timestamp=utcnow(),
                ),
                User(
                    user_id="u-stu-002",
                    roll_number="21SCSE101002",
                    full_name="Student Participant 02 (Enrolled)",
                    role="student",
                    cohort_group="GROUP_A_ENROLLED",
                    password_hash=hash_password("Student@2026"),
                    consent_signed=True,
                    consent_timestamp=utcnow(),
                ),
                User(
                    user_id="u-stu-003",
                    roll_number="21SCSE101003",
                    full_name="Student Participant 03 (Enrolled)",
                    role="student",
                    cohort_group="GROUP_A_ENROLLED",
                    password_hash=hash_password("Student@2026"),
                    consent_signed=True,
                    consent_timestamp=utcnow(),
                ),
                User(
                    user_id="u-unk-001",
                    roll_number="21SCSE999001",
                    full_name="Volunteer Subject 01 (Unregistered Unknown)",
                    role="student",
                    cohort_group="GROUP_B_UNKNOWN",
                    password_hash=hash_password("Unknown@2026"),
                    consent_signed=True,
                    consent_timestamp=utcnow(),
                ),
            ]
            db.add_all(seed_users)
            db.commit()
    finally:
        db.close()


def execute_post_viva_biometric_purge():
    """
    Executes scheduled Phase 3 privacy decommissioning: permanently deletes all
    biometric centroid embeddings, attendance logs, and evaluation records.
    """
    db = SessionLocal()
    try:
        emb_deleted = db.query(StudentEmbedding).delete()
        att_deleted = db.query(AttendanceRecord).delete()
        log_deleted = db.query(EvaluationLog).delete()
        db.commit()
        return {
            "status": "PURGE_COMPLETE",
            "student_embeddings_deleted": emb_deleted,
            "attendance_records_deleted": att_deleted,
            "evaluation_logs_deleted": log_deleted,
        }
    finally:
        db.close()