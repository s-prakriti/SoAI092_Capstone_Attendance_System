import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


class CapstoneConfig:
    PROJECT_CODE = os.getenv("PROJECT_CODE", "SoAI-092")
    INSTITUTION_NAME = os.getenv("INSTITUTION_NAME", "Galgotias University")
    SECRET_SIGNING_KEY = os.getenv("SECRET_SIGNING_KEY", "fallback-dev-secret-key-change-me")
    DATABASE_URI = os.getenv("DATABASE_URI", f"sqlite:///{BASE_DIR / 'soai092_attendance.db'}")

    # Deterministic Reproducibility Seed
    RANDOM_SEED = int(os.getenv("RANDOM_SEED", 42))

    # Biometric & Image Quality Parameters
    EMBEDDING_DIMENSION = 128
    MODEL_BACKBONE = "InceptionResnetV1-VGGFace2-128D"
    ENROLMENT_FRAME_COUNT = int(os.getenv("ENROLMENT_FRAME_COUNT", 5))
    MIN_FACE_WIDTH_PX = 112
    MIN_FACE_HEIGHT_PX = 112
    ALIGNED_INPUT_SIZE = (160, 160)
    LAPLACIAN_SHARPNESS_MIN = float(os.getenv("LAPLACIAN_SHARPNESS_MIN", 80.0))

    # Threshold Calibration & Latency Targets
    CALIBRATED_THRESHOLD_TAU = float(os.getenv("CALIBRATED_THRESHOLD_TAU", 0.50))
    THRESHOLD_SWEEP_GRID = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
    TARGET_LATENCY_MIN_MS = 2000
    TARGET_LATENCY_MAX_MS = 4000

    # Security & Governance
    TOKEN_EXPIRY_SECONDS = 7200  # 2 hours per lecture block
    BIOMETRIC_PURGE_DEADLINE = os.getenv("BIOMETRIC_PURGE_DEADLINE", "2026-12-31")
    OUTPUT_DIR = BASE_DIR / "outputs"