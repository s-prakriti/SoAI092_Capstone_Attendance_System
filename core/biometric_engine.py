import base64
import random
import time
import cv2
import numpy as np
import torch
from config.settings import CapstoneConfig

random.seed(CapstoneConfig.RANDOM_SEED)
np.random.seed(CapstoneConfig.RANDOM_SEED)
torch.manual_seed(CapstoneConfig.RANDOM_SEED)


class BiometricVerificationEngine:
    def __init__(self, threshold: float = CapstoneConfig.CALIBRATED_THRESHOLD_TAU):
        self.device = torch.device("cpu")
        self.threshold = threshold

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_detector = cv2.CascadeClassifier(cascade_path)
        if self.face_detector.empty():
            raise RuntimeError("Failed to load OpenCV Haar frontal face cascade.")

        # Lazy import so offline unit tests can mock if needed
        from facenet_pytorch import InceptionResnetV1

        self.backbone = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)

        # Deterministic QR orthogonal projection (512-D -> 128-D) preserving Euclidean geometry
        rng = np.random.default_rng(CapstoneConfig.RANDOM_SEED)
        q_mat, _ = np.linalg.qr(rng.standard_normal((512, CapstoneConfig.EMBEDDING_DIMENSION)))
        self.proj_128 = torch.tensor(q_mat, dtype=torch.float32, device=self.device)

        self._warmup_inference_graph()

    def _warmup_inference_graph(self):
        dummy_batch = torch.zeros((1, 3, 160, 160), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            for _ in range(3):
                _ = self.backbone(dummy_batch)

    @staticmethod
    def decode_base64_to_bgr(b64_payload: str) -> np.ndarray:
        if not b64_payload or not isinstance(b64_payload, str):
            raise ValueError("EMPTY_IMAGE_PAYLOAD")
        if "," in b64_payload:
            b64_payload = b64_payload.split(",", 1)[1]
        try:
            raw_bytes = base64.b64decode(b64_payload)
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        except Exception as exc:
            raise ValueError(f"CORRUPT_BASE64_IMAGE:{exc}") from exc

        if frame is None or frame.size == 0:
            raise ValueError("UNDECODABLE_IMAGE_FRAME")
        return frame

    def run_three_stage_quality_gate(self, frame_bgr: np.ndarray):
        """
        Executes:
        1. Face count == 1 (rejects 0 faces or >=2 faces)
        2. Bounding box >= 112x112 pixels
        3. Grayscale Laplacian sharpness variance >= 80.0
        Returns: (aligned_160_rgb, sharpness_score, detect_ms)
        """
        t0 = time.perf_counter()
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        detections = self.face_detector.detectMultiScale(
            gray,
            scaleFactor=1.15,
            minNeighbors=5,
            minSize=(CapstoneConfig.MIN_FACE_WIDTH_PX, CapstoneConfig.MIN_FACE_HEIGHT_PX),
        )

        if len(detections) == 0:
            raise ValueError("NO_FACE_DETECTED")
        if len(detections) > 1:
            raise ValueError(f"MULTIPLE_FACES_DETECTED:{len(detections)}")

        x, y, w, h = detections[0]
        if w < CapstoneConfig.MIN_FACE_WIDTH_PX or h < CapstoneConfig.MIN_FACE_HEIGHT_PX:
            raise ValueError(f"FACE_RESOLUTION_TOO_LOW:{w}x{h}")

        gray_roi = gray[y : y + h, x : x + w]
        sharpness_score = float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())
        if sharpness_score < CapstoneConfig.LAPLACIAN_SHARPNESS_MIN:
            raise ValueError(
                f"BLURRY_FRAME:sharpness={sharpness_score:.2f}<{CapstoneConfig.LAPLACIAN_SHARPNESS_MIN}"
            )

        rgb_roi = cv2.cvtColor(frame_bgr[y : y + h, x : x + w], cv2.COLOR_BGR2RGB)
        aligned_160 = cv2.resize(
            rgb_roi, CapstoneConfig.ALIGNED_INPUT_SIZE, interpolation=cv2.INTER_LINEAR
        )
        detect_ms = int(round((time.perf_counter() - t0) * 1000))
        return aligned_160, sharpness_score, detect_ms

    def extract_unit_embedding_128d(self, aligned_160_rgb: np.ndarray):
        """
        Applies VGGFace2 standardization (x - 127.5)/128.0 and outputs L2-normalized 128-D vector.
        Returns: (np_vector_128, embed_ms)
        """
        t0 = time.perf_counter()
        tensor = (
            torch.tensor(aligned_160_rgb, dtype=torch.float32, device=self.device)
            .permute(2, 0, 1)
            .unsqueeze(0)
        )
        tensor = (tensor - 127.5) / 128.0

        with torch.no_grad():
            feat_512 = self.backbone(tensor)
            feat_128 = torch.matmul(feat_512, self.proj_128)
            feat_128 = torch.nn.functional.normalize(feat_128, p=2, dim=1)

        vec = feat_128.squeeze(0).cpu().numpy().astype(np.float64)
        embed_ms = int(round((time.perf_counter() - t0) * 1000))
        return vec, embed_ms

    def build_five_frame_centroid(self, base64_frames: list[str]):
        """
        Validates 5 sequential frontal frames, averages embeddings, L2-normalizes,
        and overwrites volatile frame arrays in RAM immediately.
        """
        required_n = CapstoneConfig.ENROLMENT_FRAME_COUNT
        if not isinstance(base64_frames, list) or len(base64_frames) != required_n:
            raise ValueError(f"EXACTLY_{required_n}_FRAMES_REQUIRED")

        frame_embeddings = []
        sharpness_values = []

        for idx, b64_item in enumerate(base64_frames, start=1):
            bgr = None
            try:
                bgr = self.decode_base64_to_bgr(b64_item)
                face_160, sharp, _ = self.run_three_stage_quality_gate(bgr)
                emb, _ = self.extract_unit_embedding_128d(face_160)
                frame_embeddings.append(emb)
                sharpness_values.append(sharp)
            except ValueError as err:
                raise ValueError(f"Frame {idx} rejected -> {err}") from err
            finally:
                # Zero out volatile image array in RAM (zero disk persistence)
                if bgr is not None:
                    bgr.fill(0)
                    del bgr

        mean_embedding = np.mean(np.vstack(frame_embeddings), axis=0)
        l2_norm = float(np.linalg.norm(mean_embedding))
        if l2_norm <= 1e-12:
            raise ValueError("DEGENERATE_ZERO_NORM_CENTROID")

        unit_centroid = mean_embedding / l2_norm
        verified_norm = float(np.linalg.norm(unit_centroid))
        return unit_centroid.tolist(), float(np.mean(sharpness_values)), verified_norm

    @staticmethod
    def compute_euclidean_distance(probe_vec: np.ndarray, stored_centroid: np.ndarray) -> float:
        return float(np.linalg.norm(probe_vec - stored_centroid))