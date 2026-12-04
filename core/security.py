import base64
import hashlib
import hmac
import json
import time
from werkzeug.security import check_password_hash, generate_password_hash
from config.settings import CapstoneConfig


def hash_password(plain_password: str) -> str:
    return generate_password_hash(plain_password, method="pbkdf2:sha512:260000", salt_length=16)


def verify_password(plain_password: str, stored_hash: str) -> bool:
    return check_password_hash(stored_hash, plain_password)


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data_str: str) -> bytes:
    padding = "=" * ((4 - len(data_str) % 4) % 4)
    return base64.urlsafe_b64decode(data_str + padding)


def issue_jwt_token(user_id: str, roll_number: str, role: str) -> str:
    header = {"alg": "HS256", "typ": "JWT"}
    now = int(time.time())
    payload = {
        "sub": user_id,
        "roll": roll_number,
        "role": role,
        "iat": now,
        "exp": now + CapstoneConfig.TOKEN_EXPIRY_SECONDS,
        "iss": CapstoneConfig.PROJECT_CODE,
    }
    header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    sig = hmac.new(
        CapstoneConfig.SECRET_SIGNING_KEY.encode("utf-8"), signing_input, hashlib.sha256
    ).digest()
    return f"{header_b64}.{payload_b64}.{_b64url_encode(sig)}"


def decode_and_verify_jwt(token: str) -> dict:
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("MALFORMED_TOKEN")

    header_b64, payload_b64, sig_b64 = parts
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(
        CapstoneConfig.SECRET_SIGNING_KEY.encode("utf-8"), signing_input, hashlib.sha256
    ).digest()

    if not hmac.compare_digest(_b64url_encode(expected_sig), sig_b64):
        raise ValueError("INVALID_TOKEN_SIGNATURE")

    payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    if int(time.time()) > payload.get("exp", 0):
        raise ValueError("TOKEN_EXPIRED")

    return payload