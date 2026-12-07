import base64
import io
import os
from functools import wraps
from urllib.parse import quote

import pyotp
from flask import jsonify, redirect, request, session, url_for
from werkzeug.security import check_password_hash

from agents_store import get_agent_by_username, verify_agent_credentials


def get_auth_user() -> str:
    return os.getenv("DPI_AUTH_USER", "admin_seguridad").strip()


def _is_valid_totp_secret(secret: str) -> bool:
    if not secret:
        return False
    try:
        pyotp.TOTP(secret)
        return True
    except Exception:
        return False


def get_totp_secret(custom_secret: str = "") -> str:
    candidate = (custom_secret or "").strip().upper()
    if _is_valid_totp_secret(candidate):
        return candidate

    env_secret = os.getenv("DPI_TOTP_SECRET", "").strip().upper()
    if _is_valid_totp_secret(env_secret):
        return env_secret

    generated = pyotp.random_base32(length=32)
    os.environ["DPI_TOTP_SECRET"] = generated
    return generated


def get_active_totp_secret() -> str:
    sess_secret = str(session.get("agent_totp_secret") or "").strip().upper()
    if _is_valid_totp_secret(sess_secret):
        return sess_secret

    user = str(session.get("auth_user") or "").strip()
    if user:
        agent = get_agent_by_username(user)
        if agent and _is_valid_totp_secret(str(agent.get("totp_secret") or "")):
            secret = str(agent["totp_secret"]).strip().upper()
            session["agent_totp_secret"] = secret
            return secret

    return get_totp_secret()


def get_totp_issuer() -> str:
    return os.getenv("DPI_2FA_ISSUER", "OjoDeDios-DPI").strip()


def verify_password(plain_password: str, username: str = "") -> bool:
    if username:
        agent = verify_agent_credentials(username, plain_password or "")
        if agent is not None:
            return True
        # Si el usuario ya existe en agents_store pero falló contraseña o está suspendido, no permitir fallback .env
        if get_agent_by_username(username) is not None:
            return False

    pw_hash = os.getenv("DPI_AUTH_PASSWORD_HASH", "").strip()
    if pw_hash:
        return check_password_hash(pw_hash, plain_password or "")
    plain_env = os.getenv("DPI_AUTH_PASSWORD_PLAIN", "")
    return bool(plain_env) and (plain_password == plain_env)


def verify_totp_code(code: str, secret: str = "") -> bool:
    clean_code = "".join(ch for ch in (code or "") if ch.isdigit())
    if len(clean_code) != 6:
        return False
    totp_secret = get_totp_secret(secret) if secret else get_active_totp_secret()
    totp = pyotp.TOTP(totp_secret)
    return bool(totp.verify(clean_code, valid_window=2))


def get_totp_uri(username: str = "", secret: str = "") -> str:
    user = (username or session.get("auth_user") or get_auth_user()).strip()
    issuer = get_totp_issuer()
    totp_secret = get_totp_secret(secret) if secret else get_active_totp_secret()
    return pyotp.TOTP(totp_secret).provisioning_uri(name=user, issuer_name=issuer)


def get_qr_data_url(username: str = "", secret: str = "") -> str:
    uri = get_totp_uri(username=username, secret=secret)
    try:
        import qrcode

        img = qrcode.make(uri)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    except Exception:
        return ""


def get_manual_setup_link(username: str = "", secret: str = "") -> str:
    user = (username or session.get("auth_user") or get_auth_user()).strip()
    totp_secret = get_totp_secret(secret) if secret else get_active_totp_secret()
    issuer = get_totp_issuer()
    return f"otpauth://totp/{quote(issuer)}:{quote(user)}?secret={quote(totp_secret)}&issuer={quote(issuer)}"


def auth_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if session.get("auth_user") and session.get("totp_verified"):
            return fn(*args, **kwargs)

        if request.path.startswith("/api/"):
            return jsonify({
                "success": False,
                "error": "Sesión no autenticada o 2FA pendiente.",
                "redirect": url_for("login"),
            }), 401

        if session.get("auth_user") and not session.get("totp_verified"):
            return redirect(url_for("verify_2fa"))

        return redirect(url_for("login"))

    return wrapper