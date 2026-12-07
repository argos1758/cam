import json
import os
import threading
import uuid
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Any, Dict, List, Optional

import pyotp
from flask import jsonify, redirect, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
AGENTS_FILE = DATA_DIR / "agents.json"
AUDIT_FILE = DATA_DIR / "agent_audit.log"

VALID_ROLES = {"ADMIN", "AGENTE", "AUDITOR"}
VALID_STATUSES = {"ACTIVO", "SUSPENDIDO"}

ROLE_PERMISSIONS: Dict[str, set] = {
    "ADMIN": {"read_dpi", "write_dpi", "manage_agents", "view_agents", "view_audit"},
    "AGENTE": {"read_dpi", "write_dpi", "view_own_profile"},
    "AUDITOR": {"view_agents", "view_audit"},
}

_LOCK = threading.Lock()


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def ensure_storage() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not AGENTS_FILE.exists():
        seed_user = os.getenv("DPI_AUTH_USER", "admin_seguridad").strip() or "admin_seguridad"
        seed_pass = os.getenv("DPI_AUTH_PASSWORD_PLAIN", "").strip() or "OjoDeDios2026!"
        seed_secret = os.getenv("DPI_TOTP_SECRET", "").strip().upper()
        if len(seed_secret) < 16:
            seed_secret = pyotp.random_base32(length=32)

        initial_data = {
            "agents": [
                {
                    "agent_id": "AGT-0001",
                    "username": seed_user,
                    "nombre_completo": "Administrador General Ojo de Dios",
                    "puesto_turno": "CENTRO_CONTROL_TURNO_1",
                    "rol": "ADMIN",
                    "estado": "ACTIVO",
                    "password_hash": generate_password_hash(seed_pass),
                    "totp_secret": seed_secret,
                    "totp_enabled": True,
                    "created_at": _now_iso(),
                    "last_login": None,
                }
            ]
        }
        _write_json(initial_data)


def _read_json() -> Dict[str, Any]:
    ensure_storage()
    with _LOCK:
        try:
            raw = AGENTS_FILE.read_text(encoding="utf-8")
            data = json.loads(raw)
            if isinstance(data, dict) and isinstance(data.get("agents"), list):
                return data
        except Exception:
            pass
        return {"agents": []}


def _write_json(data: Dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = AGENTS_FILE.with_suffix(".tmp")
    with _LOCK:
        tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, AGENTS_FILE)


def list_agents(public_only: bool = True) -> List[Dict[str, Any]]:
    data = _read_json()
    items: List[Dict[str, Any]] = []
    for ag in data["agents"]:
        copy_ag = dict(ag)
        if public_only:
            copy_ag.pop("password_hash", None)
            copy_ag.pop("totp_secret", None)
        items.append(copy_ag)
    return items


def get_agent_by_username(username: str) -> Optional[Dict[str, Any]]:
    target = (username or "").strip().lower()
    if not target:
        return None
    for ag in _read_json()["agents"]:
        if str(ag.get("username", "")).strip().lower() == target:
            return dict(ag)
    return None


def get_agent_by_id(agent_id: str) -> Optional[Dict[str, Any]]:
    target = (agent_id or "").strip().upper()
    if not target:
        return None
    for ag in _read_json()["agents"]:
        if str(ag.get("agent_id", "")).strip().upper() == target:
            return dict(ag)
    return None


def verify_agent_credentials(username: str, password: str) -> Optional[Dict[str, Any]]:
    ag = get_agent_by_username(username)
    if not ag:
        return None
    if str(ag.get("estado", "ACTIVO")).upper() != "ACTIVO":
        return None
    pw_hash = str(ag.get("password_hash", ""))
    if not pw_hash or not check_password_hash(pw_hash, password or ""):
        return None
    return ag


def create_or_update_agent(payload: Dict[str, Any]) -> Dict[str, Any]:
    data = _read_json()
    agents: List[Dict[str, Any]] = data["agents"]

    agent_id = str(payload.get("agent_id") or "").strip().upper()
    username = str(payload.get("username") or "").strip()
    nombre_completo = str(payload.get("nombre_completo") or username).strip()
    puesto_turno = str(payload.get("puesto_turno") or "PUESTO_GENERAL").strip()
    rol = str(payload.get("rol") or "AGENTE").strip().upper()
    estado = str(payload.get("estado") or "ACTIVO").strip().upper()
    password = str(payload.get("password") or "").strip()
    reset_totp = bool(payload.get("reset_totp", False))

    if rol not in VALID_ROLES:
        raise ValueError(f"Rol inválido. Usa uno de: {', '.join(sorted(VALID_ROLES))}")
    if estado not in VALID_STATUSES:
        raise ValueError(f"Estado inválido. Usa uno de: {', '.join(sorted(VALID_STATUSES))}")

    existing_idx: Optional[int] = None
    for idx, item in enumerate(agents):
        if agent_id and str(item.get("agent_id", "")).upper() == agent_id:
            existing_idx = idx
            break
        if username and str(item.get("username", "")).lower() == username.lower():
            existing_idx = idx
            break

    if existing_idx is not None:
        current = dict(agents[existing_idx])
        if nombre_completo:
            current["nombre_completo"] = nombre_completo
        if puesto_turno:
            current["puesto_turno"] = puesto_turno
        current["rol"] = rol
        current["estado"] = estado
        if password:
            current["password_hash"] = generate_password_hash(password)
        if reset_totp or not current.get("totp_secret"):
            current["totp_secret"] = pyotp.random_base32(length=32)
        current["updated_at"] = _now_iso()
        agents[existing_idx] = current
        _write_json({"agents": agents})
        out = dict(current)
        out.pop("password_hash", None)
        return out

    if not username:
        raise ValueError("El nombre de usuario es obligatorio para crear un agente.")
    if not password:
        raise ValueError("La contraseña inicial es obligatoria para crear un agente.")

    new_id = agent_id or f"AGT-{uuid.uuid4().hex[:4].upper()}"
    new_agent = {
        "agent_id": new_id,
        "username": username,
        "nombre_completo": nombre_completo or username,
        "puesto_turno": puesto_turno,
        "rol": rol,
        "estado": estado,
        "password_hash": generate_password_hash(password),
        "totp_secret": pyotp.random_base32(length=32),
        "totp_enabled": True,
        "created_at": _now_iso(),
        "last_login": None,
    }
    agents.append(new_agent)
    _write_json({"agents": agents})
    out = dict(new_agent)
    out.pop("password_hash", None)
    return out


def mark_agent_login(username: str) -> None:
    data = _read_json()
    target = (username or "").strip().lower()
    changed = False
    for ag in data["agents"]:
        if str(ag.get("username", "")).strip().lower() == target:
            ag["last_login"] = _now_iso()
            changed = True
            break
    if changed:
        _write_json(data)


def has_permission(rol: str, permission: str) -> bool:
    perms = ROLE_PERMISSIONS.get((rol or "").upper(), set())
    return permission in perms


def record_audit_event(actor: str, rol: str, action: str, detail: str = "") -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    line = f"{_now_iso()} | user={actor} | rol={rol} | action={action} | detail={detail}\n"
    with _LOCK:
        with AUDIT_FILE.open("a", encoding="utf-8") as f:
            f.write(line)


def read_recent_audit(limit: int = 40) -> List[str]:
    if not AUDIT_FILE.exists():
        return []
    with _LOCK:
        lines = AUDIT_FILE.read_text(encoding="utf-8").splitlines()
    return lines[-limit:][::-1]


def permission_required(permission: str):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if not session.get("auth_user") or not session.get("totp_verified"):
                if request.path.startswith("/api/"):
                    return jsonify({
                        "success": False,
                        "error": "Sesión no autenticada o 2FA pendiente.",
                        "redirect": url_for("login"),
                    }), 401
                return redirect(url_for("login"))

            rol = str(session.get("agent_rol") or "AGENTE").upper()
            if not has_permission(rol, permission):
                if request.path.startswith("/api/"):
                    return jsonify({
                        "success": False,
                        "error": f"Permiso denegado para el rol {rol} (requiere '{permission}').",
                    }), 403
                return redirect(url_for("index"))

            return fn(*args, **kwargs)

        return wrapper

    return decorator