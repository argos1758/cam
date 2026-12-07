import re
from typing import Dict, Tuple

import requests
from flask import session

from auth_2fa import get_auth_user
from sheets_config import API_KEY, load_sheets_config


def sanitize_text(value: str, max_len: int = 120) -> str:
    clean = re.sub(r"[\r\n\t<>\"';]", " ", str(value or "")).strip()
    return clean[:max_len]


def collect_browser_metadata(req) -> str:
    ip_addr = req.headers.get("X-Forwarded-For", "").split(",")[0].strip() or req.remote_addr or "N/A"
    user_agent = sanitize_text(req.headers.get("User-Agent", "N/A"), 180)
    return f"IP={ip_addr} | UA={user_agent}"


def get_session_agent_context() -> Dict[str, str]:
    user = sanitize_text(session.get("auth_user") or get_auth_user() or "N/A", 60)
    agent_id = sanitize_text(session.get("agent_id") or "AGT-ENV", 30)
    rol = sanitize_text(session.get("agent_rol") or "ADMIN", 20).upper()
    puesto = sanitize_text(session.get("agent_puesto") or "GENERAL", 80)
    nombre = sanitize_text(session.get("agent_nombre") or user, 100)
    return {
        "usuario": user,
        "agent_id": agent_id,
        "rol": rol,
        "puesto_turno": puesto,
        "nombre_completo": nombre,
    }


class GoogleSheetsClient:
    """Cliente descentralizado para enviar registros DPI a Google Apps Script."""

    def __init__(self, app_version: str = "v2.6.0"):
        self.app_version = app_version
        self.cfg = load_sheets_config()

    @property
    def sheet_name(self) -> str:
        return self.cfg.sheet_name or "REGISTRO_DPI"

    def send_dpi_record(self, payload: dict) -> Tuple[bool, str]:
        if not self.cfg.is_configured():
            return False, "URL de Google Apps Script no configurada correctamente en sheets_config.py"

        api_key = (self.cfg.api_key or API_KEY).strip()
        sheet_name = (self.cfg.sheet_name or "REGISTRO_DPI").strip()
        body = {
            "api_key": api_key,
            "key": api_key,
            "secret_key": api_key,
            "sheet_name": sheet_name,
            "app_version": self.app_version,
            **payload,
        }

        try:
            resp = requests.post(self.cfg.webhook_url.strip(), json=body, timeout=self.cfg.timeout_seconds)
            text_resp = resp.text.strip()
            if resp.ok:
                if text_resp.startswith("<!DOCTYPE") or text_resp.startswith("<html"):
                    return False, "Apps Script devolvió HTML"
                return True, text_resp[:160]
            return False, f"HTTP {resp.status_code}: {text_resp[:120]}"
        except Exception as e:
            return False, str(e)