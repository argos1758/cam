import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"


def _load_env_file(env_path: Path) -> None:
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path=env_path, override=False)
        return
    except ImportError:
        pass

    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


_load_env_file(ENV_FILE)

WEBHOOK_URL = os.getenv("DPI_WEBHOOK_URL", "").strip()
API_KEY = os.getenv("DPI_API_KEY", "").strip()
SHEET_NAME = os.getenv("DPI_SHEET_NAME", "REGISTRO_DPI").strip()


@dataclass
class SheetsConfig:
    webhook_url: str
    api_key: str
    sheet_name: str
    timeout_seconds: int = 20

    def is_configured(self) -> bool:
        return bool(
            self.webhook_url
            and self.webhook_url.startswith("https://script.google.com/macros/s/")
            and self.webhook_url.endswith("/exec")
            and "REEMPLAZA_CON_TU_DEPLOYMENT_ID" not in self.webhook_url
        )


def load_sheets_config() -> SheetsConfig:
    raw_timeout = os.getenv("DPI_SHEETS_TIMEOUT", "20").strip()
    try:
        timeout = max(5, int(raw_timeout))
    except ValueError:
        timeout = 20

    return SheetsConfig(
        webhook_url=WEBHOOK_URL,
        api_key=API_KEY,
        sheet_name=SHEET_NAME or "REGISTRO_DPI",
        timeout_seconds=timeout,
    )