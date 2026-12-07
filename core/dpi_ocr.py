import hashlib
import os
import re
import unicodedata
from typing import Dict, List, Optional, Tuple

import cv2
import easyocr
import numpy as np

MONTH_MAP = {
    "ENE": "ENE", "JAN": "ENE",
    "FEB": "FEB",
    "MAR": "MAR",
    "ABR": "ABR", "APR": "ABR",
    "MAY": "MAY",
    "JUN": "JUN",
    "JUL": "JUL",
    "AGO": "AGO", "AUG": "AGO",
    "SEP": "SEP",
    "OCT": "OCT",
    "NOV": "NOV",
    "DIC": "DIC", "DEC": "DIC",
}


def strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def yymmdd_to_dpi_date(yymmdd: str, is_expiry: bool = False) -> str:
    if not re.fullmatch(r"[0-9]{6}", yymmdd):
        return ""
    yy = int(yymmdd[0:2])
    mm = int(yymmdd[2:4])
    dd = int(yymmdd[4:6])
    if not (1 <= mm <= 12 and 1 <= dd <= 31):
        return ""

    months = ["ENE", "FEB", "MAR", "ABR", "MAY", "JUN", "JUL", "AGO", "SEP", "OCT", "NOV", "DIC"]
    if is_expiry:
        year = 2000 + yy if yy <= 75 else 1900 + yy
    else:
        year = 1900 + yy if yy >= 26 else 2000 + yy
    return f"{dd:02d}{months[mm - 1]}{year}"


def resize_max_width(bgr_img: Optional[np.ndarray], max_w: int = 1440) -> Optional[np.ndarray]:
    if bgr_img is None or bgr_img.size == 0:
        return None
    h, w = bgr_img.shape[:2]
    if w <= max_w:
        return bgr_img
    scale = max_w / float(w)
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(bgr_img, (max_w, new_h), interpolation=cv2.INTER_AREA)


class PurePythonDpiReader:
    """Lector de DPI optimizado en CPU usando EasyOCR + parseo MRZ."""

    NOISE_WORDS = {
        "REPUBLICA", "DE", "GUATEMALA", "CENTROAMERICA",
        "REGISTRO", "NACIONAL", "LAS", "PERSONAS",
        "DOCUMENTO", "PERSONAL", "IDENTIFICACION", "DPI",
        "EXTRANJERO", "DOMICILIADO", "CODIGO", "UNICO",
        "FIRMA", "HOLDER", "SIGNATURE", "GTM",
    }

    STOP_MARKERS = (
        "NOMBRE", "GIVEN", "APELLIDO", "SURNAME", "NACIONALIDAD", "NATIONALITY",
        "PAIS", "COUNTRY", "LUGAR DE NAC", "PLACE OF BIRTH", "SEXO", "GENDER",
        "FECHA", "DATE", "FIRMA", "SIGNATURE", "VECINDAD", "NEIGHBORHOOD",
        "DIRECCION", "ADDRESS", "ESTADO CIVIL", "MARITAL STATUS",
        "COMUNIDAD LINGUISTICA", "NOMBRE USUAL", "NUMERO DE SERIE",
        "SERIAL NUMBER", "IDGTM", "L:", "F:", "P:",
    )

    def __init__(self, gpu: bool = False):
        self.reader = easyocr.Reader(["es", "en"], gpu=gpu)

    def read_both_sides(self, front_img: np.ndarray, back_img: np.ndarray) -> Dict[str, str]:
        front_fast = resize_max_width(front_img, max_w=1360)
        back_fast = resize_max_width(back_img, max_w=1440)

        front_lines = self._extract_lines(front_fast)
        back_lines = self._extract_back_lines_fast(back_fast)

        front_text = "\n".join(front_lines)
        back_text = "\n".join(back_lines)
        combined = f"{front_text}\n{back_text}"

        mrz_info = self._parse_mrz(back_text)

        nombre, apellido = self._extract_names_from_front(front_lines)
        if not apellido and mrz_info["apellido"]:
            apellido = mrz_info["apellido"]
        if not nombre and mrz_info["nombre"]:
            nombre = mrz_info["nombre"]

        cui = self._extract_cui(combined, mrz_info["cui"])
        correlativo_frente = self._extract_correlativo_frente(front_lines, cui)
        version_dpi = self._extract_version_dpi(back_lines, back_text, combined, cui, mrz_info["version"])
        num_serie = self._extract_num_serie(back_lines, back_text, cui, version_dpi)
        fecha_nac, fecha_venc = self._extract_nac_y_venc(front_lines, back_lines, combined, mrz_info)
        sexo = self._extract_sexo(combined, mrz_info["sexo"])
        vecindad_lugar = self._extract_vecindad_lugar_nac(back_lines, back_text)

        return {
            "cui": cui,
            "num_serie": num_serie,
            "version_dpi": version_dpi,
            "correlativo_frente": correlativo_frente,
            "nombre": nombre,
            "apellido": apellido,
            "sexo": sexo,
            "fecha_nac": fecha_nac,
            "vecindad_lugar_nac": vecindad_lugar,
            "fecha_venc": fecha_venc,
        }

    def _ocr_single(self, bgr_img: Optional[np.ndarray], allowlist: Optional[str] = None) -> List[str]:
        if bgr_img is None or bgr_img.size == 0:
            return []
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        kwargs = {"detail": 0, "paragraph": False}
        if allowlist:
            kwargs["allowlist"] = allowlist
        res = self.reader.readtext(rgb, **kwargs)
        return [str(x).strip() for x in res if str(x).strip()]

    def _extract_lines(self, bgr_img: Optional[np.ndarray]) -> List[str]:
        if bgr_img is None:
            return []
        lines: List[str] = []
        for s in self._ocr_single(bgr_img):
            if s not in lines:
                lines.append(s)
        return lines

    def _extract_back_lines_fast(self, back_img: Optional[np.ndarray]) -> List[str]:
        if back_img is None:
            return []
        lines: List[str] = []

        def _add(items: List[str]):
            for s in items:
                if s not in lines:
                    lines.append(s)

        _add(self._ocr_single(back_img))
        h, w = back_img.shape[:2]
        mrz_crop = back_img[int(h * 0.64) : h, 0:w]
        if mrz_crop.size > 0:
            gray = cv2.cvtColor(mrz_crop, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            mrz_enh = cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)
            _add(self._ocr_single(mrz_enh))
        return lines

    @classmethod
    def _is_stop_line(cls, line: str) -> bool:
        norm = strip_accents(line.upper())
        return any(marker in norm for marker in cls.STOP_MARKERS)

    @classmethod
    def _clean_alpha_line(cls, line: str) -> str:
        norm = strip_accents(line.upper())
        if "<<" in norm or "IDGTM" in norm:
            return ""
        cleaned = re.sub(r"[^A-Z ]", " ", norm)
        words = [w for w in re.sub(r"\s+", " ", cleaned).strip().split() if w not in cls.NOISE_WORDS]
        return " ".join(words).strip()

    @staticmethod
    def _parse_mrz(back_text: str) -> Dict[str, str]:
        result = {
            "cui": "", "version": "", "fecha_nac": "",
            "sexo": "", "fecha_venc": "", "apellido": "", "nombre": "",
        }
        upper = strip_accents(back_text.upper())
        compact = re.sub(r"\s+", "", upper)

        mrz1 = re.search(r"IDGTM([0-9]{13})[0-9A-Z<]{0,5}?([0-9]{3})", compact)
        if mrz1:
            result["cui"] = mrz1.group(1)
            result["version"] = mrz1.group(2)

        mrz2 = re.search(r"([0-9]{6})[0-9<]?([MF<])([0-9]{6})[0-9A-Z<]*GTM", compact)
        if mrz2:
            result["fecha_nac"] = yymmdd_to_dpi_date(mrz2.group(1), is_expiry=False)
            if mrz2.group(2) == "M":
                result["sexo"] = "MASCULINO"
            elif mrz2.group(2) == "F":
                result["sexo"] = "FEMENINO"
            result["fecha_venc"] = yymmdd_to_dpi_date(mrz2.group(3), is_expiry=True)

        mrz3 = re.findall(r"([A-Z]{2,}(?:<[A-Z]{2,})*)<<([A-Z]{2,}(?:<[A-Z]{2,})*)", upper)
        if mrz3:
            sur, giv = mrz3[0]
            result["apellido"] = re.sub(r"\s+", " ", sur.replace("<", " ")).strip()
            result["nombre"] = re.sub(r"\s+", " ", giv.replace("<", " ")).strip()
        return result

    @staticmethod
    def _extract_cui(text: str, mrz_cui: str = "") -> str:
        if mrz_cui and len(mrz_cui) == 13:
            return mrz_cui
        compact = re.sub(r"\s+", "", strip_accents(text.upper()))
        for g in re.findall(r"([0-9]{4}[\s\-]?[0-9]{5}[\s\-]?[0-9]{4})", text):
            digits = re.sub(r"\D", "", g)
            if len(digits) == 13:
                return digits
        direct = re.findall(r"([0-9]{13})", compact)
        return direct[0] if direct else ""

    @staticmethod
    def _extract_correlativo_frente(front_lines: List[str], cui: str) -> str:
        for line in front_lines:
            clean = re.sub(r"\s+", "", strip_accents(line.upper()))
            if re.fullmatch(r"00[1-9]", clean) and clean != cui:
                return clean
        return ""

    @staticmethod
    def _extract_version_dpi(back_lines: List[str], back_text: str, combined: str, cui: str, mrz_version: str = "") -> str:
        if mrz_version:
            return mrz_version
        upper_all = strip_accents(combined.upper())
        ver_label = re.search(r"(?:VERSION|VER\.?|EDICION)[^0-9A-Z]{0,12}(00[1-9]|0[1-9][0-9]|[1-9][0-9]{2})", upper_all)
        if ver_label:
            return ver_label.group(1)
        for line in back_lines:
            norm = strip_accents(line.upper()).strip()
            if cui and cui in re.sub(r"\D", "", norm):
                continue
            compact = re.sub(r"\s+", "", norm)
            if re.fullmatch(r"00[1-9]", compact):
                return compact
        fallback = re.findall(r"\b(00[1-9])\b", strip_accents(back_text.upper()))
        return fallback[0] if fallback else ""

    @staticmethod
    def _extract_num_serie(back_lines: List[str], back_text: str, cui: str, version_dpi: str = "") -> str:
        for idx, line in enumerate(back_lines):
            norm = strip_accents(line.upper())
            if "SERIE" in norm or "SERIAL" in norm:
                for m in re.findall(r"[0-9]{8,20}", re.sub(r"\s+", "", line)):
                    if m != cui and m != version_dpi:
                        return m
                if idx + 1 < len(back_lines):
                    next_digits = re.sub(r"\D", "", back_lines[idx + 1])
                    if 8 <= len(next_digits) <= 20 and next_digits != cui and next_digits != version_dpi:
                        return next_digits
        for line in back_lines:
            norm = strip_accents(line.upper())
            if "IDGTM" in norm or "<<" in norm:
                continue
            compact = re.sub(r"\s+", "", norm)
            if re.fullmatch(r"0{8,20}", compact):
                return compact
            for cand in re.findall(r"[0-9]{8,18}", compact):
                if cand != cui and cand != version_dpi:
                    return cand
        return ""

    @staticmethod
    def _extract_sexo(text: str, mrz_sexo: str = "") -> str:
        if mrz_sexo:
            return mrz_sexo
        upper = strip_accents(text.upper())
        if "FEMENINO" in upper:
            return "FEMENINO"
        if "MASCULINO" in upper:
            return "MASCULINO"
        return ""

    @staticmethod
    def _extract_dates(text: str) -> List[str]:
        norm = strip_accents(text.upper())
        matches = re.findall(
            r"\b([0-3]?[0-9])\s*(ENE|FEB|MAR|ABR|MAY|JUN|JUL|AGO|SEP|OCT|NOV|DIC)[A-Z]*\s*([0-9]{4})\b",
            norm,
        )
        cleaned: List[str] = []
        for day, mon, year in matches:
            val = f"{int(day):02d}{MONTH_MAP.get(mon[:3], mon[:3])}{year}"
            if val not in cleaned:
                cleaned.append(val)
        return cleaned

    def _extract_nac_y_venc(self, front_lines: List[str], back_lines: List[str], combined: str, mrz_info: Dict[str, str]) -> Tuple[str, str]:
        front_dates = self._extract_dates("\n".join(front_lines))
        back_dates = self._extract_dates("\n".join(back_lines))
        all_dates = self._extract_dates(combined)
        fecha_nac = mrz_info.get("fecha_nac", "")
        fecha_venc = mrz_info.get("fecha_venc", "")

        for idx, line in enumerate(front_lines + back_lines):
            norm = strip_accents(line.upper())
            window_dates = self._extract_dates(" ".join((front_lines + back_lines)[idx : idx + 3]))
            if ("NACIMIENTO" in norm or "BIRTH" in norm) and window_dates and not fecha_nac:
                fecha_nac = window_dates[0]
            elif ("VENC" in norm or "EXPIR" in norm or "VIGENCIA" in norm) and window_dates and not fecha_venc:
                fecha_venc = window_dates[-1]

        if not fecha_nac:
            fecha_nac = front_dates[0] if front_dates else (all_dates[0] if all_dates else "")
        if not fecha_venc:
            for d in reversed(back_dates + all_dates):
                if d != fecha_nac:
                    fecha_venc = d
                    break
        return fecha_nac, fecha_venc

    def _collect_consecutive_alpha(self, lines: List[str], start_idx: int) -> str:
        parts: List[str] = []
        for j in range(start_idx, len(lines)):
            if self._is_stop_line(lines[j]):
                break
            cleaned = self._clean_alpha_line(lines[j])
            if len(cleaned) >= 2 and cleaned not in parts:
                parts.append(cleaned)
            if len(parts) >= 2:
                break
        return " ".join(parts).strip()

    def _extract_names_from_front(self, lines: List[str]) -> Tuple[str, str]:
        nombre = ""
        apellido = ""
        for idx, line in enumerate(lines):
            norm = strip_accents(line.upper())
            if ("NOMBRE" in norm or "GIVEN NAMES" in norm) and not nombre:
                nombre = self._collect_consecutive_alpha(lines, idx + 1)
            elif ("APELLIDO" in norm or "SURNAME" in norm) and not apellido:
                apellido = self._collect_consecutive_alpha(lines, idx + 1)
        return nombre, apellido

    def _extract_vecindad_lugar_nac(self, lines_back: List[str], back_text: str) -> str:
        vecindad = ""
        lugar_nac = ""
        for idx, line in enumerate(lines_back):
            norm = strip_accents(line.upper())
            if ("VECINDAD" in norm or "NEIGHBORHOOD" in norm) and not vecindad:
                vecindad = self._collect_consecutive_alpha(lines_back, idx + 1)
            elif ("LUGAR DE NACIMIENTO" in norm or "PLACE OF BIRTH" in norm) and not lugar_nac:
                lugar_nac = self._collect_consecutive_alpha(lines_back, idx + 1)
        if vecindad and lugar_nac:
            return f"VEC: {vecindad} | NAC: {lugar_nac}"
        return vecindad or lugar_nac


class DpiStorageHelper:
    """Manejo de imágenes del DPI frontal, reverso, rostro y sus metadatos."""

    def __init__(self, save_dir: str = "dpi_captures"):
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)

    @staticmethod
    def decode_upload_with_meta(file_storage) -> Tuple[Optional[np.ndarray], str]:
        if not file_storage:
            return None, "NO_ADJUNTADO"
        raw = file_storage.read()
        if not raw:
            return None, "VACIO"
        orig_name = os.path.basename(file_storage.filename or "sin_nombre.jpg")
        mime_type = file_storage.mimetype or "application/octet-stream"
        size_kb = round(len(raw) / 1024.0, 1)
        sha12 = hashlib.sha256(raw).hexdigest()[:12]
        arr = np.frombuffer(raw, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None, f"file={orig_name} | mime={mime_type} | size={size_kb}KB | sha256={sha12} | decode=ERROR"
        h, w = img.shape[:2]
        return img, f"file={orig_name} | res={w}x{h} | size={size_kb}KB | mime={mime_type} | sha256={sha12}"

    def save_image(self, record_id: str, tag: str, img: np.ndarray) -> str:
        filename = f"{record_id}_{tag}.jpg"
        safe_path = os.path.join(self.save_dir, os.path.basename(filename))
        cv2.imwrite(safe_path, img)
        return filename