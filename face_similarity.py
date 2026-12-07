from typing import Dict, Optional, Tuple

import cv2
import numpy as np


class FaceSimilarityCalculator:
    """Calcula una puntuación orientativa de similitud facial entre el retrato del DPI y el rostro en vivo."""

    def __init__(self, min_confidence_threshold: float = 65.0):
        self.min_confidence_threshold = min_confidence_threshold
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._face_cascade = cv2.CascadeClassifier(cascade_path)

    def _detect_largest_face(self, bgr_img: np.ndarray) -> Optional[np.ndarray]:
        if bgr_img is None or bgr_img.size == 0:
            return None

        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        if self._face_cascade is not None and not self._face_cascade.empty():
            faces = self._face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=(36, 36),
            )
            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
                pad_x = int(w * 0.12)
                pad_y = int(h * 0.12)
                x0 = max(0, x - pad_x)
                y0 = max(0, y - pad_y)
                x1 = min(bgr_img.shape[1], x + w + pad_x)
                y1 = min(bgr_img.shape[0], y + h + pad_y)
                crop = bgr_img[y0:y1, x0:x1]
                if crop.size > 0:
                    return crop

        return None

    @staticmethod
    def _prepare_face_patch(bgr_img: np.ndarray, size: Tuple[int, int] = (128, 128)) -> np.ndarray:
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(resized)

    @staticmethod
    def _hist_similarity(patch_a: np.ndarray, patch_b: np.ndarray) -> float:
        hist_a = cv2.calcHist([patch_a], [0], None, [64], [0, 256])
        hist_b = cv2.calcHist([patch_b], [0], None, [64], [0, 256])
        cv2.normalize(hist_a, hist_a)
        cv2.normalize(hist_b, hist_b)
        corr = cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL)
        return max(0.0, min(1.0, (corr + 1.0) * 0.5))

    @staticmethod
    def _template_similarity(patch_a: np.ndarray, patch_b: np.ndarray) -> float:
        # Normaliza vectores de intensidades y calcula coseno/correlación
        vec_a = patch_a.astype(np.float32).flatten()
        vec_b = patch_b.astype(np.float32).flatten()
        vec_a -= np.mean(vec_a)
        vec_b -= np.mean(vec_b)
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a < 1e-6 or norm_b < 1e-6:
            return 0.0
        cos_sim = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
        return max(0.0, min(1.0, (cos_sim + 1.0) * 0.5))

    def compute_similarity(
        self,
        front_dpi_img: Optional[np.ndarray],
        live_face_img: Optional[np.ndarray],
    ) -> Dict[str, object]:
        if live_face_img is None or live_face_img.size == 0:
            return {
                "evaluated": False,
                "score": None,
                "label": "N/A",
                "detail": "Sin captura de rostro",
            }

        if front_dpi_img is None or front_dpi_img.size == 0:
            return {
                "evaluated": False,
                "score": None,
                "label": "N/A",
                "detail": "Sin imagen frontal del DPI",
            }

        dpi_face = self._detect_largest_face(front_dpi_img)
        live_face = self._detect_largest_face(live_face_img)

        used_fallback = False
        if dpi_face is None:
            # En el DPI el retrato suele ubicarse en la zona izquierda/central
            h, w = front_dpi_img.shape[:2]
            dpi_face = front_dpi_img[int(h * 0.18) : int(h * 0.85), int(w * 0.05) : int(w * 0.48)]
            used_fallback = True

        if live_face is None:
            live_face = live_face_img
            used_fallback = True

        patch_dpi = self._prepare_face_patch(dpi_face)
        patch_live = self._prepare_face_patch(live_face)

        hist_sim = self._hist_similarity(patch_dpi, patch_live)
        tmpl_sim = self._template_similarity(patch_dpi, patch_live)

        combined_0_1 = (0.45 * hist_sim) + (0.55 * tmpl_sim)
        if used_fallback:
            combined_0_1 *= 0.90

        score = round(max(0.0, min(100.0, combined_0_1 * 100.0)), 1)

        if score >= 75.0:
            nivel = "ALTA"
        elif score >= self.min_confidence_threshold:
            nivel = "MEDIA"
        else:
            nivel = "BAJA"

        mode_tag = "crop_fallback" if used_fallback else "rostro_detectado"
        formatted = f"{score:.1f}% ({nivel} | {mode_tag})"

        return {
            "evaluated": True,
            "score": score,
            "label": formatted,
            "detail": f"hist={hist_sim:.2f}, tmpl={tmpl_sim:.2f}, mode={mode_tag}",
        }