import json
import os
import threading
import time
import urllib.parse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import requests

from core.dpi_ocr import resize_max_width


class VigilanciaTracker:
    """Motor orientado a objetos para seguimiento con cronómetro, persistencia y multi-cámara."""

    def __init__(
        self,
        data_dir: Path,
        app_version: str = "v2.7.0",
        exit_grace_sec: float = 2.5,
        reentry_gap_sec: float = 2.5,
    ):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = self.data_dir / "vigilancia_state.json"
        self.snap_dir = self.data_dir / "vigilancia_snaps"
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        self.cameras_file = self.data_dir / "cameras.json"

        self.app_version = app_version
        self.exit_grace_sec = exit_grace_sec
        self.reentry_gap_sec = reentry_gap_sec

        self._vig_lock = threading.Lock()
        self._cam_lock = threading.Lock()
        self._captures: Dict[str, cv2.VideoCapture] = {}
        self._workers: Dict[str, threading.Thread] = {}
        self._stop_flags: Dict[str, bool] = {}

        self.state = self._load_vig_state()
        self.cameras = self._load_cameras()
        self.latest_frames: dict[str, dict] = {}
        self._detect_fn = None
        self._supervisor_started = False

    def _default_vig_state(self) -> dict:
        return {
            "tracks": {},
            "events": [],
            "snapshots": [],
            "layout": {
                "winState": {
                    "map": {"visible": True, "fr": 1.0},
                    "camera": {"visible": True, "fr": 1.8},
                    "feed": {"visible": True, "fr": 1.15},
                },
                "preset": "balanced",
            },
            "total_matches": 0,
        }

    def _load_vig_state(self) -> dict:
        if self.state_file.exists():
            try:
                data = json.loads(self.state_file.read_text(encoding="utf-8"))
                base = self._default_vig_state()
                base.update({k: v for k, v in data.items() if k in base})
                return base
            except Exception:
                pass
        return self._default_vig_state()

    def _save_vig_state(self) -> None:
        try:
            self.state_file.write_text(json.dumps(self.state, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            print(f"[{self.app_version}] No se pudo guardar vigilancia_state.json: {exc}", flush=True)

    def _default_cameras(self) -> list[dict]:
        return [
            {
                "cam_id": "CAM-01",
                "name": "Cámara 1 (Consola / Local)",
                "source_type": "browser",
                "url": "",
                "lat": 14.6349,
                "lon": -90.5069,
                "enabled": True,
                "status": "BROWSER_LIVE",
            },
            {
                "cam_id": "CAM-02",
                "name": "Lorex E841CAB (192.168.1.64)",
                "source_type": "rtsp",
                "url": os.environ.get(
                    "CAM2_URL",
                    "rtsp://admin:admin1@192.168.1.64:554/cam/realmonitor?channel=1&subtype=1",
                ),
                "lat": 14.6352,
                "lon": -90.5065,
                "enabled": True,
                "status": "CONFIGURED",
            },
        ]

    def _load_cameras(self) -> list[dict]:
        if self.cameras_file.exists():
            try:
                data = json.loads(self.cameras_file.read_text(encoding="utf-8"))
                if isinstance(data, list) and data:
                    return data
            except Exception:
                pass
        initial = self._default_cameras()
        self._save_cameras(initial)
        return initial

    def _save_cameras(self, cams: list[dict]) -> None:
        self.cameras_file.write_text(json.dumps(cams, ensure_ascii=False, indent=2), encoding="utf-8")

    def list_cameras(self) -> list[dict]:
        with self._cam_lock:
            return [dict(c) for c in self.cameras]

    def _release_capture(self, cam_id: str) -> None:
        cap = self._captures.pop(cam_id, None)
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def upsert_camera(
        self,
        cam_id: str,
        name: str,
        url: str,
        source_type: str = "rtsp",
        lat: float = 14.6352,
        lon: float = -90.5065,
        enabled: bool = True,
    ) -> list[dict]:
        with self._cam_lock:
            existing = next((c for c in self.cameras if c["cam_id"] == cam_id), None)
            if existing:
                existing["name"] = name
                existing["url"] = url
                existing["source_type"] = source_type
                existing["lat"] = lat
                existing["lon"] = lon
                existing["enabled"] = bool(enabled)
                existing["status"] = "RECONNECTING" if enabled else "DISABLED"
            else:
                self.cameras.append({
                    "cam_id": cam_id,
                    "name": name,
                    "source_type": source_type,
                    "url": url,
                    "lat": lat,
                    "lon": lon,
                    "enabled": bool(enabled),
                    "status": "CONFIGURED" if enabled else "DISABLED",
                })
            self._release_capture(cam_id)
            self._stop_flags[cam_id] = True
            self._save_cameras(self.cameras)
            result = [dict(c) for c in self.cameras]

        if self._detect_fn is not None:
            self._ensure_camera_worker(cam_id)
        return result

    def get_latest_frame_jpg(self, cam_id: str) -> Optional[bytes]:
        info = self.latest_frames.get(cam_id)
        return info.get("jpg") if info else None

    def get_snap_path(self, filename: str) -> Path:
        return self.snap_dir / Path(filename).name

    @staticmethod
    def _bbox_iou(a: dict, b: dict) -> float:
        ax1, ay1, ax2, ay2 = a["x"], a["y"], a["x"] + a["w"], a["y"] + a["h"]
        bx1, by1, bx2, by2 = b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        inter = (ix2 - ix1) * (iy2 - iy1)
        area_a = max(1.0, a["w"] * a["h"])
        area_b = max(1.0, b["w"] * b["h"])
        return inter / float(area_a + area_b - inter)

    def _advance_track_lifecycles(self, now_ts: float) -> list[dict]:
        new_events = []
        for trk in self.state["tracks"].values():
            if trk.get("state") == "ACTIVE":
                if (now_ts - float(trk.get("last_seen", now_ts))) > self.exit_grace_sec:
                    trk["state"] = "EXITED"
                    trk["last_exit_at"] = now_ts
                    duration = round(
                        max(0.0, float(trk.get("last_seen", now_ts)) - float(trk.get("first_seen", now_ts))),
                        1,
                    )
                    trk["last_cycle_duration"] = duration
                    cam_id = trk.get("cam_id", "CAM-01")
                    ev = {
                        "id": f"ev_{int(now_ts * 1000)}_{trk['track_id']}",
                        "type": "EXIT",
                        "cam_id": cam_id,
                        "track_id": trk["track_id"],
                        "cycle": trk.get("cycle", 1),
                        "title": f"[{cam_id}] {trk.get('label', 'Persona')} salió de cámara",
                        "badge": f"Duración: {duration}s",
                        "is_match": bool(trk.get("is_match", False)),
                        "snapshot_url": trk.get("snapshot_url", ""),
                        "bbox": trk.get("bbox"),
                        "meta": [
                            f"Cámara: {cam_id} · {trk['track_id']} (Ciclo #{trk.get('cycle', 1)})",
                            f"Tiempo en cuadro: {duration}s",
                            f"GPS: {trk.get('ubicacion', 'No disponible')}",
                        ],
                        "timestamp": time.strftime("%H:%M:%S", time.localtime(now_ts)),
                        "ts": now_ts,
                    }
                    new_events.append(ev)
                    self.state["events"].insert(0, ev)
        self.state["events"] = self.state["events"][:80]
        return new_events

    def process_detections(
        self,
        boxes: list[dict],
        frame_img: Optional[np.ndarray],
        lat: str,
        lon: str,
        cam_id: str = "CAM-01",
        match_details: Optional[list[dict]] = None,
    ) -> dict:
        now_ts = time.time()
        now_str = time.strftime("%H:%M:%S", time.localtime(now_ts))
        ubicacion = f"Lat: {lat}, Lon: {lon}"
        match_details = match_details or []

        with self._vig_lock:
            self._advance_track_lifecycles(now_ts)

            active_tracks = [
                t for t in self.state["tracks"].values()
                if t.get("state") == "ACTIVE" and t.get("cam_id", "CAM-01") == cam_id
            ]
            exited_tracks = [
                t for t in self.state["tracks"].values()
                if t.get("state") == "EXITED"
                and t.get("cam_id", "CAM-01") == cam_id
                and (now_ts - float(t.get("last_exit_at", 0))) >= self.reentry_gap_sec
            ]

            matched_track_ids = set()
            enriched_boxes = []

            for idx, b in enumerate(boxes):
                box = {
                    "x": int(b.get("x", 0)),
                    "y": int(b.get("y", 0)),
                    "w": int(b.get("w", 80)),
                    "h": int(b.get("h", 80)),
                    "cam_id": cam_id,
                    "match": bool(b.get("match", False)),
                    "nombre": b.get("nombre", "Persona"),
                    "apellido": b.get("apellido", ""),
                    "similitud": b.get("similitud", ""),
                    "id_usr": b.get("id_usr", "N/A"),
                    "ubicacion": ubicacion,
                }

                best_trk = None
                best_score = 0.20
                for t in active_tracks:
                    if t["track_id"] in matched_track_ids:
                        continue
                    score = self._bbox_iou(box, t.get("bbox") or box)
                    if score > best_score:
                        best_score = score
                        best_trk = t

                if best_trk is not None:
                    matched_track_ids.add(best_trk["track_id"])
                    best_trk["last_seen"] = now_ts
                    best_trk["bbox"] = box
                    best_trk["ubicacion"] = ubicacion
                    box["track_id"] = best_trk["track_id"]
                    box["cycle"] = best_trk.get("cycle", 1)
                    box["first_seen"] = best_trk["first_seen"]
                    box["elapsed_sec"] = round(max(0.0, now_ts - best_trk["first_seen"]), 1)
                    enriched_boxes.append(box)
                    continue

                reentry_trk = None
                for t in exited_tracks:
                    if t["track_id"] in matched_track_ids:
                        continue
                    if self._bbox_iou(box, t.get("bbox") or box) > 0.12:
                        reentry_trk = t
                        break

                snap_url = ""
                if frame_img is not None:
                    fname = f"{cam_id.lower()}_trk_{int(now_ts * 1000)}_{idx}.jpg"
                    fpath = self.snap_dir / fname
                    cv2.imwrite(str(fpath), frame_img)
                    snap_url = f"/api/vigilancia/snap/{fname}"

                if reentry_trk is not None:
                    matched_track_ids.add(reentry_trk["track_id"])
                    new_cycle = int(reentry_trk.get("cycle", 1)) + 1
                    reentry_trk["state"] = "ACTIVE"
                    reentry_trk["cycle"] = new_cycle
                    reentry_trk["first_seen"] = now_ts
                    reentry_trk["last_seen"] = now_ts
                    reentry_trk["bbox"] = box
                    reentry_trk["ubicacion"] = ubicacion
                    if snap_url:
                        reentry_trk["snapshot_url"] = snap_url

                    label = f"Sujeto #{reentry_trk['track_id'][-4:]}"
                    reentry_trk["label"] = label

                    ev = {
                        "id": f"ev_{int(now_ts * 1000)}_{reentry_trk['track_id']}_c{new_cycle}",
                        "type": "REENTRY",
                        "cam_id": cam_id,
                        "track_id": reentry_trk["track_id"],
                        "cycle": new_cycle,
                        "title": f"[{cam_id}] {label} reapareció (Ciclo #{new_cycle})",
                        "badge": "00:00",
                        "is_match": box["match"],
                        "snapshot_url": snap_url,
                        "bbox": box,
                        "meta": [
                            f"Cámara: {cam_id} · {reentry_trk['track_id']} · Cronómetro reiniciado",
                            f"Hora: {now_str}",
                            f"GPS: {ubicacion}",
                        ],
                        "timestamp": now_str,
                        "ts": now_ts,
                    }
                    self.state["events"].insert(0, ev)
                    if snap_url:
                        self.state["snapshots"].insert(0, {
                            "url": snap_url,
                            "cam_id": cam_id,
                            "title": f"[{cam_id}] {label} (C#{new_cycle})",
                            "is_match": box["match"],
                            "track_id": reentry_trk["track_id"],
                            "bbox": box,
                            "timestamp": now_str,
                        })

                    box["track_id"] = reentry_trk["track_id"]
                    box["cycle"] = new_cycle
                    box["first_seen"] = now_ts
                    box["elapsed_sec"] = 0.0
                    enriched_boxes.append(box)
                    continue

                trk_id = f"{cam_id}-TRK-{int(now_ts * 1000) % 100000:05d}-{idx+1}"
                label = f"Persona {idx+1}"
                self.state["tracks"][trk_id] = {
                    "track_id": trk_id,
                    "cam_id": cam_id,
                    "label": label,
                    "state": "ACTIVE",
                    "cycle": 1,
                    "first_seen": now_ts,
                    "last_seen": now_ts,
                    "bbox": box,
                    "ubicacion": ubicacion,
                    "snapshot_url": snap_url,
                    "is_match": box["match"],
                }

                ev = {
                    "id": f"ev_{int(now_ts * 1000)}_{trk_id}",
                    "type": "ENTRY",
                    "cam_id": cam_id,
                    "track_id": trk_id,
                    "cycle": 1,
                    "title": f"[{cam_id}] {label} detectado",
                    "badge": "00:00",
                    "is_match": box["match"],
                    "snapshot_url": snap_url,
                    "bbox": box,
                    "meta": [
                        f"Cámara: {cam_id} · {trk_id} · Seguimiento activo",
                        f"Hora: {now_str}",
                        f"GPS: {ubicacion}",
                    ],
                    "timestamp": now_str,
                    "ts": now_ts,
                }
                self.state["events"].insert(0, ev)
                if snap_url:
                    self.state["snapshots"].insert(0, {
                        "url": snap_url,
                        "cam_id": cam_id,
                        "title": f"[{cam_id}] {label} ({now_str})",
                        "is_match": box["match"],
                        "track_id": trk_id,
                        "bbox": box,
                        "timestamp": now_str,
                    })

                box["track_id"] = trk_id
                box["cycle"] = 1
                box["first_seen"] = now_ts
                box["elapsed_sec"] = 0.0
                enriched_boxes.append(box)

            if match_details:
                self.state["total_matches"] = int(self.state.get("total_matches", 0)) + len(match_details)

            self.state["events"] = self.state["events"][:80]
            self.state["snapshots"] = self.state["snapshots"][:40]
            self._save_vig_state()

            active_list = [
                {**t, "elapsed_sec": round(max(0.0, now_ts - float(t["first_seen"])), 1)}
                for t in self.state["tracks"].values()
                if t.get("state") == "ACTIVE"
            ]

            return {
                "boxes": enriched_boxes,
                "active_tracks": active_list,
                "events": self.state["events"][:40],
                "snapshots": self.state["snapshots"][:25],
                "total_matches": self.state.get("total_matches", 0),
            }

    def get_status_payload(self) -> dict:
        now_ts = time.time()
        with self._vig_lock:
            self._advance_track_lifecycles(now_ts)
            active_list = [
                {**t, "elapsed_sec": round(max(0.0, now_ts - float(t["first_seen"])), 1)}
                for t in self.state["tracks"].values()
                if t.get("state") == "ACTIVE"
            ]
            return {
                "success": True,
                "cameras": self.list_cameras(),
                "active_tracks": active_list,
                "events": self.state["events"][:40],
                "snapshots": self.state["snapshots"][:25],
                "layout": self.state.get("layout") or self._default_vig_state()["layout"],
                "total_matches": self.state.get("total_matches", 0),
                "server_now": now_ts,
            }

    def update_layout(self, win_state: Optional[dict], preset: Optional[str]) -> None:
        with self._vig_lock:
            self.state["layout"] = {
                "winState": win_state or self._default_vig_state()["layout"]["winState"],
                "preset": preset or "balanced",
            }
            self._save_vig_state()

    def clear_state(self) -> None:
        with self._vig_lock:
            fresh = self._default_vig_state()
            self.state.clear()
            self.state.update(fresh)
            self._save_vig_state()

    def _get_or_open_capture(self, cam_id: str, url: str) -> Optional[cv2.VideoCapture]:
        cap = self._captures.get(cam_id)
        if cap is not None and cap.isOpened():
            return cap
        self._release_capture(cam_id)

        new_cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        new_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        new_cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 1800)
        new_cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 1800)
        if not new_cap.isOpened():
            try:
                new_cap.release()
            except Exception:
                pass
            return None
        self._captures[cam_id] = new_cap
        return new_cap

    def _camera_loop(self, cam_id: str) -> None:
        self._stop_flags[cam_id] = False
        detect_counter = 0

        while not self._stop_flags.get(cam_id, False):
            with self._cam_lock:
                cam_cfg = next((dict(c) for c in self.cameras if c["cam_id"] == cam_id), None)

            if not cam_cfg or not cam_cfg.get("enabled", True) or cam_cfg.get("source_type") == "browser" or not cam_cfg.get("url"):
                time.sleep(1.5)
                continue

            url = cam_cfg["url"]
            lat = str(cam_cfg.get("lat", "No disponible"))
            lon = str(cam_cfg.get("lon", "No disponible"))
            offline = False

            try:
                if url.startswith("http://") or url.startswith("https://"):
                    resp = requests.get(url, timeout=1.5)
                    if resp.status_code != 200 or len(resp.content) < 400:
                        offline = True
                    else:
                        arr = np.frombuffer(resp.content, dtype=np.uint8)
                        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                else:
                    cap = self._get_or_open_capture(cam_id, url)
                    if cap is None:
                        offline = True
                    else:
                        # Descarta cuadros rezagados para reducir latencia percibida
                        for _ in range(3):
                            cap.grab()
                        ok, frame = cap.retrieve()
                        if not ok or frame is None or frame.size == 0:
                            self._release_capture(cam_id)
                            offline = True

                if offline or frame is None or frame.size == 0:
                    self._set_cam_status(cam_id, "OFFLINE")
                    time.sleep(2.5)
                    continue

                self._set_cam_status(cam_id, "ONLINE")
                resized = resize_max_width(frame, max_w=640)
                _, jpg = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 68])
                self.latest_frames[cam_id] = {
                    "jpg": jpg.tobytes(),
                    "ts": time.time(),
                }

                detect_counter += 1
                if self._detect_fn is not None and (detect_counter % 2 == 0):
                    det_frame = resize_max_width(resized, max_w=480)
                    boxes = self._detect_fn(det_frame, lat, lon, cam_id)
                    if boxes:
                        self.process_detections(
                            boxes=boxes,
                            frame_img=resized,
                            lat=lat,
                            lon=lon,
                            cam_id=cam_id,
                        )
            except Exception:
                self._release_capture(cam_id)
                self._set_cam_status(cam_id, "ERROR")
                time.sleep(2.5)
                continue

            time.sleep(0.12)

        self._release_capture(cam_id)
        self._workers.pop(cam_id, None)

    def _ensure_camera_worker(self, cam_id: str) -> None:
        with self._cam_lock:
            cam_cfg = next((c for c in self.cameras if c["cam_id"] == cam_id), None)
            if not cam_cfg or cam_cfg.get("source_type") == "browser":
                return
            existing = self._workers.get(cam_id)
            if existing is not None and existing.is_alive() and not self._stop_flags.get(cam_id, False):
                return
            th = threading.Thread(target=self._camera_loop, args=(cam_id,), daemon=True)
            self._workers[cam_id] = th
            th.start()

    def start_background_worker(self, detect_fn) -> None:
        self._detect_fn = detect_fn
        with self._cam_lock:
            cam_ids = [c["cam_id"] for c in self.cameras if c.get("source_type") != "browser"]
        for cid in cam_ids:
            self._ensure_camera_worker(cid)

        if not self._supervisor_started:
            self._supervisor_started = True

            def _supervisor():
                while True:
                    with self._cam_lock:
                        ids = [c["cam_id"] for c in self.cameras if c.get("source_type") != "browser"]
                    for cid in ids:
                        self._ensure_camera_worker(cid)
                    time.sleep(2.0)

            threading.Thread(target=_supervisor, daemon=True).start()

    def _set_cam_status(self, cam_id: str, status: str) -> None:
        with self._cam_lock:
            for c in self.cameras:
                if c["cam_id"] == cam_id:
                    c["status"] = status
                    break


class Cam02ProbeService:
    """Servicio de diagnóstico para probar rutas RTSP/HTTP de CAM-02 con logs en CMD."""

    def __init__(self, ip: str = "192.168.1.64", user: str = "admin"):
        self.ip = ip
        self.user = user
        self._lock = threading.Lock()
        self.logs: List[str] = []
        self.last_frame_jpg: Optional[bytes] = None

    def log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] [CAM02-PROBE] {msg}"
        print(line, flush=True)
        with self._lock:
            self.logs.append(line)
            del self.logs[:-120]

    def build_candidate_urls(self, password: str) -> List[str]:
        enc_pwd = urllib.parse.quote(password, safe="")
        return [
            f"rtsp://{self.user}:{enc_pwd}@{self.ip}:554/cam/realmonitor?channel=1&subtype=1",
            f"rtsp://{self.user}:{enc_pwd}@{self.ip}:554/cam/realmonitor?channel=1&subtype=0",
            f"rtsp://{self.user}:{enc_pwd}@{self.ip}:554/Streaming/Channels/102",
            f"rtsp://{self.user}:{enc_pwd}@{self.ip}:554/Streaming/Channels/101",
            f"rtsp://{self.user}:{enc_pwd}@{self.ip}:554/h264Preview_01_sub",
            f"rtsp://{self.user}:{enc_pwd}@{self.ip}:554/h264Preview_01_main",
            f"http://{self.user}:{enc_pwd}@{self.ip}/cgi-bin/snapshot.cgi?channel=1",
            f"http://{self.user}:{enc_pwd}@{self.ip}/snapshot.jpg",
        ]

    def run_diagnostic(self, password: str = "admin1") -> dict:
        self.log(f"Iniciando mapeo de conexión para {self.ip} con usuario '{self.user}'...")
        enc_pwd = urllib.parse.quote(password, safe="")

        for url in self.build_candidate_urls(password):
            safe_url = url.replace(enc_pwd, "***")
            self.log(f"Probando -> {safe_url}")

            if url.startswith("http://"):
                try:
                    r = requests.get(url, timeout=4)
                    self.log(f"HTTP status={r.status_code} bytes={len(r.content)} en {safe_url}")
                    if r.status_code == 200 and len(r.content) > 500:
                        arr = np.frombuffer(r.content, dtype=np.uint8)
                        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if img is not None and img.size > 0:
                            _, jpg = cv2.imencode(".jpg", img)
                            with self._lock:
                                self.last_frame_jpg = jpg.tobytes()
                            self.log(f"EXITO HTTP -> Frame decodificado {img.shape[1]}x{img.shape[0]}")
                            return {"ok": True, "url": safe_url, "res": f"{img.shape[1]}x{img.shape[0]}"}
                except Exception as exc:
                    self.log(f"Fallo HTTP en {safe_url}: {exc}")
                continue

            cap = None
            try:
                cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4000)
                cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 4000)
                opened = cap.isOpened()
                self.log(f"RTSP isOpened={opened} para {safe_url}")
                if opened:
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size > 0:
                        _, jpg = cv2.imencode(".jpg", frame)
                        with self._lock:
                            self.last_frame_jpg = jpg.tobytes()
                        self.log(f"EXITO RTSP -> Frame capturado {frame.shape[1]}x{frame.shape[0]} desde {safe_url}")
                        return {"ok": True, "url": safe_url, "res": f"{frame.shape[1]}x{frame.shape[0]}"}
                    self.log(f"RTSP abrió pero no entregó frame válido en {safe_url}")
            except Exception as exc:
                self.log(f"Excepción RTSP en {safe_url}: {exc}")
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass

        self.log("Ninguna ruta respondió con video válido. Revisa contraseña, puerto 554/RTSP o red.")
        return {"ok": False}

    def snapshot(self) -> tuple[list[str], Optional[bytes]]:
        with self._lock:
            return list(self.logs), self.last_frame_jpg