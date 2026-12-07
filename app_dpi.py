import io
import os
import re
import uuid
import warnings
from datetime import datetime
from pathlib import Path
from typing import List

import cv2
import numpy as np
from flask import Flask, jsonify, redirect, render_template, request, send_file, session, url_for

from agents_store import (
    create_or_update_agent,
    ensure_storage,
    get_agent_by_username,
    has_permission,
    list_agents,
    mark_agent_login,
    permission_required,
    read_recent_audit,
    record_audit_event,
    verify_agent_credentials,
)
from auth_2fa import (
    auth_required,
    get_active_totp_secret,
    get_auth_user,
    get_qr_data_url,
    verify_password,
    verify_totp_code,
)
from core.dpi_ocr import DpiStorageHelper, PurePythonDpiReader
from core.sheets_client import GoogleSheetsClient, collect_browser_metadata, get_session_agent_context, sanitize_text
from core.vigilancia_engine import Cam02ProbeService, VigilanciaTracker
from face_similarity import FaceSimilarityCalculator

warnings.filterwarnings("ignore", category=RuntimeWarning)

APP_VERSION = "v2.8.0"
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("DPI_DATA_DIR", BASE_DIR / "data"))

ensure_storage()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
app.secret_key = os.getenv("FLASK_SECRET_KEY") or os.getenv("DPI_API_KEY") or "ojo-de-dios-dev-key"
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

dpi_reader = PurePythonDpiReader(gpu=False)
storage_helper = DpiStorageHelper(save_dir=str(BASE_DIR / "dpi_captures"))
face_similarity_calc = FaceSimilarityCalculator(min_confidence_threshold=65.0)
sheets_client = GoogleSheetsClient(app_version=APP_VERSION)
vigilancia = VigilanciaTracker(data_dir=DATA_DIR, app_version=APP_VERSION)
cam02_probe = Cam02ProbeService(ip="192.168.1.64", user="admin")


def detect_faces_in_frame(frame_img: np.ndarray, lat: str, lon: str, cam_id: str) -> list[dict]:
    gray = cv2.cvtColor(frame_img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    boxes = []
    cascade = face_similarity_calc._face_cascade
    if cascade is not None and not cascade.empty():
        detected = cascade.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=4, minSize=(36, 36))
        for (x, y, fw, fh) in detected:
            boxes.append({
                "x": int(x),
                "y": int(y),
                "w": int(fw),
                "h": int(fh),
                "cam_id": cam_id,
                "match": False,
                "nombre": f"[{cam_id}] Persona",
                "apellido": "",
                "similitud": "",
                "id_usr": "N/A",
                "ubicacion": f"Lat: {lat}, Lon: {lon}",
            })
    return boxes


vigilancia.start_background_worker(detect_faces_in_frame)


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""

        agent = verify_agent_credentials(username, password)
        if agent is not None:
            session.clear()
            session["auth_user"] = agent["username"]
            session["agent_id"] = agent["agent_id"]
            session["agent_rol"] = agent["rol"]
            session["agent_puesto"] = agent["puesto_turno"]
            session["agent_nombre"] = agent["nombre_completo"]
            session["agent_totp_secret"] = agent["totp_secret"]
            session["totp_verified"] = False
            record_audit_event(agent["username"], agent["rol"], "LOGIN_OK", f"agent_id={agent['agent_id']}")
            return redirect(url_for("verify_2fa"))

        if get_agent_by_username(username) is None and username == get_auth_user() and verify_password(password, username=username):
            session.clear()
            session["auth_user"] = username
            session["agent_id"] = "AGT-ENV"
            session["agent_rol"] = "ADMIN"
            session["agent_puesto"] = "CENTRO_CONTROL_ENV"
            session["agent_nombre"] = username
            session["agent_totp_secret"] = get_active_totp_secret()
            session["totp_verified"] = False
            record_audit_event(username, "ADMIN", "LOGIN_ENV_OK", "agent_id=AGT-ENV")
            return redirect(url_for("verify_2fa"))

        record_audit_event(username or "desconocido", "NONE", "LOGIN_FAIL", f"ip={request.remote_addr}")
        error = "Usuario o contraseña incorrectos, o agente suspendido."

    return render_template("login.html", error=error, app_version=APP_VERSION)


@app.route("/2fa", methods=["GET", "POST"])
def verify_2fa():
    if not session.get("auth_user"):
        return redirect(url_for("login"))

    error = None
    secret = get_active_totp_secret()
    username = str(session.get("auth_user") or get_auth_user())

    if request.method == "POST":
        code = (request.form.get("totp_code") or request.form.get("code") or "").strip()
        if verify_totp_code(code, secret=secret):
            session["totp_verified"] = True
            mark_agent_login(username)
            ctx = get_session_agent_context()
            record_audit_event(ctx["usuario"], ctx["rol"], "2FA_OK", f"agent_id={ctx['agent_id']}")
            return redirect(url_for("inicio"))

        record_audit_event(username, str(session.get("agent_rol") or "NONE"), "2FA_FAIL", "")
        error = "Código 2FA inválido o expirado."

    return render_template(
        "verify_2fa.html",
        error=error,
        app_version=APP_VERSION,
        qr_data_url=get_qr_data_url(username=username, secret=secret),
        totp_secret=secret,
    )


@app.route("/logout")
def logout():
    ctx = get_session_agent_context()
    if session.get("auth_user"):
        record_audit_event(ctx["usuario"], ctx["rol"], "LOGOUT", f"agent_id={ctx['agent_id']}")
    session.clear()
    return redirect(url_for("login"))


@app.route("/inicio")
@auth_required
def inicio():
    ctx = get_session_agent_context()
    agentes_lista = list_agents(public_only=True)
    return render_template(
        "inicio.html",
        app_version=APP_VERSION,
        agente_activo=ctx,
        total_agentes=len(agentes_lista),
        sheet_name=sheets_client.sheet_name,
        can_read_dpi=has_permission(ctx["rol"], "read_dpi"),
        can_view_agents=has_permission(ctx["rol"], "view_agents"),
        audit_lines=read_recent_audit(limit=25),
        cameras=vigilancia.list_cameras(),
    )


@app.route("/", methods=["GET"])
@auth_required
def index():
    ctx = get_session_agent_context()
    return render_template(
        "dpi_lector.html",
        app_version=APP_VERSION,
        usuario_activo=ctx["usuario"],
        agente_activo=ctx,
        sheet_name=sheets_client.sheet_name,
        can_manage_agents=has_permission(ctx["rol"], "manage_agents") or has_permission(ctx["rol"], "view_agents"),
        cameras=vigilancia.list_cameras(),
    )


@app.route("/rostro-en-vivo")
@permission_required("read_dpi")
def rostro_en_vivo():
    ctx = get_session_agent_context()
    return render_template(
        "rostro_en_vivo.html",
        app_version=APP_VERSION,
        agente_activo=ctx,
        cameras=vigilancia.list_cameras(),
    )


@app.route("/ojo-de-dios")
@permission_required("read_dpi")
def ojo_de_dios():
    ctx = get_session_agent_context()
    return render_template(
        "ojo_de_dios.html",
        app_version=APP_VERSION,
        agente_activo=ctx,
        cameras=vigilancia.list_cameras(),
    )


@app.route("/agentes")
@permission_required("view_agents")
def agentes_view():
    ctx = get_session_agent_context()
    return render_template(
        "agentes.html",
        app_version=APP_VERSION,
        agente_activo=ctx,
        current_agent=ctx,
        can_manage=has_permission(ctx["rol"], "manage_agents"),
        agents=list_agents(public_only=True),
        audit_lines=read_recent_audit(limit=50),
    )


@app.route("/api/agentes", methods=["POST"])
@permission_required("manage_agents")
def api_agentes():
    ctx = get_session_agent_context()
    data = request.get_json(silent=True) or request.form.to_dict() or {}
    try:
        saved = create_or_update_agent(data)
        record_audit_event(
            ctx["usuario"],
            ctx["rol"],
            "AGENT_SAVE",
            f"target={saved['username']} id={saved['agent_id']} rol={saved['rol']} estado={saved['estado']}",
        )
        return jsonify({
            "success": True,
            "message": f"Agente {saved['username']} ({saved['agent_id']}) guardado correctamente.",
            "agent": saved,
        })
    except ValueError as ve:
        return jsonify({"success": False, "error": str(ve)}), 400
    except Exception as exc:
        return jsonify({"success": False, "error": f"Error al guardar agente: {exc}"}), 500


@app.route("/soporte")
@auth_required
def soporte():
    ctx = get_session_agent_context()
    return render_template(
        "soporte.html",
        app_version=APP_VERSION,
        agente_activo=ctx,
        sheet_name=sheets_client.sheet_name,
    )


@app.route("/api/vigilancia/camaras", methods=["GET", "POST"])
@permission_required("read_dpi")
def api_vigilancia_camaras():
    if request.method == "GET":
        return jsonify({"success": True, "cameras": vigilancia.list_cameras()})

    data = request.get_json(silent=True) or {}
    cam_id = sanitize_text(data.get("cam_id", ""), 20).upper()
    name = sanitize_text(data.get("name", ""), 80)
    url = sanitize_text(data.get("url", ""), 250)
    source_type = sanitize_text(data.get("source_type", "rtsp"), 20).lower()
    lat = float(data.get("lat") if data.get("lat") is not None else 14.6352)
    lon = float(data.get("lon") if data.get("lon") is not None else -90.5065)

    if not cam_id or not name:
        return jsonify({"success": False, "error": "cam_id y name son obligatorios."}), 400

    cams = vigilancia.upsert_camera(cam_id=cam_id, name=name, url=url, source_type=source_type, lat=lat, lon=lon)
    return jsonify({"success": True, "cameras": cams})


@app.route("/api/vigilancia/cam/<cam_id>/frame.jpg")
@permission_required("read_dpi")
def api_vigilancia_cam_frame(cam_id):
    cid = sanitize_text(cam_id, 20).upper()
    jpg_bytes = vigilancia.get_latest_frame_jpg(cid)
    if not jpg_bytes:
        blank = np.zeros((240, 360, 3), dtype=np.uint8)
        cv2.putText(blank, f"{cid} SIN SENAL", (70, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (148, 163, 184), 2)
        _, jpg = cv2.imencode(".jpg", blank)
        jpg_bytes = jpg.tobytes()
    return send_file(io.BytesIO(jpg_bytes), mimetype="image/jpeg")


@app.route("/recognize", methods=["POST"])
@permission_required("read_dpi")
def recognize():
    frame_img, _ = storage_helper.decode_upload_with_meta(request.files.get("image"))
    if frame_img is None:
        return jsonify({"success": False, "error": "Imagen inválida."}), 400

    cam_id = sanitize_text(request.form.get("cam_id", "CAM-01"), 20).upper() or "CAM-01"
    lat = sanitize_text(request.form.get("lat", "No disponible"), 30)
    lon = sanitize_text(request.form.get("lon", "No disponible"), 30)

    boxes = detect_faces_in_frame(frame_img, lat, lon, cam_id)
    processed = vigilancia.process_detections(
        boxes=boxes,
        frame_img=frame_img if len(boxes) > 0 else None,
        lat=lat,
        lon=lon,
        cam_id=cam_id,
    )

    return jsonify({
        "success": True,
        "cam_id": cam_id,
        "rostros_detectados": len(boxes),
        "boxes": processed["boxes"],
        "active_tracks": processed["active_tracks"],
        "events": processed["events"],
        "snapshots": processed["snapshots"],
        "total_matches": processed["total_matches"],
        "match": False,
        "details": [],
    })


@app.route("/api/vigilancia/snap/<path:filename>")
@permission_required("read_dpi")
def vigilancia_snap(filename):
    target = vigilancia.get_snap_path(filename)
    if not target.exists():
        return jsonify({"success": False, "error": "Captura no encontrada"}), 404
    return send_file(target, mimetype="image/jpeg")


@app.route("/api/vigilancia/estado", methods=["GET"])
@permission_required("read_dpi")
def vigilancia_estado():
    return jsonify(vigilancia.get_status_payload())


@app.route("/api/vigilancia/layout", methods=["POST"])
@permission_required("read_dpi")
def vigilancia_layout():
    payload = request.get_json(silent=True) or {}
    vigilancia.update_layout(payload.get("winState"), payload.get("preset"))
    return jsonify({"success": True})


@app.route("/api/vigilancia/limpiar", methods=["POST"])
@permission_required("read_dpi")
def vigilancia_limpiar():
    vigilancia.clear_state()
    return jsonify({"success": True})


@app.route("/cam-02-diag")
@permission_required("read_dpi")
def cam_02_diag():
    pwd = request.args.get("pwd") or "admin1"
    result = cam02_probe.run_diagnostic(password=pwd)
    logs_copy, frame_bytes = cam02_probe.snapshot()
    img_html = (
        '<p><img src="/api/cam-02-diag/frame.jpg" style="max-width:640px;border:1px solid #38bdf8;border-radius:6px;"></p>'
        if frame_bytes is not None
        else "<p><b>Sin frame capturado todavía.</b></p>"
    )
    logs_pre = "\n".join(logs_copy)
    return f"""
    <html>
    <head><meta charset="utf-8"><title>Diagnóstico CAM-02</title></head>
    <body style="font-family:monospace;background:#0b1019;color:#e2e8f0;padding:20px;">
        <h2>Diagnóstico Automático CAM-02 (Lorex 192.168.1.64)</h2>
        <form method="get" style="margin-bottom:14px;">
            <label>Contraseña a probar: <input type="text" name="pwd" value="{pwd}" style="padding:4px 8px;"></label>
            <button type="submit" style="padding:5px 12px;cursor:pointer;">Reintentar ahora</button>
        </form>
        <p>Resultado último barrido: <b>{result}</b></p>
        {img_html}
        <h3>Logs en tiempo real (también visibles en CMD):</h3>
        <pre style="background:#05080f;padding:12px;border-radius:8px;border:1px solid #1e293b;white-space:pre-wrap;">{logs_pre}</pre>
    </body>
    </html>
    """


@app.route("/api/cam-02-diag/frame.jpg")
@permission_required("read_dpi")
def api_cam_02_diag_frame():
    _, frame_bytes = cam02_probe.snapshot()
    if not frame_bytes:
        return jsonify({"success": False, "error": "Sin frame"}), 404
    return send_file(io.BytesIO(frame_bytes), mimetype="image/jpeg")


@app.route("/api/leer-dpi", methods=["POST"])
@permission_required("read_dpi")
def api_leer_dpi():
    front_img, meta_frente = storage_helper.decode_upload_with_meta(request.files.get("dpi_front_image"))
    back_img, meta_reverso = storage_helper.decode_upload_with_meta(request.files.get("dpi_back_image"))
    if front_img is None or back_img is None:
        return jsonify({
            "success": False,
            "app_version": APP_VERSION,
            "error": "Captura o sube tanto el DPI frontal como el reverso para leer los datos.",
        }), 400

    extracted = dpi_reader.read_both_sides(front_img, back_img)
    ctx = get_session_agent_context()
    record_audit_event(ctx["usuario"], ctx["rol"], "OCR_READ_DPI", f"cui={extracted.get('cui') or 'N/A'}")

    return jsonify({
        "success": True,
        "app_version": APP_VERSION,
        "cui": re.sub(r"\D", "", extracted["cui"])[:13],
        "num_serie": sanitize_text(extracted["num_serie"], 30),
        "version_dpi": sanitize_text(extracted["version_dpi"], 10),
        "correlativo_frente": sanitize_text(extracted["correlativo_frente"], 10),
        "nombre": sanitize_text(extracted["nombre"], 80),
        "apellido": sanitize_text(extracted["apellido"], 80),
        "sexo": sanitize_text(extracted["sexo"], 20),
        "fecha_nac": sanitize_text(extracted["fecha_nac"], 25),
        "vecindad_lugar_nac": sanitize_text(extracted["vecindad_lugar_nac"], 120),
        "fecha_venc": sanitize_text(extracted["fecha_venc"], 25),
        "meta_foto_frente": meta_frente,
        "meta_foto_reverso": meta_reverso,
    })


@app.route("/api/guardar-dpi", methods=["POST"])
@permission_required("write_dpi")
def api_guardar_dpi():
    front_img, meta_frente = storage_helper.decode_upload_with_meta(request.files.get("dpi_front_image"))
    back_img, meta_reverso = storage_helper.decode_upload_with_meta(request.files.get("dpi_back_image"))
    face_img, meta_rostro = storage_helper.decode_upload_with_meta(request.files.get("face_image"))

    if front_img is None or back_img is None:
        return jsonify({
            "success": False,
            "app_version": APP_VERSION,
            "error": "Faltan las imágenes del DPI frontal o reverso.",
        }), 400

    cui = re.sub(r"\D", "", request.form.get("cui", ""))[:13]
    num_serie = sanitize_text(request.form.get("num_serie", ""), 30)
    version_dpi = sanitize_text(request.form.get("version_dpi", ""), 10)
    correlativo_frente = sanitize_text(request.form.get("correlativo_frente", ""), 10)
    nombre = sanitize_text(request.form.get("nombre", ""), 80)
    apellido = sanitize_text(request.form.get("apellido", ""), 80)
    sexo = sanitize_text(request.form.get("sexo", ""), 20)
    fecha_nac = sanitize_text(request.form.get("fecha_nac", ""), 25)
    vecindad_lugar_nac = sanitize_text(request.form.get("vecindad_lugar_nac", ""), 120)
    fecha_venc = sanitize_text(request.form.get("fecha_venc", ""), 25)
    lat = sanitize_text(request.form.get("lat", "No disponible"), 30)
    lon = sanitize_text(request.form.get("lon", "No disponible"), 30)

    if not cui:
        return jsonify({
            "success": False,
            "app_version": APP_VERSION,
            "error": "No se detectó un CUI válido en el DPI.",
        }), 400

    record_id = f"DPI-{uuid.uuid4().hex[:8].upper()}"
    now = datetime.now()
    ctx = get_session_agent_context()
    meta_navegador = collect_browser_metadata(request)

    img_frente = storage_helper.save_image(record_id, "FRENTE", front_img)
    img_reverso = storage_helper.save_image(record_id, "REVERSO", back_img)

    if face_img is not None:
        img_rostro = storage_helper.save_image(record_id, "ROSTRO", face_img)
        estado_verif = "DPI_Y_ROSTRO"
        sim_result = face_similarity_calc.compute_similarity(front_img, face_img)
        similitud_rostro = sanitize_text(str(sim_result["label"]), 50) if sim_result["evaluated"] else "N/A"
    else:
        img_rostro = "NO_CAPTURADO"
        estado_verif = "SOLO_DPI"
        meta_rostro = "NO_CAPTURADO"
        similitud_rostro = "N/A"

    serie_base = num_serie if num_serie else "N/A"
    extras: List[str] = []
    if version_dpi:
        extras.append(f"VER:{version_dpi}")
    if correlativo_frente:
        extras.append(f"CORR:{correlativo_frente}")
    serie_final = serie_base if not extras else f"{serie_base} ({' | '.join(extras)})"

    payload = {
        "action": "registrar_dpi",
        "ID_DPI_REG": record_id,
        "CUI": cui,
        "NUM_SERIE": serie_final,
        "NOMBRE": nombre or "N/A",
        "APELLIDO": apellido or "N/A",
        "SEXO": sexo or "N/A",
        "FECHA_NAC": fecha_nac or "N/A",
        "VECINDAD_LUGAR_NAC": vecindad_lugar_nac or "N/A",
        "FECHA_VENC": fecha_venc or "N/A",
        "SIMILITUD_ROSTRO": similitud_rostro,
        "ESTADO_VERIFIACION": estado_verif,
        "IMG_ROSTRO": img_rostro,
        "IMG_DPI_FRENTE": img_frente,
        "IMG_DPI_REVERSO": img_reverso,
        "UBICACION": f"Lat: {lat}, Lon: {lon}",
        "FECHA": now.strftime("%Y-%m-%d"),
        "HORA": now.strftime("%H:%M:%S"),
        "META_FOTO_FRENTE": meta_frente,
        "META_FOTO_REVERSO": meta_reverso,
        "META_FOTO_ROSTRO": meta_rostro,
        "META_NAVEGADOR": meta_navegador,
        "ID_AGENTE": ctx["agent_id"],
        "ROL_AGENTE": ctx["rol"],
        "PUESTO_TURNO": ctx["puesto_turno"],
        "USUARIO_REGISTRO": ctx["usuario"],
    }

    synced, sync_detail = sheets_client.send_dpi_record(payload)
    record_audit_event(ctx["usuario"], ctx["rol"], "SAVE_DPI", f"record_id={record_id} cui={cui} synced={synced}")

    return jsonify({
        "success": True,
        "app_version": APP_VERSION,
        "record_id": record_id,
        "img_rostro": img_rostro,
        "sheets_synced": synced,
        "payload": payload,
        "message": f"Registro {record_id} ({cui}) guardado por {ctx['usuario']} [{ctx['agent_id']} / {ctx['rol']}]. "
        + (f"Sincronizado con REGISTRO_DPI | {sync_detail}" if synced else f"No guardado en Sheets ({sync_detail})."),
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)