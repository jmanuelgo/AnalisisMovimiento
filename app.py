import os
from uuid import uuid4
from flask import Flask, render_template, request, url_for, send_from_directory
from werkzeug.utils import secure_filename
import cv2

# Pipelines
from contador_squat import process_video               # automático
from contador_manual import process_video_manual       # manual completo (KLT)

# --- Paths y config ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "outputs")
FRAMES_FOLDER = os.path.join(BASE_DIR, "frames")
ALLOWED_EXTENSIONS = {"mp4", "mov", "avi", "mkv"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(FRAMES_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER
app.config["FRAMES_FOLDER"] = FRAMES_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB


# --- Utils ---
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def save_first_frame(video_path: str, out_img_path: str) -> None:
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("No pude leer el primer frame del video.")
    cv2.imwrite(out_img_path, frame)


# --- Rutas ---
@app.get("/")
def index():
    return render_template("index.html")


@app.post("/upload")
def upload():
    if "video" not in request.files:
        return "No se encontró el campo 'video' en el formulario.", 400

    file = request.files["video"]
    if file.filename == "":
        return "No seleccionaste ningún archivo.", 400

    if not allowed_file(file.filename):
        return "Extensión no permitida. Usa mp4/mov/avi/mkv.", 400

    orig_name = secure_filename(file.filename)
    job_id = f"{uuid4().hex}_{orig_name}".rsplit(".", 1)[0]
    ext = orig_name.rsplit(".", 1)[1].lower()
    in_filename = f"{job_id}.{ext}"
    in_path = os.path.join(app.config["UPLOAD_FOLDER"], in_filename)
    file.save(in_path)

    bar_manual = request.form.get("bar_manual") == "on"

    # --- Flujo "solo barra": pick del disco y luego process_video con enable_bar ---
    if bar_manual:
        frame_name = f"{job_id}_first.jpg"
        frame_path = os.path.join(app.config["FRAMES_FOLDER"], frame_name)
        try:
            save_first_frame(in_path, frame_path)
        except Exception as e:
            print("[UPLOAD] Error extrayendo primer frame (solo barra):", e)
            return f"Error extrayendo primer frame: {e}", 500

        return render_template(
            "pick.html",
            job_id=job_id,
            frame_url=url_for("frame_file", filename=frame_name),
            original_filename=orig_name,
        )

    # --- Flujo automático ---
    out_name = f"{job_id}_procesado.mp4"
    out_path = os.path.join(app.config["OUTPUT_FOLDER"], out_name)
    try:
        output_path, count, rep_metrics, summary = process_video(
            in_path, output_path=out_path, show_progress=False, enable_bar=False
        )
    except Exception as e:
        print("[UPLOAD] Error procesando automático:", e)
        return f"Error procesando el video: {e}", 500

    # Siempre mostramos result.html; si count==0, ahí pondremos el botón para ir a manual
    return render_template(
        "result.html",
        count=count,
        metrics=rep_metrics,
        summary=summary,
        download_url=url_for("download_file", filename=os.path.basename(output_path)),
        original_filename=orig_name,
        job_id=job_id,                 # <-- para el botón de análisis manual
        bar_used=False,
    )


@app.post("/start_manual")   # llamado desde result.html cuando count==0
def start_manual():
    job_id = request.form.get("job_id")
    orig_name = request.form.get("original_filename")

    if not job_id:
        return "Falta job_id.", 400

    # localiza el video subido
    in_candidates = [f for f in os.listdir(app.config["UPLOAD_FOLDER"]) if f.startswith(job_id)]
    if not in_candidates:
        return "No se encontró el video para ese job_id.", 404
    in_path = os.path.join(app.config["UPLOAD_FOLDER"], in_candidates[0])

    # genera el primer frame y manda a pick_full.html
    frame_name = f"{job_id}_first.jpg"
    frame_path = os.path.join(app.config["FRAMES_FOLDER"], frame_name)
    try:
        save_first_frame(in_path, frame_path)
    except Exception as e:
        print("[START_MANUAL] Error extrayendo primer frame:", e)
        return f"Error extrayendo primer frame: {e}", 500

    return render_template(
        "pick_full.html",
        job_id=job_id,
        frame_url=url_for("frame_file", filename=frame_name),
        original_filename=orig_name,
    )


@app.post("/process_manual")   # flujo "solo barra" (tu pick.html)
def process_manual():
    job_id = request.form.get("job_id")
    cx = request.form.get("cx"); cy = request.form.get("cy"); r = request.form.get("r")
    if not job_id or not cx or not cy or not r:
        return "Faltan datos (job_id, cx, cy, r).", 400

    in_candidates = [f for f in os.listdir(app.config["UPLOAD_FOLDER"]) if f.startswith(job_id)]
    if not in_candidates:
        return "No se encontró el video para ese job_id.", 404
    in_path = os.path.join(app.config["UPLOAD_FOLDER"], in_candidates[0])

    out_name = f"{job_id}_procesado.mp4"
    out_path = os.path.join(app.config["OUTPUT_FOLDER"], out_name)

    try:
        cx_i, cy_i, r_i = int(cx), int(cy), int(r)
        output_path, count, rep_metrics, summary = process_video(
            in_path, output_path=out_path, show_progress=False,
            enable_bar=True, bar_xyR=(cx_i, cy_i, r_i)
        )
    except Exception as e:
        print("[PROCESS_MANUAL] Error:", e)
        return f"Error procesando el video: {e}", 500

    return render_template(
        "result.html",
        count=count,
        metrics=rep_metrics,
        summary=summary,
        download_url=url_for("download_file", filename=os.path.basename(output_path)),
        original_filename=in_candidates[0],
        job_id=job_id,
        bar_used=True,
    )


@app.post("/process_manual_full")  # flujo manual completo (pick_full.html)
def process_manual_full():
    job_id = request.form.get("job_id")
    # cadera/rodilla/tobillo
    hx = request.form.get("hx"); hy = request.form.get("hy")
    kx = request.form.get("kx"); ky = request.form.get("ky")
    ax = request.form.get("ax"); ay = request.form.get("ay")
    # barra
    cx = request.form.get("cx"); cy = request.form.get("cy"); r = request.form.get("r")
    if not all([job_id, hx, hy, kx, ky, ax, ay, cx, cy, r]):
        return "Faltan datos (puntos y barra).", 400

    in_candidates = [f for f in os.listdir(app.config["UPLOAD_FOLDER"]) if f.startswith(job_id)]
    if not in_candidates:
        return "No se encontró el video para ese job_id.", 404
    in_path = os.path.join(app.config["UPLOAD_FOLDER"], in_candidates[0])

    out_name = f"{job_id}_manual.mp4"
    out_path = os.path.join(app.config["OUTPUT_FOLDER"], out_name)

    try:
        hip   = (int(hx), int(hy))
        knee  = (int(kx), int(ky))
        ankle = (int(ax), int(ay))
        bar   = (int(cx), int(cy), int(r))
        output_path, count, rep_metrics, summary = process_video_manual(
            in_path, out_path, hip, knee, ankle, bar_xyR=bar, show_progress=False
        )
    except Exception as e:
        print("[PROCESS_MANUAL_FULL] Error:", e)
        return f"Error procesando el video: {e}", 500

    return render_template(
        "result.html",
        count=count,
        metrics=rep_metrics,
        summary=summary,
        download_url=url_for("download_file", filename=os.path.basename(output_path)),
        original_filename=in_candidates[0],
        job_id=job_id,
        bar_used=True,
    )


@app.get("/frame/<path:filename>")
def frame_file(filename):
    return send_from_directory(app.config["FRAMES_FOLDER"], filename)


@app.get("/download/<path:filename>")
def download_file(filename):
    return send_from_directory(app.config["OUTPUT_FOLDER"], filename, as_attachment=True)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
