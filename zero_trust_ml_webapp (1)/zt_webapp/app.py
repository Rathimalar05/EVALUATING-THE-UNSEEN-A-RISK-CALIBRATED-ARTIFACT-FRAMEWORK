"""app.py — Flask web server with dataset upload support"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, render_template, Response, jsonify, request
import threading, json
import config as cfg
from src.pipeline import run_pipeline_stream, STATE, load_uploaded_csv, _UPLOAD

app = Flask(__name__)
app.secret_key = "zt-ml-security-2024"
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024   # 50 MB max upload

UPLOAD_FOLDER = os.path.join(cfg.DATA_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

_pipeline_lock = threading.Lock()

# ── routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    """Accept a CSV file, parse it, return dataset info as JSON."""
    if "file" not in request.files:
        return jsonify({"error": "No file part in request"}), 400

    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "No file selected"}), 400
    if not f.filename.lower().endswith(".csv"):
        return jsonify({"error": "Only CSV files are supported"}), 400

    save_path = os.path.join(UPLOAD_FOLDER, f.filename)
    f.save(save_path)

    label_col = request.form.get("label_col", "").strip() or None

    try:
        info = load_uploaded_csv(save_path, label_col)
        return jsonify({"success": True, "info": info})
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/upload/clear", methods=["POST"])
def clear_upload():
    """Clear the uploaded dataset so the pipeline falls back to synthetic data."""
    _UPLOAD.update({"X": None, "y": None, "filename": None,
                    "label_col": None, "columns": [], "nan_filled": 0, "dropped_cols": []})
    return jsonify({"success": True})

@app.route("/stream")
def stream():
    """SSE endpoint — streams pipeline logs to browser in real time."""
    attack       = request.args.get("attack", "combined")
    poison       = int(request.args.get("poison", 15))
    flip         = int(request.args.get("flip",   12))
    use_uploaded = request.args.get("use_uploaded", "false").lower() == "true"

    def generate():
        if not _pipeline_lock.acquire(blocking=False):
            yield "data: " + json.dumps({
                "time":"--","level":"error",
                "msg":"⚠ Pipeline already running. Please wait."}) + "\n\n"
            yield "data: __DONE__\n\n"
            return
        try:
            for chunk in run_pipeline_stream(attack, poison, flip, use_uploaded):
                yield chunk
        finally:
            _pipeline_lock.release()

    return Response(generate(),
                    mimetype="text/event-stream",
                    headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})

@app.route("/results")
def results():
    return jsonify(STATE["results"])

@app.route("/plots")
def plots():
    return jsonify(STATE["plots"])

@app.route("/status")
def status():
    return jsonify({"status": STATE["status"], "log_count": len(STATE["logs"])})

@app.route("/upload/info")
def upload_info():
    """Return current uploaded dataset info."""
    if _UPLOAD["X"] is None:
        return jsonify({"uploaded": False})
    import numpy as np
    classes, counts = np.unique(_UPLOAD["y"], return_counts=True)
    return jsonify({
        "uploaded":   True,
        "filename":   _UPLOAD["filename"],
        "n_samples":  _UPLOAD["X"].shape[0],
        "n_features": _UPLOAD["X"].shape[1],
        "label_col":  _UPLOAD["label_col"],
        "class_dist": {int(c): int(n) for c,n in zip(classes,counts)},
    })

if __name__ == "__main__":
    os.makedirs(cfg.DATA_DIR,  exist_ok=True)
    os.makedirs(cfg.MODEL_DIR, exist_ok=True)
    print("\n" + "="*55)
    print("  Zero-Trust ML Security Framework — Web Server")
    print("  Open your browser at:  http://127.0.0.1:5000")
    print("  Network access at   :  http://0.0.0.0:5000")
    print("="*55 + "\n")
    app.run(debug=True, threaded=True, host="0.0.0.0", port=5000)
