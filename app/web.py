"""Flask training page for the handwritten-digit linear classifier."""

from __future__ import annotations

import os
import shutil
import tempfile
import threading

from flask import (Flask, jsonify, render_template, request, send_file)

from trainer import Trainer, TrainingError

DATA_DIR = os.environ.get("TRAINER_DATA_DIR", "/data")
# Allow the upload/staging root to be configured independently (tests use an
# isolated directory); defaults to ``$TRAINER_DATA_DIR/uploads``.
UPLOAD_DIR = os.environ.get(
    "TRAINER_UPLOAD_DIR", os.path.join(DATA_DIR, "uploads"))

MAX_UPLOAD_MB = int(os.environ.get("TRAINER_MAX_UPLOAD_MB", "2048"))

_upload_lock = threading.Lock()
_swept_stale = False


def _ensure_dirs() -> None:
    os.makedirs(UPLOAD_DIR, exist_ok=True)


def cleanup_stale_uploads() -> None:
    """Remove upload directories left by a hard-crashed previous process.

    Resume always requires re-selecting the CSV, so an ``upload-*`` tree
    that no live request owns is safe to discard.
    """
    if not os.path.isdir(UPLOAD_DIR):
        return
    for name in os.listdir(UPLOAD_DIR):
        if not name.startswith("upload-"):
            continue
        path = os.path.join(UPLOAD_DIR, name)
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)


def create_upload_dir() -> str:
    """Create this request's private upload directory.

    The first call in a process also sweeps directories left behind by a
    hard-crashed earlier process; a lock keeps concurrent first requests
    from deleting each other's fresh directory.
    """
    global _swept_stale
    with _upload_lock:
        _ensure_dirs()
        if not _swept_stale:
            cleanup_stale_uploads()
            _swept_stale = True
        return tempfile.mkdtemp(prefix="upload-", dir=UPLOAD_DIR)


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

trainer = Trainer(DATA_DIR)


@app.errorhandler(413)
def file_too_large(_exc):
    return jsonify({
        "ok": False,
        "error": f"上传文件过大（上限 {MAX_UPLOAD_MB} MB）",
    }), 413


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/api/train")
def start_training():
    upload = request.files.get("csv")
    if upload is None or upload.filename == "":
        return jsonify({"ok": False, "error": "请选择带标签的像素 CSV 文件"}), 400

    seed = request.form.get("seed", "0")
    epochs = request.form.get("epochs", "1")

    # Keep each upload in its own freshly created directory; the file is
    # untrusted input, never interpreted as code. The trainer writes its
    # row-wise label/index staging files into the same directory so that
    # removing this one tree cleans up everything for the attempt.
    upload_dir = create_upload_dir()
    csv_path = os.path.join(upload_dir, "data.csv")

    def _cleanup_upload() -> None:
        shutil.rmtree(upload_dir, ignore_errors=True)

    try:
        try:
            upload.save(csv_path)
        finally:
            # Release the multipart spool/temp file immediately; large
            # uploads must not leave a second copy behind in /tmp.
            upload.close()
        result = trainer.start(
            csv_path, seed, epochs,
            work_dir=upload_dir, on_terminal=_cleanup_upload)
    except TrainingError as exc:
        # Validation failure or rejected resume/start: remove this upload
        # and its staging files. trainer.start never touched an existing
        # checkpoint, so original progress is preserved.
        _cleanup_upload()
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception:
        _cleanup_upload()
        raise

    # On success of start(), the worker invokes _cleanup_upload when the run
    # finishes or errors; nothing to remove synchronously here.
    return jsonify({"ok": True, **result})


@app.get("/api/status")
def get_status():
    status = trainer.status()
    if status is None:
        return jsonify({"ok": True, "status": None})
    return jsonify({"ok": True, "status": status})


@app.post("/api/reset")
def reset_progress():
    try:
        trainer.reset()
    except TrainingError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True})


@app.get("/api/weights")
def download_weights():
    blob = trainer.weights_bytes()
    if blob is None:
        return jsonify({"ok": False,
                        "error": "权重尚不可下载（训练未完成）"}), 409
    import io
    return send_file(
        io.BytesIO(blob),
        mimetype="application/octet-stream",
        as_attachment=True,
        download_name="weights.npz",
    )


@app.get("/favicon.ico")
def favicon():
    return ("", 204)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True)
