"""svg2bambu — drag an SVG, get Bambu-AMS-ready per-color STLs + OpenSCAD."""

import threading
import time
import uuid

from flask import Flask, jsonify, render_template, request, send_file

import converter

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024

JOBS = {}            # job_id -> dict(bytes, filename, log, status, zip, info)
JOB_TTL = 3600
_LOCK = threading.Lock()


def _reap():
    now = time.time()
    with _LOCK:
        for jid in [j for j, v in JOBS.items() if now - v["ts"] > JOB_TTL]:
            del JOBS[jid]


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.post("/api/analyze")
def analyze():
    _reap()
    f = request.files.get("svg")
    ok_ext = (".svg", ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tif", ".tiff")
    if not f or not f.filename.lower().endswith(ok_ext):
        return jsonify({"error": "Upload an SVG or image file (png, jpg, gif, bmp, webp, tiff)."}), 400
    data = f.read()
    try:
        info = converter.analyze(data, f.filename)
    except ValueError as e:
        return jsonify({"error": str(e)}), 422
    except Exception:
        return jsonify({"error": "Could not parse this SVG."}), 422
    job_id = uuid.uuid4().hex[:12]
    with _LOCK:
        JOBS[job_id] = {
            "bytes": data, "filename": f.filename, "ts": time.time(),
            "log": [], "status": "analyzed", "zip": None, "info": info,
        }
    return jsonify({"job_id": job_id, **info})


def _run_convert(job_id, opts):
    job = JOBS[job_id]

    def say(msg):
        job["log"].append(msg)

    try:
        result = converter.build_layers(
            job["bytes"], job["filename"],
            n_colors=opts["n_colors"],
            scale_150=opts["scale_150"],
            base_mm=opts["base_mm"],
            color_mm=opts["color_mm"],
            min_feature_mm=opts["min_feature_mm"],
            overrides=opts["overrides"],
            progress=say,
        )
        say("Packaging zip")
        job["zip"] = converter.package_zip(result)
        job["stats"] = result["stats"]
        job["status"] = "done"
        say("Done — download ready")
    except Exception as e:
        job["status"] = "error"
        say(f"ERROR: {e}")


@app.post("/api/convert/<job_id>")
def convert(job_id):
    job = JOBS.get(job_id)
    if not job:
        return jsonify({"error": "Job expired — drop the file again."}), 404
    if job["status"] == "converting":
        return jsonify({"error": "Already converting."}), 409
    body = request.get_json(silent=True) or {}

    def num(key, default, lo, hi):
        try:
            v = float(body.get(key, default))
        except (TypeError, ValueError):
            v = default
        return min(max(v, lo), hi)

    opts = {
        "n_colors": int(num("n_colors", 4, 2, 4)),
        "scale_150": bool(body.get("scale_150", True)),
        "base_mm": num("base_mm", 2.0, 0.4, 20.0),
        "color_mm": num("color_mm", 0.8, 0.2, 10.0),
        "min_feature_mm": num("min_feature_mm", 0.4, 0.0, 5.0),
        "overrides": {
            k: v for k, v in (body.get("overrides") or {}).items()
            if isinstance(k, str) and isinstance(v, str)
            and k.startswith("#") and v.startswith("#") and len(v) == 7
        },
    }
    job["status"] = "converting"
    job["log"] = []
    job["ts"] = time.time()
    threading.Thread(target=_run_convert, args=(job_id, opts), daemon=True).start()
    return jsonify({"ok": True})


@app.get("/api/status/<job_id>")
def status(job_id):
    job = JOBS.get(job_id)
    if not job:
        return jsonify({"error": "Job not found."}), 404
    return jsonify({
        "status": job["status"],
        "log": job["log"],
        "stats": job.get("stats"),
    })


@app.get("/api/download/<job_id>")
def download(job_id):
    job = JOBS.get(job_id)
    if not job or job["status"] != "done" or job["zip"] is None:
        return jsonify({"error": "Not ready."}), 404
    job["zip"].seek(0)
    name = converter.slugify(job["filename"])
    return send_file(job["zip"], mimetype="application/zip",
                     as_attachment=True, download_name=f"{name}_bambu.zip")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True)
