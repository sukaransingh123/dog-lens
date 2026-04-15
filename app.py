"""
DogLens V2 — Flask Application
================================
Routes:
  GET  /                → redirect to /identify
  GET  /identify        → main upload + predict page  (login required)
  GET  /login           → login page
  POST /login           → authenticate
  GET  /register        → register page
  POST /register        → create account
  GET  /logout          → clear session
  GET  /history         → prediction history dashboard
  POST /api/history/<id>/delete → delete a saved prediction
  GET  /breeds          → breed encyclopedia
  POST /api/predict     → JSON prediction endpoint
"""

import os, uuid, json
from datetime import datetime
from functools import wraps

from flask import (
    Flask, render_template, request, jsonify,
    redirect, url_for, session, flash
)
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash

from database.db import init_db, get_db
from health_advisor import (
    assess_health_case,
    build_breed_profile_catalog,
    create_handoff_summary,
    get_questionnaire,
)

# ── App setup ────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = os.environ.get("DOGLENS_SECRET_KEY", "doglens_sit_group67_2026")
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = os.environ.get("DOGLENS_SECURE_COOKIE", "0") == "1"

UPLOAD_FOLDER   = os.path.join("static", "uploads")
ALLOWED_EXT     = {"png", "jpg", "jpeg", "webp"}
MAX_CONTENT_MB  = 16
CLASSICAL_LABELS_PATH = os.path.join("models", "classical", "labels.json")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"]       = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"]  = MAX_CONTENT_MB * 1024 * 1024

# Import predict lazily (model loads once at process start)
predict_breed = None


# ── Helpers ──────────────────────────────────────────────────────────────────
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login", next=request.path))
        return f(*args, **kwargs)
    return decorated


def get_predict_breed():
    global predict_breed
    if predict_breed is None:
        from predict import predict_breed as loaded_predict_breed
        predict_breed = loaded_predict_breed
    return predict_breed


def get_supported_breeds():
    if os.path.exists(CLASSICAL_LABELS_PATH):
        try:
            with open(CLASSICAL_LABELS_PATH, "r", encoding="utf-8") as labels_file:
                labels = json.load(labels_file)
            return sorted({label for label in labels if label})
        except Exception:
            pass
    return []


# ── DB init on first request ─────────────────────────────────────────────────
@app.before_request
def setup():
    init_db()


# ── Routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def home():
    return redirect(url_for("identify"))


@app.route("/identify")
@login_required
def identify():
    return render_template("index.html", username=session.get("username"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect(url_for("identify"))
    next_url = request.args.get("next") or request.form.get("next") or url_for("identify")
    if not next_url.startswith("/"):
        next_url = url_for("identify")
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        db   = get_db()
        user = db.execute(
            "SELECT * FROM users WHERE username = ?", (username,)
        ).fetchone()
        if user and check_password_hash(user["password"], password):
            session["user_id"]  = user["id"]
            session["username"] = user["username"]
            flash(f"Welcome back, {username}! 🐾", "success")
            return redirect(next_url)
        flash("Invalid username or password.", "danger")
    return render_template("login.html", next_url=next_url)


@app.route("/register", methods=["GET", "POST"])
def register():
    if "user_id" in session:
        return redirect(url_for("identify"))
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email    = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        confirm  = request.form.get("confirm_password", "")

        if len(username) < 3:
            flash("Username must be at least 3 characters.", "danger")
        elif password != confirm:
            flash("Passwords do not match.", "danger")
        elif len(password) < 6:
            flash("Password must be at least 6 characters.", "danger")
        else:
            db = get_db()
            if db.execute("SELECT id FROM users WHERE username = ?",
                          (username,)).fetchone():
                flash("Username already taken.", "danger")
            else:
                db.execute(
                    "INSERT INTO users (username, email, password) VALUES (?,?,?)",
                    (username, email, generate_password_hash(password, method="pbkdf2:sha256"))
                )
                db.commit()
                flash("Account created! Please log in.", "success")
                return redirect(url_for("login"))
    return render_template("register.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("Logged out successfully.", "info")
    return redirect(url_for("login"))


@app.route("/history")
@login_required
def history():
    db   = get_db()
    rows = db.execute(
        "SELECT * FROM predictions WHERE user_id = ? ORDER BY created_at DESC LIMIT 60",
        (session["user_id"],)
    ).fetchall()
    preds = []
    for row in rows:
        p = dict(row)
        p["top3"] = json.loads(p["top3_json"]) if p.get("top3_json") else []
        preds.append(p)
    return render_template("history.html",
                           predictions=preds,
                           username=session.get("username"))


@app.route("/breeds")
def breeds():
    supported_breeds = get_supported_breeds()
    return render_template(
        "breeds.html",
        username=session.get("username"),
        supported_breeds=supported_breeds,
        breed_profiles=build_breed_profile_catalog(supported_breeds),
        mix_pair_count=(len(supported_breeds) * (len(supported_breeds) - 1)) // 2,
    )


@app.route("/api/history/<int:prediction_id>/delete", methods=["POST"])
@login_required
def delete_history_item(prediction_id):
    db = get_db()
    row = db.execute(
        "SELECT id, image_path FROM predictions WHERE id = ? AND user_id = ?",
        (prediction_id, session["user_id"])
    ).fetchone()

    if not row:
        return jsonify({"success": False, "error": "Prediction not found."}), 404

    image_path = row["image_path"]
    db.execute(
        "DELETE FROM predictions WHERE id = ? AND user_id = ?",
        (prediction_id, session["user_id"])
    )
    db.commit()

    if image_path:
        remaining = db.execute(
            "SELECT COUNT(*) AS count FROM predictions WHERE image_path = ?",
            (image_path,)
        ).fetchone()
        if remaining and remaining["count"] == 0:
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], image_path)
            if os.path.exists(filepath):
                os.remove(filepath)

    return jsonify({"success": True, "deleted_id": prediction_id})


@app.route("/api/health-questionnaire")
@login_required
def health_questionnaire():
    return jsonify({"success": True, "questionnaire": get_questionnaire()})


@app.route("/api/health-triage", methods=["POST"])
@login_required
def health_triage():
    payload = request.get_json(silent=True) or {}
    breed = payload.get("breed", "").strip()
    area = payload.get("area", "").strip()
    symptoms = payload.get("symptoms") or []

    if not breed:
        return jsonify({"success": False, "error": "Breed context is missing. Run breed analysis first."}), 400
    if not area:
        return jsonify({"success": False, "error": "Please select a symptom area."}), 400
    if not isinstance(symptoms, list) or not symptoms:
        return jsonify({"success": False, "error": "Please choose at least one symptom from the list."}), 400

    result = assess_health_case(payload)
    return jsonify({"success": True, "result": result})


@app.route("/api/health-handoff", methods=["POST"])
@login_required
def health_handoff():
    payload = request.get_json(silent=True) or {}
    triage = payload.get("triage") or {}
    prediction = payload.get("prediction") or {}

    if not triage and not prediction:
        return jsonify({"success": False, "error": "No handoff data was provided."}), 400

    summary = create_handoff_summary(payload)
    return jsonify({"success": True, "summary": summary})


# ── Prediction API ────────────────────────────────────────────────────────────
@app.route("/api/predict", methods=["POST"])
@login_required
def api_predict():
    if "image" not in request.files:
        return jsonify({"success": False, "error": "No image uploaded."})

    file = request.files["image"]
    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"success": False,
                        "error": "Invalid file. Use JPG / PNG / WEBP."})

    ext      = file.filename.rsplit(".", 1)[1].lower()
    filename = f"{uuid.uuid4()}.{ext}"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    try:
        result = get_predict_breed()(filepath)
    except Exception:
        return jsonify({
            "success": False,
            "error": "Prediction model is unavailable right now. Please try again after the model finishes loading."
        })

    if result.get("success"):
        db = get_db()
        db.execute(
            """INSERT INTO predictions
               (user_id, image_path, breed, confidence, is_mixed,
                top3_json, svm_breed, svm_conf, knn_breed, knn_conf, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (
                session["user_id"], filename,
                result["top_breed"], result["confidence"],
                int(result["is_mixed"]),
                json.dumps(result["top3"]),
                result["svm_result"]["breed"],
                result["svm_result"]["confidence"],
                result["knn_result"]["breed"],
                result["knn_result"]["confidence"],
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            )
        )
        db.commit()
        result["image_url"] = f"/static/uploads/{filename}"

    return jsonify(result)


if __name__ == "__main__":
    app.run(
        host=os.environ.get("DOGLENS_HOST", "127.0.0.1"),
        port=int(os.environ.get("DOGLENS_PORT", "5000")),
        debug=os.environ.get("DOGLENS_DEBUG", "0") == "1",
    )
