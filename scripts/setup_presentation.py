"""
Prepare DogLens for a live presentation.

This script:
1. Initializes the database
2. Ensures upload/model folders exist
3. Creates a reusable demo user if missing
4. Prints a concise readiness summary
"""

import json
import os
import sys
from pathlib import Path

from werkzeug.security import generate_password_hash

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import app
from database.db import get_db, init_db

DEMO_USERNAME = os.environ.get("DOGLENS_DEMO_USER", "demo")
DEMO_PASSWORD = os.environ.get("DOGLENS_DEMO_PASS", "doglens123")
DEMO_EMAIL = os.environ.get("DOGLENS_DEMO_EMAIL", "demo@doglens.local")


def ensure_demo_user():
    db = get_db()
    row = db.execute("SELECT id FROM users WHERE username = ?", (DEMO_USERNAME,)).fetchone()
    if row:
        return False

    db.execute(
        "INSERT INTO users (username, email, password) VALUES (?,?,?)",
        (DEMO_USERNAME, DEMO_EMAIL, generate_password_hash(DEMO_PASSWORD, method="pbkdf2:sha256")),
    )
    db.commit()
    return True


def read_json(path):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def main():
    with app.app_context():
        init_db()
        os.makedirs(os.path.join("static", "uploads"), exist_ok=True)
        os.makedirs(os.path.join("models", "classical"), exist_ok=True)
        os.makedirs(os.path.join("models", "fine_tuned"), exist_ok=True)
        created = ensure_demo_user()

    classical_meta = read_json(os.path.join("models", "classical", "metadata.json"))
    fine_tuned_meta = read_json(os.path.join("models", "fine_tuned", "metadata.json"))

    print("DogLens presentation setup complete.")
    print(f"Demo user: {DEMO_USERNAME}")
    print(f"Demo password: {DEMO_PASSWORD}")
    print("Uploads directory: static/uploads")
    if classical_meta:
        print(
            "Classical artifacts: ready | "
            f"samples={classical_meta.get('samples')} classes={classical_meta.get('classes')}"
        )
    else:
        print("Classical artifacts: missing")
    if fine_tuned_meta:
        print(
            "Fine-tuned head: ready | "
            f"samples={fine_tuned_meta.get('samples')} val_acc={fine_tuned_meta.get('final_val_accuracy')}"
        )
    else:
        print("Fine-tuned head: standby")
    print("Demo user created now." if created else "Demo user already existed.")


if __name__ == "__main__":
    main()
