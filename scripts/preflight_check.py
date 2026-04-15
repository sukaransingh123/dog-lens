"""
Quick presentation preflight for DogLens.
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import app


def status_line(label, ok, detail=""):
    state = "OK" if ok else "FAIL"
    suffix = f" | {detail}" if detail else ""
    print(f"[{state}] {label}{suffix}")


def check_routes():
    with app.test_client() as client:
        with client.session_transaction() as sess:
            sess["user_id"] = 1
            sess["username"] = "tester"
        results = []
        for endpoint in ["/identify", "/breeds", "/history", "/api/health-questionnaire"]:
            response = client.get(endpoint)
            ok = response.status_code == 200
            results.append(ok)
            status_line(f"route {endpoint}", ok, f"status={response.status_code}")
        return all(results)


def check_file(path, label):
    ok = os.path.exists(path)
    status_line(label, ok, path)
    return ok


def main():
    overall = True
    overall &= check_file("database/doglens.db", "database file")
    overall &= check_file("models/classical/metadata.json", "classical metadata")
    check_file("models/fine_tuned/metadata.json", "fine-tuned metadata")
    overall &= check_routes()

    if os.path.exists("models/classical/metadata.json"):
        with open("models/classical/metadata.json", "r", encoding="utf-8") as handle:
            meta = json.load(handle)
        status_line("classical samples", True, str(meta.get("samples")))

    if os.path.exists("models/fine_tuned/metadata.json"):
        with open("models/fine_tuned/metadata.json", "r", encoding="utf-8") as handle:
            meta = json.load(handle)
        status_line("fine-tuned val accuracy", True, str(meta.get("final_val_accuracy")))

    if not overall:
        sys.exit(1)


if __name__ == "__main__":
    main()
