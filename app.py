"""
app.py (Flask backend)

Endpoints:
- GET  /            Render upload + JD form
- POST /screen      Accept resumes + job description, compute similarity, rank, display

Security/robustness notes:
- Files are saved to a local upload folder, then parsed, then deleted.
- Allowed types: .pdf
"""

from __future__ import annotations

import os
import tempfile
from typing import List, Tuple

from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

from resume_parser import SUPPORTED_EXTENSIONS, extract_text
from similarity import rank_resumes


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25MB total request limit (basic safety)


def _allowed_file(filename: str) -> bool:
    _, ext = os.path.splitext(filename)
    return ext.lower() in SUPPORTED_EXTENSIONS


@app.get("/")
def index():
    return render_template("index.html", results=None, error=None)


@app.post("/screen")
def screen():
    job_description = (request.form.get("job_description") or "").strip()
    files = request.files.getlist("resumes")

    if not job_description:
        return render_template(
            "index.html",
            results=None,
            error="Please paste a job description.",
        )

    if not files or all((f is None or not (f.filename or "").strip()) for f in files):
        return render_template(
            "index.html",
            results=None,
            error="Please upload at least one resume (PDF).",
        )

    parsed_resumes: List[Tuple[str, str]] = []
    errors: List[str] = []

    # Use a temp directory so we can parse from disk and clean up reliably.
    with tempfile.TemporaryDirectory(prefix="resume_uploads_") as tmpdir:
        for f in files:
            if f is None or not f.filename:
                continue

            original_name = f.filename
            safe_name = secure_filename(original_name) or "resume"

            if not _allowed_file(safe_name):
                errors.append(f"{original_name}: unsupported file type (allowed: PDF).")
                continue

            file_path = os.path.join(tmpdir, safe_name)
            f.save(file_path)

            try:
                text, _ext = extract_text(file_path)
                if not text.strip():
                    errors.append(f"{original_name}: no extractable text found.")
                    continue
                parsed_resumes.append((original_name, text))
            except Exception as e:  # noqa: BLE001 - show friendly per-file errors
                errors.append(f"{original_name}: failed to parse ({e}).")

    if not parsed_resumes:
        return render_template(
            "index.html",
            results=None,
            error="No resumes could be parsed. " + (" ".join(errors) if errors else ""),
        )

    try:
        results = rank_resumes(parsed_resumes, job_description)
    except Exception as e:  # noqa: BLE001 - render-friendly error
        return render_template("index.html", results=None, error=f"Screening failed: {e}")

    # Surface non-fatal parsing issues too.
    warning = " ".join(errors) if errors else None
    return render_template("index.html", results=results, error=warning)


if __name__ == "__main__":
    # debug=True for local dev. In production, use a proper WSGI server.
    # load_dotenv=False avoids crashes if there is a non-UTF8 .env file nearby.
    app.run(host="127.0.0.1", port=5000, debug=True, load_dotenv=False)

