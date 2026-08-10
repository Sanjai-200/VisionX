"""
app.py

VisionX — a general-purpose AI chatbot backend.

Flask REST API that talks to the Google Gemini API (via the google-genai
SDK), supports image + PDF understanding, and keeps per-session
conversation history so follow-up questions and pronouns ("it", "that",
"the image") work naturally.
"""

import os
import io
import time
import uuid
import logging
import tempfile

from flask import Flask, render_template, request, jsonify, session

from google import genai
from google.genai import types

from chatbot_config import (
    MODEL_NAME,
    SYSTEM_PROMPT,
    ALLOWED_EXTENSIONS,
    MIME_TYPES,
    MAX_FILE_SIZE_BYTES,
    GENERATION_TEMPERATURE,
    MAX_HISTORY_TURNS,
)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", os.urandom(24).hex())
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE_BYTES + (1 * 1024 * 1024)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("visionx")

# In-memory, per-session conversation store.
# NOTE: this resets whenever the Flask process restarts — that's fine for
# local testing. Keyed by a random session id stored in the Flask session
# cookie, so different browser sessions never share history.
CONVERSATIONS = {}

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

_client = None
if GEMINI_API_KEY:
    try:
        _client = genai.Client(api_key=GEMINI_API_KEY)
    except Exception:
        logger.exception("Failed to initialize Gemini client")
        _client = None
else:
    logger.warning("GEMINI_API_KEY is not set. /api/chat will return an error until it is.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_session_id():
    if "session_id" not in session:
        session["session_id"] = uuid.uuid4().hex
    return session["session_id"]


def get_history(session_id):
    return CONVERSATIONS.setdefault(session_id, [])


def allowed_file(filename):
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def get_extension(filename):
    return filename.rsplit(".", 1)[1].lower()


def upload_file_to_gemini(file_storage, ext):
    """Save the incoming upload to a temp file, push it to the Gemini Files
    API, wait until it's ready, and return (file_uri, mime_type)."""
    mime_type = MIME_TYPES[ext]

    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
        file_storage.save(tmp.name)
        tmp_path = tmp.name

    try:
        uploaded = _client.files.upload(file=tmp_path, config={"mime_type": mime_type})

        # PDFs in particular can take a moment to finish processing.
        wait_seconds = 0
        while getattr(uploaded.state, "name", uploaded.state) == "PROCESSING" and wait_seconds < 30:
            time.sleep(1)
            wait_seconds += 1
            uploaded = _client.files.get(name=uploaded.name)

        state_name = getattr(uploaded.state, "name", uploaded.state)
        if state_name == "FAILED":
            raise RuntimeError("Gemini failed to process the uploaded file.")

        return uploaded.uri, uploaded.mime_type
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def build_gemini_contents(history):
    """Convert our plain-dict history into google-genai Content objects."""
    contents = []
    for turn in history:
        parts = []
        for p in turn["parts"]:
            if "file_uri" in p:
                parts.append(types.Part.from_uri(file_uri=p["file_uri"], mime_type=p["mime_type"]))
            else:
                parts.append(types.Part.from_text(text=p["text"]))
        contents.append(types.Content(role=turn["role"], parts=parts))
    return contents


def trim_history(history):
    max_entries = MAX_HISTORY_TURNS * 2  # user + assistant per turn
    if len(history) > max_entries:
        del history[: len(history) - max_entries]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    if _client is None:
        return jsonify({"error": "GEMINI_API_KEY is not configured on the server. Set it and restart the app."}), 500

    session_id = get_session_id()
    history = get_history(session_id)

    message = (request.form.get("message") or "").strip()
    uploaded_file = request.files.get("file")

    if not message and not uploaded_file:
        return jsonify({"error": "Please type a message or attach a file."}), 400

    file_part = None
    if uploaded_file and uploaded_file.filename:
        if not allowed_file(uploaded_file.filename):
            return jsonify({"error": "Unsupported file type. Please upload an image (png, jpg, jpeg, gif, webp) or a PDF."}), 400

        uploaded_file.seek(0, os.SEEK_END)
        size = uploaded_file.tell()
        uploaded_file.seek(0)
        if size > MAX_FILE_SIZE_BYTES:
            return jsonify({"error": "File is too large. Please upload a file under 15 MB."}), 400

        ext = get_extension(uploaded_file.filename)
        try:
            file_uri, mime_type = upload_file_to_gemini(uploaded_file, ext)
            file_part = {"file_uri": file_uri, "mime_type": mime_type}
        except Exception:
            logger.exception("File upload to Gemini failed")
            return jsonify({"error": "Could not process the uploaded file. Please try again."}), 500

    user_parts = []
    if file_part:
        user_parts.append(file_part)
    user_parts.append({"text": message if message else "What is this?"})
    history.append({"role": "user", "parts": user_parts})

    try:
        contents = build_gemini_contents(history)
        response = _client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=GENERATION_TEMPERATURE,
            ),
        )
        reply_text = (response.text or "").strip() or "I couldn't generate a response for that — could you rephrase?"
    except Exception:
        logger.exception("Gemini generate_content failed")
        history.pop()  # don't keep a user turn that never got a reply
        return jsonify({"error": "The AI service had a problem answering that. Please try again."}), 502

    history.append({"role": "model", "parts": [{"text": reply_text}]})
    trim_history(history)

    return jsonify({"reply": reply_text})


@app.route("/api/new_chat", methods=["POST"])
def new_chat():
    session_id = get_session_id()
    CONVERSATIONS[session_id] = []
    return jsonify({"status": "ok"})


@app.errorhandler(413)
def too_large(_e):
    return jsonify({"error": "File is too large. Please upload a file under 15 MB."}), 413


@app.errorhandler(500)
def server_error(_e):
    return jsonify({"error": "Something went wrong on the server. Please try again."}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
