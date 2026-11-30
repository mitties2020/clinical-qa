"""
Education tab: server storage for course certificates.

Files live on a persistent disk so they survive deploys and are available on any
device after login. Storage is enabled when either:
  * CERT_STORAGE_DIR is set, or
  * a Render persistent disk is mounted at /var/data (files go in /var/data/vivid-education).
Without persistent storage the API reports enabled=false and the browser falls back to
storing files locally (IndexedDB).

Layout:
  <dir>/index.json      certificate metadata (single gunicorn worker → a thread lock is enough)
  <dir>/files/<id>      raw file bytes, named by server-generated id only
"""
import json
import os
import re
import secrets
import shutil
import threading
from datetime import datetime, timezone

from flask import Blueprint, current_app, jsonify, request, send_file, session

bp = Blueprint("education_certificates", __name__, url_prefix="/api/education/certificates")

MAX_FILE_BYTES = int(os.getenv("CERT_MAX_FILE_MB") or "50") * 1024 * 1024
MIN_FREE_BYTES = 50 * 1024 * 1024
MAX_NAME = 200
ID_RE = re.compile(r"^[a-f0-9]{32}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
INSECURE_SECRET = "dev-insecure-change-me"
# Shown inline in the browser; everything else is served as a download (no HTML/SVG rendering).
PREVIEW_TYPES = {
    "application/pdf", "image/png", "image/jpeg", "image/gif", "image/webp", "image/bmp", "image/avif", "text/plain",
}
CSRF_HEADER = "X-Vivid-Edu"

_lock = threading.Lock()


def storage_dir():
    configured = (os.getenv("CERT_STORAGE_DIR") or "").strip()
    if configured:
        return configured
    if os.path.ismount("/var/data"):
        return "/var/data/vivid-education"
    return None


def _status():
    """Return (directory, None) when usable, else (None, reason)."""
    if (current_app.secret_key or INSECURE_SECRET) == INSECURE_SECRET:
        return None, "Server storage is off: set FLASK_SECRET_KEY on the server first."
    path = storage_dir()
    if not path:
        return None, "Server storage is not set up yet (no persistent disk)."
    try:
        os.makedirs(os.path.join(path, "files"), exist_ok=True)
        probe = os.path.join(path, ".write-test")
        with open(probe, "w") as fh:
            fh.write("ok")
        os.remove(probe)
    except OSError:
        return None, "Server storage folder is not writable."
    return path, None


def _now():
    return datetime.now(timezone.utc).isoformat()


def _new_id():
    return secrets.token_hex(16)


def _index_path(path):
    return os.path.join(path, "index.json")


def _load(path):
    try:
        with open(_index_path(path), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) and isinstance(data.get("certificates"), list) else {"certificates": []}
    except (OSError, ValueError):
        return {"certificates": []}


def _save(path, data):
    tmp = _index_path(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, _index_path(path))


def _file_path(path, file_id):
    return os.path.join(path, "files", file_id)


def _clean_text(value, limit=MAX_NAME):
    return re.sub(r"[\x00-\x1f\x7f]", " ", str(value or "")).strip()[:limit]


def _clean_filename(name):
    name = os.path.basename(str(name or "").replace("\\", "/"))
    name = _clean_text(name, 180)
    return name or "certificate"


def _find(data, cert_id):
    for cert in data["certificates"]:
        if cert.get("id") == cert_id:
            return cert
    return None


def _error(message, status):
    return jsonify({"ok": False, "error": message}), status


@bp.before_request
def _guard():
    if session.get("authenticated") is not True:
        return _error("Unauthorized", 401)
    # Same-origin JS sets this header; cross-site forms cannot (CSRF protection for state changes).
    if request.method not in ("GET", "HEAD", "OPTIONS") and request.headers.get(CSRF_HEADER) != "1":
        return _error("Missing request header", 403)
    if request.method != "GET" or request.endpoint != "education_certificates.list_certificates":
        path, reason = _status()
        if not path:
            return _error(reason, 503)
    return None


@bp.after_request
def _no_store(response):
    response.headers["Cache-Control"] = "private, no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@bp.get("")
def list_certificates():
    path, reason = _status()
    if not path:
        return jsonify({"ok": True, "enabled": False, "reason": reason, "certificates": []})
    with _lock:
        data = _load(path)
    usage = shutil.disk_usage(path)
    return jsonify({
        "ok": True, "enabled": True, "certificates": data["certificates"],
        "maxFileBytes": MAX_FILE_BYTES, "freeBytes": usage.free,
    })


@bp.post("")
def create_certificate():
    path, _ = _status()
    body = request.get_json(silent=True) or {}
    name = _clean_text(body.get("name"))
    if not name:
        return _error("Course name is required", 400)
    date = str(body.get("date") or "").strip()
    cert = {
        "id": _new_id(), "name": name,
        "date": date if DATE_RE.match(date) else "",
        "provider": _clean_text(body.get("provider"), 120),
        "files": [], "created": _now(),
    }
    with _lock:
        data = _load(path)
        data["certificates"].append(cert)
        _save(path, data)
    return jsonify({"ok": True, "certificate": cert}), 201


@bp.patch("/<cert_id>")
def update_certificate(cert_id):
    if not ID_RE.match(cert_id):
        return _error("Not found", 404)
    path, _ = _status()
    body = request.get_json(silent=True) or {}
    with _lock:
        data = _load(path)
        cert = _find(data, cert_id)
        if not cert:
            return _error("Not found", 404)
        if "name" in body:
            name = _clean_text(body.get("name"))
            if not name:
                return _error("Course name is required", 400)
            cert["name"] = name
        if "date" in body:
            date = str(body.get("date") or "").strip()
            cert["date"] = date if DATE_RE.match(date) else ""
        if "provider" in body:
            cert["provider"] = _clean_text(body.get("provider"), 120)
        _save(path, data)
    return jsonify({"ok": True, "certificate": cert})


@bp.delete("/<cert_id>")
def delete_certificate(cert_id):
    if not ID_RE.match(cert_id):
        return _error("Not found", 404)
    path, _ = _status()
    with _lock:
        data = _load(path)
        cert = _find(data, cert_id)
        if not cert:
            return _error("Not found", 404)
        data["certificates"] = [c for c in data["certificates"] if c is not cert]
        _save(path, data)
    for f in cert.get("files", []):
        if ID_RE.match(str(f.get("id", ""))):
            try:
                os.remove(_file_path(path, f["id"]))
            except OSError:
                pass
    return jsonify({"ok": True})


@bp.post("/<cert_id>/files")
def upload_file(cert_id):
    if not ID_RE.match(cert_id):
        return _error("Not found", 404)
    path, _ = _status()
    # Allow certificate-sized uploads on this route only (app-wide limit is set for audio).
    request.max_content_length = MAX_FILE_BYTES + 1024 * 1024
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        return _error("No file received", 400)
    with _lock:
        if not _find(_load(path), cert_id):
            return _error("Not found", 404)
    if (request.content_length or 0) + MIN_FREE_BYTES > shutil.disk_usage(path).free:
        return _error("Server storage is full", 507)

    file_id = _new_id()
    dest = _file_path(path, file_id)
    tmp = dest + ".part"
    size = 0
    try:
        with open(tmp, "wb") as out:
            while True:
                chunk = upload.stream.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_FILE_BYTES:
                    raise ValueError("too large")
                out.write(chunk)
        os.replace(tmp, dest)
    except ValueError:
        _silent_remove(tmp)
        return _error("File is over the size limit", 413)
    except OSError:
        _silent_remove(tmp)
        return _error("Could not save the file", 500)

    meta = {
        "id": file_id, "name": _clean_filename(upload.filename),
        "type": _clean_text(upload.mimetype or "application/octet-stream", 100).lower(),
        "size": size, "uploaded": _now(),
    }
    with _lock:
        data = _load(path)
        cert = _find(data, cert_id)
        if not cert:  # deleted while uploading
            _silent_remove(dest)
            return _error("Not found", 404)
        cert.setdefault("files", []).append(meta)
        _save(path, data)
    return jsonify({"ok": True, "file": meta}), 201


@bp.delete("/<cert_id>/files/<file_id>")
def delete_file(cert_id, file_id):
    if not (ID_RE.match(cert_id) and ID_RE.match(file_id)):
        return _error("Not found", 404)
    path, _ = _status()
    with _lock:
        data = _load(path)
        cert = _find(data, cert_id)
        if not cert or not any(f.get("id") == file_id for f in cert.get("files", [])):
            return _error("Not found", 404)
        cert["files"] = [f for f in cert["files"] if f.get("id") != file_id]
        _save(path, data)
    _silent_remove(_file_path(path, file_id))
    return jsonify({"ok": True})


@bp.get("/<cert_id>/files/<file_id>")
def get_file(cert_id, file_id):
    if not (ID_RE.match(cert_id) and ID_RE.match(file_id)):
        return _error("Not found", 404)
    path, _ = _status()
    with _lock:
        cert = _find(_load(path), cert_id)
    meta = next((f for f in (cert or {}).get("files", []) if f.get("id") == file_id), None)
    full = _file_path(path, file_id)
    if not meta or not os.path.isfile(full):
        return _error("Not found", 404)
    mimetype = meta.get("type") or "application/octet-stream"
    inline = mimetype in PREVIEW_TYPES and request.args.get("download") != "1"
    response = send_file(
        full,
        mimetype=mimetype if inline else "application/octet-stream",
        as_attachment=not inline,
        download_name=meta.get("name") or "certificate",
        conditional=True,
        max_age=0,
    )
    if mimetype != "application/pdf":  # a CSP can stop some browsers' built-in PDF viewers
        response.headers["Content-Security-Policy"] = "default-src 'none'; img-src 'self'; style-src 'unsafe-inline'; sandbox"
    return response


def _silent_remove(p):
    try:
        os.remove(p)
    except OSError:
        pass
